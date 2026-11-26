#!/usr/bin/env python3
"""MAPA HD (31/10): rehace el mapa 3D desde lo CRUDO de una sesion (lo que grabo go2_mapa: cada nube del L1 + la pose
del SLAM) y lo deja nitido, sin ruido y facil de leer. Solo numpy (corre en el Docker, sin ROS ni el perro).

  go2v2 mapa-hd [SESION|ultima] [usar]       (o: python3 mapa_hd.py CARPETA_DE_SESION [--usar] [--voxel 0.03] ...)

Que hace (en orden):
  1. TRAMOS: corta donde el SLAM salto (o se reinicio): cada tramo es una cadena de poses confiable.
  2. NODOS: cada ~1 m (o 35 grados) un nodo con su "submapa" (las nubes de alrededor juntas, 10 cm).
  3. LAZOS: cuando el perro vuelve a pasar por un lugar, alinea el submapa nuevo con el viejo (busqueda 2D de giro y
     corrimiento + ICP punto-plano de 4 grados: x y z rumbo; el L1 ya sabe donde es "abajo") y verifica que encaje
     (puntos en comun, error, y en que direcciones el lugar "agarra": un pasillo largo no fija el avance). Lugares ya
     vistos con el SLAM muy corrido: "scan context" (huella del lugar que no depende del rumbo).
  4. GRAFO DE POSES: reparte la correccion de cada lazo a lo largo del camino (Gauss-Newton, lazos dudosos pesan menos:
     DCS). Asi desaparece el mapa DOBLE.
  5. REARMA el mapa con las poses corregidas, en voxeles de 3 cm (centro de los puntos, no el centro del voxel).
  6. LIMPIA: ruido suelto (poco apoyo alrededor); REFLEJOS del porcelanato (la casa en espejo debajo del piso: puntos que
     el lidar vio A TRAVES de un piso que si vio; una escalera que baja se ve por encima del borde y queda); GENTE Y COSAS
     QUE SE MOVIERON (los rayos pasan por donde estaban despues de la ultima vez que se los vio, o antes de la primera).
  7. NITIDO: proyecta cada punto sobre el plano local cuando la superficie es plana (paredes de 1 punto de espesor, no
     de 5 cm) y nivela el piso.
  8. SALIDA en SESION/hd/: mapa_hd.pcd (x y z: para localizar), mapa_hd_color.pcd (con color e intensidad: CloudCompare),
     planta.png (desde arriba), vista3d.png (perspectiva con sombreado EDL), visor.html (3D en el navegador, sin
     internet), trayectoria.csv, informe.txt / informe.json.
  Con --usar: copia mapa_hd.pcd a ~/.go2_v2/mapas/mapa_ultimo.pcd (el viejo queda como mapa_ultimo_antes_hd.pcd).

Probado con una casa simulada (pruebas/prueba_mapa_hd.py): deriva, mapa doble, salto del SLAM, reflejos, una persona
caminando, paredes de 12 cm, patas de mesa, una escalera que baja.
"""
import argparse
import base64
import json
import math
import os
import shutil
import struct
import sys
import time
import zlib

import numpy as np

try:
    from . import sesion as SES
except ImportError:          # corrido como script
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import sesion as SES     # noqa: E402

VERSION = 1
T0 = time.time()


def log(s):
    print(s, flush=True)


def etapa(pct, s):
    log("[%3d%%] %s   (%.0f s)" % (pct, s, time.time() - T0))


# ======================================================================= voxeles / vecinos
_B = 21
_O = 1 << (_B - 1)
_OFS27 = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], np.int64)
_D27 = (_OFS27[:, 0] << (2 * _B)) + (_OFS27[:, 1] << _B) + _OFS27[:, 2]


def clave(ijk):
    ijk = np.asarray(ijk, np.int64) + _O
    return (ijk[:, 0] << (2 * _B)) | (ijk[:, 1] << _B) | ijk[:, 2]


# celda + "de que lado se la vio" (6 clases): las dos caras de una pared quedan separadas
_O20 = 1 << 19
_D27C = (((_OFS27[:, 0] << 40) + (_OFS27[:, 1] << 20) + _OFS27[:, 2]) << 3)


def clave_clase(ijk, clase):
    ijk = np.asarray(ijk, np.int64) + _O20
    return (((ijk[:, 0] << 40) | (ijk[:, 1] << 20) | ijk[:, 2]) << 3) | np.asarray(clase, np.int64)


def clase_vista(v):
    """Direccion desde donde se vio (punto -> lidar) -> 0..5 (eje dominante y signo)."""
    a = np.argmax(np.abs(v), axis=1)
    return 2 * a + (v[np.arange(len(v)), a] < 0)


def celdas(p, v):
    return np.floor(np.asarray(p, np.float64) / v).astype(np.int64)


def voxel_centros(p, v, w=None):
    """Centroides de los puntos por voxel de lado v -> (c, cuenta)."""
    if len(p) == 0:
        return np.zeros((0, 3)), np.zeros(0, np.int64)
    k = clave(celdas(p, v))
    uk, inv = np.unique(k, return_inverse=True)
    w = np.ones(len(p)) if w is None else w
    sw = np.bincount(inv, w)
    c = np.stack([np.bincount(inv, w * p[:, i]) for i in range(3)], 1) / sw[:, None]
    return c, np.bincount(inv)


class Rejilla(object):
    """Puntos (uno por celda de lado v) con busqueda del vecino mas cercano en las 27 celdas de alrededor."""

    def __init__(self, p, v):
        self.v = float(v)
        p = np.asarray(p, np.float64)
        k = clave(celdas(p, v))
        o = np.argsort(k, kind="stable")
        k = k[o]
        prim = np.ones(len(k), bool)
        prim[1:] = k[1:] != k[:-1]
        self.k = k[prim]
        self.p = p[o][prim]
        self.n = None
        self.plano = None

    def indice(self, kq):
        if len(self.k) == 0:
            return np.full(np.shape(kq), -1, np.int64)
        pos = np.minimum(np.searchsorted(self.k, kq), len(self.k) - 1)
        return np.where(self.k[pos] == kq, pos, -1)

    def vecinos(self, q):
        kq = clave(celdas(q, self.v))
        return self.indice((kq[:, None] + _D27[None, :]).ravel()).reshape(-1, 27)

    def cercano(self, q):
        idx = self.vecinos(q)
        P = self.p[np.maximum(idx, 0)]
        d2 = ((P - q[:, None, :]) ** 2).sum(-1)
        d2[idx < 0] = np.inf
        j = np.argmin(d2, axis=1)
        a = np.arange(len(q))
        return idx[a, j], np.sqrt(d2[a, j])

    def normales(self, min_vec=5, curv_max=0.06):
        idx = self.vecinos(self.p)
        m = idx >= 0
        P = self.p[np.maximum(idx, 0)]
        cnt = m.sum(1)
        mu = (P * m[..., None]).sum(1) / np.maximum(cnt, 1)[:, None]
        D = (P - mu[:, None, :]) * m[..., None]
        C = np.einsum("nki,nkj->nij", D, D) / np.maximum(cnt, 1)[:, None, None]
        w, V = np.linalg.eigh(C)
        self.n = V[:, :, 0]
        curv = w[:, 0] / np.maximum(w.sum(1), 1e-12)
        self.plano = (cnt >= min_vec) & (curv < curv_max)
        return self


# ======================================================================= angulos
def envolver(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def rz(a):
    a = np.asarray(a, np.float64)
    c, s = np.cos(a), np.sin(a)
    R = np.zeros(a.shape + (3, 3))
    R[..., 0, 0] = c
    R[..., 0, 1] = -s
    R[..., 1, 0] = s
    R[..., 1, 1] = c
    R[..., 2, 2] = 1
    return R


def yaw_de(R):
    return np.arctan2(R[..., 1, 0], R[..., 0, 0])


# ======================================================================= tramos y nodos
def tramos(t, pos, yaw):
    """Corta donde el SLAM salto o se reinicio (el perro no camina 3 m/s ni gira 4 rad/s)."""
    dt = np.diff(t)
    d = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    dy = np.abs(envolver(np.diff(yaw)))
    corte = (dt <= 0) | (d > np.maximum(0.6, 3.0 * np.maximum(dt, 0))) | (dy > np.maximum(0.8, 4.0 * np.maximum(dt, 0)))
    corte |= (dt > 5.0) & (d > 0.5)
    seg = np.zeros(len(t), np.int64)
    seg[1:] = np.cumsum(corte)
    return seg, int(corte.sum())


def armar_nodos(pos, yaw, seg, usar, paso_d, paso_yaw):
    """Anclas: la primera nube buena de cada tramo y despues cada paso_d m de camino o paso_yaw de giro."""
    S = len(pos)
    camino = np.zeros(S)
    camino[1:] = np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1) * (seg[1:] == seg[:-1]))
    anc = []
    for s in range(S):
        if not usar[s]:
            continue
        if not anc or seg[s] != seg[anc[-1]]:
            anc.append(s)
            continue
        a = anc[-1]
        if camino[s] - camino[a] >= paso_d or abs(envolver(yaw[s] - yaw[a])) >= paso_yaw:
            anc.append(s)
    return np.array(anc, np.int64), camino


def puntos_mundo(S, s, R=None, tr=None):
    """Puntos de la nube s en el mapa (con la pose R, tr; por defecto la del SLAM)."""
    p = SES.nube(S, s)
    R = S["R"][s] if R is None else R
    tr = S["pos"][s] if tr is None else tr
    return p @ R.T + tr


class Nodo(object):
    pass


def submapas(S, anc, camino, seg, usar, radio_cam=1.2, max_nubes=40, alcance=10.0):
    """Para cada ancla: las nubes de alrededor (mismo tramo, +-radio_cam de camino) en el marco local del nodo
    (origen en la pose, rumbo del nodo; la vertical del SLAM) a 10 cm."""
    yaw = yaw_de(S["R"])
    nodos = []
    for k, a in enumerate(anc):
        mism = np.nonzero((seg == seg[a]) & usar & (np.abs(camino - camino[a]) <= radio_cam) &
                          (np.abs(S["t"] - S["t"][a]) < 12.0))[0]
        if len(mism) > max_nubes:
            mism = mism[np.linspace(0, len(mism) - 1, max_nubes).astype(int)]
        pts = []
        Rinv = rz(-yaw[a])
        for s in mism:
            p = puntos_mundo(S, s)
            r = np.linalg.norm(p - S["pos"][s], axis=1)
            p = p[(r < alcance) & (r > 0.35)]
            pts.append((p - S["pos"][a]) @ Rinv.T)
        P = np.vstack(pts) if pts else np.zeros((0, 3))
        n = Nodo()
        n.a = int(a)
        n.k = k
        n.seg = int(seg[a])
        n.cam = float(camino[a])
        n.p, _ = voxel_centros(P, 0.1)
        n.niveles = {}
        n.sc = None
        nodos.append(n)
    return nodos


_CACHE = []        # (nodo, v) con niveles armados: se guardan los ultimos 120 (si no, cientos de MB)


def nivel(n, v):
    if v not in n.niveles:
        c, _ = voxel_centros(n.p, v) if v > 0.1 else (n.p, None)
        n.niveles[v] = Rejilla(c, v).normales()
        _CACHE.append((n, v))
        while len(_CACHE) > 120:
            viejo, vv = _CACHE.pop(0)
            viejo.niveles.pop(vv, None)
    return n.niveles[v]


# ======================================================================= scan context (huella del lugar)
SC_AN, SC_SEC, SC_R = 20, 60, 10.0


def scan_context(p):
    r = np.hypot(p[:, 0], p[:, 1])
    ok = (r > 0.4) & (r < SC_R)
    p, r = p[ok], r[ok]
    ia = np.minimum((r / SC_R * SC_AN).astype(int), SC_AN - 1)
    ise = np.minimum(((np.arctan2(p[:, 1], p[:, 0]) + np.pi) / (2 * np.pi) * SC_SEC).astype(int), SC_SEC - 1)
    h = np.clip(p[:, 2] + 0.6, 0, 3.0)
    M = np.zeros((SC_AN, SC_SEC))
    np.maximum.at(M, (ia, ise), h)
    return M


def sc_distancia(A, B):
    """(distancia 0..1, corrimiento en sectores de B para parecerse a A)."""
    na = np.linalg.norm(A, axis=0)
    nb = np.linalg.norm(B, axis=0)
    An = A / np.maximum(na, 1e-9)
    Bn = B / np.maximum(nb, 1e-9)
    C = An.T @ Bn                      # C[c, d] = cos(col c de A, col d de B)
    va = na > 0
    vb = nb > 0
    best, kbest = 2.0, 0
    cols = np.arange(SC_SEC)
    for k in range(SC_SEC):
        d = (cols + k) % SC_SEC
        m = va & vb[d]
        if m.sum() < 6:
            continue
        val = 1 - C[cols[m], d[m]].mean()
        if val < best:
            best, kbest = val, k
    return best, kbest


# ======================================================================= registro (2D + ICP 4 grados)
def huella2d(p, res=0.1, medio=80):
    """Ocupacion 2D de lo vertical (paredes, muebles) alrededor del origen: (2*medio)^2 celdas."""
    m = (p[:, 2] > -0.25) & (p[:, 2] < 1.3)
    q = np.floor(p[m, :2] / res).astype(int) + medio
    ok = (q >= 0).all(1) & (q < 2 * medio).all(1)
    G = np.zeros((2 * medio, 2 * medio), np.float32)
    G[q[ok, 0], q[ok, 1]] = 1
    return G


def _dilatar(G):
    D = G.copy()
    D[1:] = np.maximum(D[1:], G[:-1])
    D[:-1] = np.maximum(D[:-1], G[1:])
    E = D.copy()
    E[:, 1:] = np.maximum(E[:, 1:], D[:, :-1])
    E[:, :-1] = np.maximum(E[:, :-1], D[:, 1:])
    return E


def buscar_2d(src, tgt, x0, yaws, radio, res=0.1):
    """Mejor (dx, dy, yaw) para poner src sobre tgt: correlacion 2D (FFT) de las huellas, probando 'yaws'."""
    medio = 80
    T = _dilatar(huella2d(tgt, res, medio))
    nT = max(T.sum(), 1)
    FT = None
    tam = 4 * medio
    best = (-1.0, 0.0, 0.0, x0[3])
    r = int(radio / res)
    for yw in yaws:
        q = src @ rz(yw).T
        q[:, :2] += x0[:2]
        Sg = huella2d(q, res, medio)
        ns = Sg.sum()
        if ns < 20:
            continue
        if FT is None:
            FT = np.fft.rfft2(T, (tam, tam))
        cor = np.fft.irfft2(FT * np.conj(np.fft.rfft2(Sg, (tam, tam))), (tam, tam))
        # cor[u, v] = sum T[i+u, j+v] S[i, j]: corrimiento (u, v) de S
        cor = np.roll(np.roll(cor, r, 0), r, 1)[:2 * r + 1, :2 * r + 1]
        u, v = np.unravel_index(np.argmax(cor), cor.shape)
        val = cor[u, v] / min(ns, nT)
        if val > best[0]:
            best = (float(val), (u - r) * res, (v - r) * res, yw)
    return best


def icp4(src, tgt, x0, niveles=((0.4, 12), (0.2, 10), (0.1, 12))):
    """ICP punto-plano con 4 grados (x y z rumbo): src (puntos del nodo i, marco local i) sobre el nodo tgt.
    x = (tx, ty, tz, yaw): p_tgt = Rz(yaw) p_src + t. Devuelve (x, info)."""
    x = np.array(x0, np.float64)
    fuentes = {}
    for v, iters in niveles:
        T = nivel(tgt, v)
        if v not in fuentes:
            fuentes[v] = voxel_centros(src, v)[0] if v > 0.1 else src
        S = fuentes[v]
        if len(S) < 30 or len(T.p) < 30:
            return x, None
        for _ in range(iters):
            q = S @ rz(x[3]).T + x[:3]
            idx, d = T.cercano(q)
            ok = (idx >= 0) & (d < 1.5 * v)
            ok[ok] &= T.plano[idx[ok]]
            if ok.sum() < 30:
                break
            n = T.n[idx[ok]]
            r = np.einsum("ij,ij->i", n, q[ok] - T.p[idx[ok]])
            qs = q[ok] - x[:3]
            J = np.c_[n, n[:, 1] * qs[:, 0] - n[:, 0] * qs[:, 1]]
            k = 0.5 * v
            w = np.where(np.abs(r) < k, 1.0, k / np.maximum(np.abs(r), 1e-9))
            H = J.T @ (J * w[:, None])
            g = J.T @ (w * r)
            dx = -np.linalg.solve(H + 1e-6 * np.eye(4), g)
            x += dx
            if np.abs(dx[:3]).max() < 0.002 and abs(dx[3]) < 0.0005:
                break
    T = nivel(tgt, 0.1)
    q = src @ rz(x[3]).T + x[:3]
    idx, d = T.cercano(q)
    cerca = (idx >= 0) & (d < 0.15)
    ok = cerca & T.plano[np.maximum(idx, 0)] & (idx >= 0)
    if ok.sum() < 30:
        return x, None
    n = T.n[idx[ok]]
    r = np.einsum("ij,ij->i", n, q[ok] - T.p[idx[ok]])
    qs = q[ok] - x[:3]
    J = np.c_[n, n[:, 1] * qs[:, 0] - n[:, 0] * qs[:, 1]]
    inl = np.abs(r) < 0.1
    H = J[inl].T @ J[inl]
    # que parte de src cae donde tgt tiene algo (para el solape): puntos de src con algun vecino de tgt a 0.5 m
    T4 = nivel(tgt, 0.4)
    i4, d4 = T4.cercano(q)
    zona = (i4 >= 0) & (d4 < 0.6)
    info = dict(ajuste=float(cerca[zona].mean()) if zona.sum() > 30 else 0.0,
                solape=float(zona.mean()), rmse=float(np.sqrt(np.mean(r[inl] ** 2))) if inl.sum() else 1.0,
                n=int(inl.sum()), H=H)
    return x, info


# ======================================================================= grafo de poses (4 grados)
def _residuos(X, I, J, Z):
    pi, pj = X[I], X[J]
    c, s = np.cos(pi[:, 3]), np.sin(pi[:, 3])
    d = pj[:, :3] - pi[:, :3]
    e = np.empty((len(I), 4))
    e[:, 0] = c * d[:, 0] + s * d[:, 1] - Z[:, 0]
    e[:, 1] = -s * d[:, 0] + c * d[:, 1] - Z[:, 1]
    e[:, 2] = d[:, 2] - Z[:, 2]
    e[:, 3] = envolver(pj[:, 3] - pi[:, 3] - Z[:, 3])
    return e, c, s, d


def optimizar(X0, I, J, Z, OM, lazo, previas, iters=25, phi=5.0, Xini=None, n_mc=5):
    """Gauss-Newton denso (N <= ~900 nodos). previas: [(nodo, peso)] que tiran hacia X0 (el ancla y cada tramo).
    Arranca de Xini (la solucion anterior) y las primeras n_mc vueltas son minimos cuadrados puros (si el arranque esta
    lejos, DCS ignoraria lazos buenos); despues DCS baja el peso de los lazos que no cierran con el resto.
    Devuelve (X, escala DCS por arista, chi2 por arista)."""
    X = (X0 if Xini is None else Xini).copy()
    N, E = len(X0), len(I)
    w = np.ones(E)
    chi2 = np.zeros(E)
    for it in range(iters):
        e, c, s, d = _residuos(X, I, J, Z)
        chi2 = np.einsum("ei,eij,ej->e", e, OM, e)
        w = np.ones(E)
        if lazo.any() and (it >= n_mc or Xini is not None):
            w[lazo] = np.minimum(1.0, 2 * phi / (phi + chi2[lazo])) ** 2
        A = np.zeros((E, 4, 4))
        B = np.zeros((E, 4, 4))
        A[:, 0, 0], A[:, 0, 1], A[:, 1, 0], A[:, 1, 1] = -c, -s, s, -c
        A[:, 2, 2] = -1
        A[:, 0, 3] = -s * d[:, 0] + c * d[:, 1]
        A[:, 1, 3] = -c * d[:, 0] - s * d[:, 1]
        A[:, 3, 3] = -1
        B[:, 0, 0], B[:, 0, 1], B[:, 1, 0], B[:, 1, 1] = c, s, -s, c
        B[:, 2, 2] = 1
        B[:, 3, 3] = 1
        Ow = OM * w[:, None, None]
        AtO = np.einsum("eki,ekj->eij", A, Ow)
        BtO = np.einsum("eki,ekj->eij", B, Ow)
        H = np.zeros((4 * N, 4 * N))
        g = np.zeros(4 * N)
        r4 = np.arange(4)
        for blk, fi, fj in ((AtO @ A, I, I), (AtO @ B, I, J), (BtO @ A, J, I), (BtO @ B, J, J)):
            rows = (4 * fi[:, None, None] + r4[None, :, None]) * np.ones((1, 1, 4), np.int64)
            cols = (4 * fj[:, None, None] + r4[None, None, :]) * np.ones((1, 4, 1), np.int64)
            np.add.at(H, (rows.ravel(), cols.ravel()), blk.ravel())
        for vec, fi in ((np.einsum("eij,ej->ei", AtO, e), I), (np.einsum("eij,ej->ei", BtO, e), J)):
            np.add.at(g, (4 * fi[:, None] + r4[None, :]).ravel(), vec.ravel())
        for k, peso in previas:
            dk = X[k] - X0[k]
            dk[3] = envolver(dk[3])
            H[4 * k:4 * k + 4, 4 * k:4 * k + 4] += peso * np.eye(4)
            g[4 * k:4 * k + 4] += peso * dk
        H[np.arange(4 * N), np.arange(4 * N)] += 1e-9
        try:
            dx = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        X += dx.reshape(N, 4)
        X[:, 3] = envolver(X[:, 3])
        if np.abs(dx).max() < 1e-5 and it >= n_mc:
            break
    e, _, _, _ = _residuos(X, I, J, Z)
    chi2 = np.einsum("ei,eij,ej->e", e, OM, e)
    if lazo.any():
        w[lazo] = np.minimum(1.0, 2 * phi / (phi + chi2[lazo])) ** 2
    return X, w, chi2


def info_odom(dxy, dz, dyaw):
    """Confianza en el SLAM entre dos nodos seguidos (FAST-LIO: ~1 % de lo caminado, mas al girar)."""
    sxy = 0.01 + 0.01 * dxy
    sz = 0.01 + 0.01 * dxy
    syaw = 0.003 + 0.004 * dxy + 0.01 * abs(dyaw)
    return np.diag([1 / sxy ** 2, 1 / sxy ** 2, 1 / sz ** 2, 1 / syaw ** 2])


def info_lazo(H, rmse, n):
    """La confianza del ICP en cada direccion (un pasillo no fija el avance), normalizada: lo mejor ~2 cm / 0.3 grados."""
    Ht = H[:3, :3]
    lam = np.linalg.eigvalsh(Ht)
    if lam[-1] <= 0:
        return None
    sig = max(rmse, 0.015)
    escala = 1.0 / lam[-1] / sig ** 2
    Om = H * escala
    # rumbo: tope de confianza (0.3 grados)
    Om[3, 3] = min(Om[3, 3], 1 / math.radians(0.3) ** 2)
    Om += np.eye(4) * 1e-3
    return Om


# ======================================================================= lazos
class Lazos(object):
    def __init__(self, nodos, X):
        self.nodos = nodos
        self.X = X
        self.probados = set()
        self.aceptados = []      # (j, i, z, Om, info)
        self.n_icp = 0
        self.rechazos = {}

    def relativa(self, X, j, i):
        c, s = math.cos(X[j, 3]), math.sin(X[j, 3])
        d = X[i, :3] - X[j, :3]
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2], envolver(X[i, 3] - X[j, 3])])

    def verificar(self, j, i, x0, yaws, radio):
        """Alinea el nodo i sobre el j. Devuelve (z, Om, info) o None."""
        self.n_icp += 1
        ni, nj = self.nodos[i], self.nodos[j]
        if len(ni.p) < 80 or len(nj.p) < 80:
            return self._no("pocos puntos")
        val, dx, dy, yw = buscar_2d(ni.p, nj.p, x0, yaws, radio)
        if val < 0.25:
            return self._no("no se parecen (2D %.2f)" % val)
        xi = np.array([x0[0] + dx, x0[1] + dy, x0[2], yw])
        x, info = icp4(ni.p, nj, xi)
        if info is None:
            return self._no("icp sin puntos")
        if info["solape"] < 0.35 or info["ajuste"] < 0.6 or info["rmse"] > 0.045:
            return self._no("no encaja (solape %.2f, ajuste %.2f, error %.3f)" % (info["solape"], info["ajuste"],
                                                                                 info["rmse"]))
        # el ICP no se tiene que ir lejos de la busqueda 2D (si se fue, encontro otra cosa)
        if np.hypot(x[0] - xi[0], x[1] - xi[1]) > 0.5 or abs(envolver(x[3] - xi[3])) > math.radians(8):
            return self._no("icp se fue")
        Om = info_lazo(info["H"], info["rmse"], info["n"])
        if Om is None:
            return self._no("degenerado")
        return x, Om, info

    def _no(self, por):
        k = por.split(" (")[0]
        self.rechazos[k] = self.rechazos.get(k, 0) + 1
        return None

    def ronda_cercanos(self, X, grupo, cam_min=4.0, max_cand=500):
        """Lazos por cercania con las poses actuales. Entre tramos distintos solo si ya estan en el mismo marco (grupo:
        unidos por unir_tramos); si no, la cercania no significa nada (el SLAM salto)."""
        N = len(self.nodos)
        P = X[:, :3]
        seg = np.array([n.seg for n in self.nodos])
        cam = np.array([n.cam for n in self.nodos])
        dxy = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
        dz = np.abs(P[:, None, 2] - P[None, :, 2])
        mismo = seg[:, None] == seg[None, :]
        junto = grupo[:, None] == grupo[None, :]
        dcam = np.abs(cam[:, None] - cam[None, :])
        rmax = np.where(mismo, np.minimum(6.0, 1.5 + 0.04 * dcam), 2.0)
        ok = (dxy < rmax) & (dz < 1.0) & np.where(mismo, dcam > cam_min, junto)
        ok &= np.tril(np.ones((N, N), bool), -1)          # j < i
        cands = []
        ultimo = -10
        for i in range(N):
            js = np.nonzero(ok[i])[0]
            if len(js) == 0 or i - ultimo < 2:
                continue
            js = js[np.argsort(dxy[i, js])]
            hecho = False
            for j in js[:2]:
                if (int(j), i) in self.probados:
                    continue
                cands.append((dxy[i, j], int(j), i))
                hecho = True
            if hecho:
                ultimo = i
        cands.sort()
        nuevos = 0
        for _, j, i in cands[:max_cand]:
            self.probados.add((j, i))
            x0 = self.relativa(X, j, i)
            dc = abs(cam[i] - cam[j]) if seg[i] == seg[j] else 20.0
            ang = min(math.radians(15), math.radians(3) + 0.004 * dc)
            yaws = x0[3] + np.linspace(-ang, ang, 2 * int(math.ceil(ang / math.radians(3))) + 1)
            r = self.verificar(j, i, x0, yaws, radio=min(3.0, 0.8 + 0.03 * dc))
            if r is not None:
                self.aceptados.append((j, i) + r)
                nuevos += 1
        return nuevos

    def huellas_entre_grupos(self, grupo, max_por_nodo=1, max_cand=400):
        """Mismo lugar visto desde tramos que todavia no estan en el mismo marco: scan context (no depende del rumbo
        ni de donde cree el SLAM que esta) + verificacion. Devuelve los lazos verificados SIN aceptarlos (los decide
        unir_tramos por consenso)."""
        N = len(self.nodos)
        for n in self.nodos:
            if n.sc is None:
                n.sc = scan_context(n.p)
        RK = np.array([n.sc.mean(1) for n in self.nodos])
        cands = []
        for i in range(N):
            js = np.nonzero(grupo != grupo[i])[0]
            js = js[js < i]
            js = js[[(int(j), i) not in self.probados for j in js]] if len(js) else js
            if len(js) == 0:
                continue
            dr = np.linalg.norm(RK[js] - RK[i], axis=1)      # anillos: no dependen del rumbo
            for j in js[np.argsort(dr)[:6]]:
                dsc, k = sc_distancia(self.nodos[j].sc, self.nodos[i].sc)
                if dsc < 0.3:
                    cands.append((dsc, int(j), i, k))
        cands.sort()
        hechos = {}
        salida = []
        for dsc, j, i, k in cands[:max_cand]:
            if hechos.get(i, 0) >= max_por_nodo:
                continue
            self.probados.add((j, i))
            yaw0 = -k * 2 * np.pi / SC_SEC
            yaws = yaw0 + np.radians(np.arange(-9, 10, 3))
            r = self.verificar(j, i, np.array([0.0, 0.0, 0.0, yaw0]), yaws, radio=3.5)
            if r is not None:
                salida.append((j, i) + r)
                hechos[i] = hechos.get(i, 0) + 1
        return salida


def _componer(Xa, z):
    """Pose de i en el marco de j: X_j (+) z."""
    c, s = math.cos(Xa[3]), math.sin(Xa[3])
    return np.array([Xa[0] + c * z[0] - s * z[1], Xa[1] + s * z[0] + c * z[1], Xa[2] + z[2], Xa[3] + z[3]])


def _transf_entre(Xi, Xi_en_j):
    """Transformacion (x, y, z, rumbo) que lleva el marco del tramo de i al del tramo de j."""
    th = envolver(Xi_en_j[3] - Xi[3])
    c, s = math.cos(th), math.sin(th)
    return np.array([Xi_en_j[0] - (c * Xi[0] - s * Xi[1]), Xi_en_j[1] - (s * Xi[0] + c * Xi[1]),
                     Xi_en_j[2] - Xi[2], th])


def _aplicar(T, X):
    c, s = math.cos(T[3]), math.sin(T[3])
    Y = X.copy()
    Y[:, 0] = c * X[:, 0] - s * X[:, 1] + T[0]
    Y[:, 1] = s * X[:, 0] + c * X[:, 1] + T[1]
    Y[:, 2] = X[:, 2] + T[2]
    Y[:, 3] = envolver(X[:, 3] + T[3])
    return Y


def unir_tramos(lazos, X, grupo, min_votos=2, tol_m=0.35, tol_grados=4.0):
    """Une grupos de tramos (marcos distintos: el SLAM salto o se reinicio) solo si VARIOS lazos verificados dicen la
    misma transformacion (un lugar parecido engana a uno, no a varios a la vez). Devuelve (X en el marco unido, grupo
    nuevo, lazos aceptados, uniones)."""
    X = X.copy()
    grupo = grupo.copy()
    aceptados = []
    uniones = 0
    pendientes = list(lazos)
    while True:
        por_par = {}
        for lz in pendientes:
            j, i = lz[0], lz[1]
            if grupo[i] == grupo[j]:
                continue
            T = _transf_entre(X[i], _componer(X[j], lz[2]))
            por_par.setdefault((grupo[j], grupo[i]), []).append((T, lz))
        mejor = None
        for (gj, gi), L in por_par.items():
            nodos_i = np.nonzero(grupo == gi)[0]
            c = X[nodos_i, :3].mean(0)
            for T, _ in L:
                pc = _aplicar(T, np.r_[c, 0.0][None, :])[0]
                votos = []
                for T2, lz2 in L:
                    pc2 = _aplicar(T2, np.r_[c, 0.0][None, :])[0]
                    if np.linalg.norm(pc2[:3] - pc[:3]) < tol_m and abs(envolver(T2[3] - T[3])) < math.radians(tol_grados):
                        votos.append(lz2)
                if len(votos) >= min_votos and (mejor is None or len(votos) > len(mejor[3])):
                    mejor = (gj, gi, T, votos)
        if mejor is None:
            break
        gj, gi, T, votos = mejor
        mover = grupo == gi
        X[mover] = _aplicar(T, X[mover])
        grupo[mover] = gj
        aceptados += votos
        uniones += 1
        pendientes = [lz for lz in pendientes if not any(lz is v for v in votos)]
    return X, grupo, aceptados, uniones


def componentes(N, aristas):
    padre = list(range(N))

    def raiz(a):
        while padre[a] != a:
            padre[a] = padre[padre[a]]
            a = padre[a]
        return a
    for a, b in aristas:
        ra, rb = raiz(a), raiz(b)
        if ra != rb:
            padre[ra] = rb
    return np.array([raiz(a) for a in range(N)])


# ======================================================================= poses corregidas de cada nube
def corregir_nubes(S, anc, seg, Xv, Xn, camino, vivo):
    """Pose nueva de cada nube: mezcla de la correccion de los dos nodos entre los que esta (sin escalones)."""
    Sn = len(S["t"])
    yaw = yaw_de(S["R"])
    R = np.empty_like(S["R"])
    P = np.empty_like(S["pos"])
    ok = np.zeros(Sn, bool)
    nodo_de = np.searchsorted(anc, np.arange(Sn), side="right") - 1
    for s in range(Sn):
        k = nodo_de[s]
        if k < 0 or seg[anc[k]] != seg[s] or not vivo[k]:
            continue
        k2 = k + 1 if (k + 1 < len(anc) and seg[anc[k + 1]] == seg[s] and vivo[k + 1]) else k
        if k2 != k and camino[anc[k2]] - camino[anc[k]] > 1e-3:
            f = np.clip((camino[s] - camino[anc[k]]) / (camino[anc[k2]] - camino[anc[k]]), 0, 1)
        elif k2 != k:
            f = np.clip((s - anc[k]) / max(anc[k2] - anc[k], 1), 0, 1)
        else:
            f = 0.0
        pos = S["pos"][s]
        tot_d = 0.0
        tot_p = np.zeros(3)
        for kk, wk in ((k, 1 - f), (k2, f)):
            dth = envolver(Xn[kk, 3] - Xv[kk, 3])
            tot_p += wk * (rz(dth) @ (pos - Xv[kk, :3]) + Xn[kk, :3])
            tot_d += wk * dth
        P[s] = tot_p
        R[s] = rz(tot_d) @ S["R"][s]
        ok[s] = True
    del yaw
    return R, P, ok


# ======================================================================= el mapa: acumulador
class Acumulador(object):
    """Voxeles de lado v: en cuantas nubes distintas se vio cada uno (ns), centroide pesado e intensidad.
    Junta de a lotes y consolida cada tanto (un solo np.unique grande en vez de uno por lote)."""

    def __init__(self, v, centroide=True):
        self.v = float(v)
        self.cen = centroide
        self.k = np.zeros(0, np.int64)
        self.ns = np.zeros(0)
        self.sw = np.zeros(0)
        self.sp = np.zeros((0, 3))
        self.si = np.zeros(0)
        self.sv = np.zeros((0, 3))
        self.s0 = np.zeros(0, np.int64)      # primera y ultima nube (indice) que vio cada voxel
        self.s1 = np.zeros(0, np.int64)
        self.pend = []
        self.n_pend = 0

    def agregar(self, p, sid, w=None, inten=None, vista=None):
        if len(p) == 0:
            return
        k = clave(celdas(p, self.v))
        o = np.lexsort((sid, k))
        ks, ss = k[o], sid[o]
        nuevo = np.ones(len(ks), bool)
        nuevo[1:] = (ks[1:] != ks[:-1]) | (ss[1:] != ss[:-1])
        uk, inv = np.unique(k, return_inverse=True)
        d = [uk, np.bincount(np.searchsorted(uk, ks[nuevo]), minlength=len(uk)).astype(np.float64)]
        ini = np.nonzero(np.r_[True, ks[1:] != ks[:-1]])[0]           # grupos por voxel, nubes en orden
        fin = np.r_[ini[1:], len(ks)] - 1
        d0, d1 = ss[ini], ss[fin]
        if self.cen:
            w = np.ones(len(p)) if w is None else w
            d.append(np.bincount(inv, w, minlength=len(uk)))
            d.append(np.stack([np.bincount(inv, w * p[:, i], minlength=len(uk)) for i in range(3)], 1))
            d.append(np.bincount(inv, w * (inten if inten is not None else 0), minlength=len(uk)))
            vv = np.zeros((len(p), 3)) if vista is None else vista
            d.append(np.stack([np.bincount(inv, w * vv[:, i], minlength=len(uk)) for i in range(3)], 1))
        d += [d0, d1]
        self.pend.append(d)
        self.n_pend += len(uk)
        if self.n_pend > 1.5e6:          # (cada entrada ~90 bytes: no juntar de mas)
            self.consolidar()

    def consolidar(self):
        if not self.pend:
            return
        k = np.concatenate([self.k] + [d[0] for d in self.pend])
        uk, inv = np.unique(k, return_inverse=True)
        M = len(uk)
        o = np.argsort(inv, kind="stable")
        ini = np.searchsorted(inv[o], np.arange(M))
        s0 = np.concatenate([self.s0] + [d[-2] for d in self.pend])[o]
        s1 = np.concatenate([self.s1] + [d[-1] for d in self.pend])[o]
        self.s0, self.s1 = np.minimum.reduceat(s0, ini), np.maximum.reduceat(s1, ini)
        self.ns = np.bincount(inv, np.concatenate([self.ns] + [d[1] for d in self.pend]), minlength=M)
        if self.cen:
            self.sw = np.bincount(inv, np.concatenate([self.sw] + [d[2] for d in self.pend]), minlength=M)
            sp = np.concatenate([self.sp] + [d[3] for d in self.pend])
            self.sp = np.stack([np.bincount(inv, sp[:, i], minlength=M) for i in range(3)], 1)
            self.si = np.bincount(inv, np.concatenate([self.si] + [d[4] for d in self.pend]), minlength=M)
            sv = np.concatenate([self.sv] + [d[5] for d in self.pend])
            self.sv = np.stack([np.bincount(inv, sv[:, i], minlength=M) for i in range(3)], 1)
        self.k = uk
        self.pend = []
        self.n_pend = 0

    def centros(self):
        self.consolidar()
        return self.sp / np.maximum(self.sw, 1e-12)[:, None]

    def buscar(self, kq):
        self.consolidar()
        if len(self.k) == 0:
            return np.full(len(kq), -1)
        pos = np.minimum(np.searchsorted(self.k, kq), len(self.k) - 1)
        return np.where(self.k[pos] == kq, pos, -1)


def fusionar(S, R, P, ok, v, lote=250):
    fino = Acumulador(v)
    idx = np.nonzero(ok)[0]
    for b in range(0, len(idx), lote):
        ss = idx[b:b + lote]
        pts, sid, ww, ii, vv = [], [], [], [], []
        for s in ss:
            q = SES.nube(S, s)
            r = np.linalg.norm(q, axis=1)
            m = (r > 0.35) & (r < 25.0)
            vv.append(-(q[m] / r[m, None]) @ R[s].T)
            q = q[m] @ R[s].T + P[s]
            pts.append(q)
            sid.append(np.full(len(q), s, np.int64))
            ww.append(1.0 / (1.0 + (r[m] / 6.0) ** 2))
            ii.append(S["inten"][S["ini"][s]:S["ini"][s + 1]][m].astype(np.float64))
        if not pts:
            continue
        p = np.vstack(pts)
        sid = np.concatenate(sid)
        fino.agregar(p, sid, np.concatenate(ww), np.concatenate(ii), np.vstack(vv))
    fino.consolidar()
    return fino


# ======================================================================= normales por momentos (rapido, millones)
def momentos_normales(C, celda, clase=None):
    """Plano local (ventana de 3x3x3 celdas) de cada punto de C: normal, centro, 'curvatura' (l0 / suma), cuantos
    puntos y espesor (desvio a lo largo de la normal, m) y l1 (para distinguir plano de linea).
    clase (0..5, de que lado se vio cada punto): solo se juntan puntos vistos del mismo lado (las dos caras de una pared
    de 10 cm no se mezclan)."""
    if clase is None:
        k = clave(celdas(C, celda))
        D = _D27
    else:
        k = clave_clase(celdas(C, celda), clase)
        D = _D27C
    uk, inv = np.unique(k, return_inverse=True)
    M = len(uk)
    S0 = np.bincount(inv, minlength=M).astype(np.float64)
    S1 = np.stack([np.bincount(inv, C[:, i], minlength=M) for i in range(3)], 1)
    S2 = np.zeros((M, 3, 3))
    for a in range(3):
        for b in range(a, 3):
            S2[:, a, b] = np.bincount(inv, C[:, a] * C[:, b], minlength=M)
            S2[:, b, a] = S2[:, a, b]
    T0_ = np.zeros(M)
    T1 = np.zeros((M, 3))
    T2 = np.zeros((M, 3, 3))
    for d in D:
        pos = np.minimum(np.searchsorted(uk, uk + d), M - 1)
        hay = uk[pos] == uk + d
        T0_[hay] += S0[pos[hay]]
        T1[hay] += S1[pos[hay]]
        T2[hay] += S2[pos[hay]]
    mu = T1 / T0_[:, None]
    Cv = T2 / T0_[:, None, None] - np.einsum("ni,nj->nij", mu, mu)
    w, V = np.linalg.eigh(Cv)
    n = V[:, :, 0]
    curv = w[:, 0] / np.maximum(w.sum(1), 1e-12)
    momentos_normales.extra = (np.sqrt(np.maximum(w[:, 0], 0))[inv], np.sqrt(np.maximum(w[:, 1], 0))[inv])
    return n[inv], mu[inv], curv[inv], T0_[inv]


# ======================================================================= piso (2D)
def rellenar(G, iters):
    """Celdas sin dato (nan) toman el promedio de sus vecinas con dato (iters veces)."""
    G = G.copy()
    for _ in range(iters):
        falta = np.isnan(G)
        if not falta.any():
            break
        Gp = np.pad(G, 1, constant_values=np.nan)
        acc = np.zeros(G.shape)
        cnt = np.zeros(G.shape)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                sub = Gp[1 + di:1 + di + G.shape[0], 1 + dj:1 + dj + G.shape[1]]
                m = ~np.isnan(sub)
                acc[m] += sub[m]
                cnt[m] += 1
        nuevo = falta & (cnt > 0)
        G[nuevo] = acc[nuevo] / cnt[nuevo]
    return G


class Piso(object):
    """Altura del piso en una grilla de 'celda' m: lo que se ve horizontal debajo del perro, y donde camino."""

    def __init__(self, C, n, espesor, tray, celda=0.1):
        self.celda = celda
        lo = np.minimum(C[:, :2].min(0), tray[:, :2].min(0)) - 1.0
        hi = np.maximum(C[:, :2].max(0), tray[:, :2].max(0)) + 1.0
        self.lo = lo
        self.shape = tuple(np.ceil((hi - lo) / celda).astype(int) + 1)
        # 1) altura del perro (pose del SLAM) por zona, extendida a todo el mapa: "lo que esta debajo del perro"
        g2 = 0.5
        sh2 = tuple(np.ceil((hi - lo) / g2).astype(int) + 1)
        it = np.floor((tray[:, :2] - lo) / g2).astype(int)
        acc = np.zeros(sh2)
        cnt = np.zeros(sh2)
        np.add.at(acc, (it[:, 0], it[:, 1]), tray[:, 2])
        np.add.at(cnt, (it[:, 0], it[:, 1]), 1)
        zt = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
        zt = rellenar(zt, max(sh2))
        self.zt, self.g2 = zt, g2
        zref = self._zt(C[:, :2])
        # 2) piso visto: horizontal, finito, por debajo del perro (y no mas de ~1 m: el reflejo del techo tambien es un
        #    plano horizontal, 2-3 m debajo del piso). Primero suelto para medir el alto del perro, despues ajustado.
        horiz = (np.abs(n[:, 2]) > 0.9) & (espesor < 0.03) & (C[:, 2] < zref - 0.15)
        self.alto = 0.45
        for vuelta in range(2):
            abajo = 1.0 if vuelta == 0 else self.alto + 0.35
            cand = horiz & (C[:, 2] > zref - abajo)
            ic = self.idx(C[cand, :2])
            lin = ic[:, 0] * self.shape[1] + ic[:, 1]
            cnt = np.bincount(lin, minlength=self.shape[0] * self.shape[1]).reshape(self.shape)
            acc = np.bincount(lin, C[cand, 2], minlength=self.shape[0] * self.shape[1]).reshape(self.shape)
            self.visto = np.where(cnt >= 2, acc / np.maximum(cnt, 1), np.nan)
            # 3) alto del perro sobre el piso (mediana debajo de la trayectoria)
            itf = self.idx(tray[:, :2])
            zz = self.visto[itf[:, 0], itf[:, 1]]
            dif = tray[:, 2] - zz
            dif = dif[np.isfinite(dif) & (dif > 0.15) & (dif < 0.9)]
            if len(dif) > 20:
                self.alto = float(np.median(dif))
        # un parche de "piso" suelto MAS ABAJO que sus vecinos (el reflejo de algo horizontal) no es piso: un escalon de
        # verdad tiene vecinos a su misma altura (a lo ancho)
        V = self.visto
        Vp = np.pad(V, 2, constant_values=np.nan)
        vec = np.stack([Vp[2 + a:2 + a + V.shape[0], 2 + b:2 + b + V.shape[1]] for a in range(-2, 3)
                        for b in range(-2, 3) if a or b])                   # 5 x 5 (50 cm)
        with np.errstate(invalid="ignore"):
            igual = np.sum(np.abs(vec - V) < 0.03, axis=0)
            arriba = np.sum(vec > V + 0.06, axis=0)
        self.visto = np.where((igual < 2) & (arriba >= 1), np.nan, V)
        # donde camino: el piso es pose - alto (aunque no se vea: porcelanato oscuro, negro)
        Fw = np.full(self.shape, np.nan)
        sw = np.zeros(self.shape)
        aw = np.zeros(self.shape)
        np.add.at(aw, (itf[:, 0], itf[:, 1]), tray[:, 2] - self.alto)
        np.add.at(sw, (itf[:, 0], itf[:, 1]), 1)
        Fw[sw > 0] = aw[sw > 0] / sw[sw > 0]
        self.camino = Fw
        z = self.visto.copy()
        m = np.isnan(z) & ~np.isnan(Fw)
        z[m] = Fw[m]
        self.z = z
        self.z_lleno = rellenar(z, 3)

    def idx(self, xy):
        i = np.floor((xy - self.lo) / self.celda).astype(int)
        return np.clip(i, 0, np.array(self.shape) - 1)

    def _zt(self, xy):
        i = np.clip(np.floor((xy - self.lo) / self.g2).astype(int), 0, np.array(self.zt.shape) - 1)
        return self.zt[i[:, 0], i[:, 1]]

    def altura(self, xy):
        """Piso en (x, y): visto o caminado (o el de la zona: pose - alto)."""
        i = self.idx(xy)
        z = self.z_lleno[i[:, 0], i[:, 1]]
        falta = np.isnan(z)
        z[falta] = self._zt(xy[falta]) - self.alto
        return z

    def reflejos(self, C, vis, margen=0.06):
        """Reflejos del porcelanato (la casa en espejo DEBAJO del piso, tambien debajo de paredes y muebles): un punto que
        el lidar vio A TRAVES de un piso que si vio. vis = direccion media desde el punto hacia el lidar (de donde se lo
        vio): se sigue esa recta hasta la altura del piso y, si ahi hay piso visto, el punto esta del otro lado del piso.
        Una escalera que baja se ve por encima del borde (la recta cruza el hueco, no el piso): queda. Tambien: lo que
        esta debajo de donde camino el perro."""
        zref = self._zt(C[:, :2]) - self.alto
        abajo = C[:, 2] < zref - margen
        vz = vis[:, 2]
        t = np.where(vz > 0.05, (zref - C[:, 2]) / np.maximum(vz, 0.05), 0.0)
        xc = C[:, :2] + t[:, None] * vis[:, :2]
        lejos = t * np.hypot(vis[:, 0], vis[:, 1]) > 30.0
        i = self.idx(xc)
        zv = rellenar(self.visto, 1)[i[:, 0], i[:, 1]]          # piso visto donde la recta cruza su altura
        # y 30 cm mas alla (hacia el punto) la recta sigue DEBAJO de piso: atraveso el piso. Al borde de una escalera
        # la recta pasa por encima del canto y enseguida sale al hueco: eso no
        dh = np.hypot(xc[:, 0] - C[:, 0], xc[:, 1] - C[:, 1])
        dirh = (C[:, :2] - xc) / np.maximum(dh, 1e-9)[:, None]
        z2 = rellenar(self.visto, 2)
        i2 = self.idx(xc + 0.3 * dirh)
        zv2 = z2[i2[:, 0], i2[:, 1]]
        ip = self.idx(C[:, :2])
        zp = z2[ip[:, 0], ip[:, 1]]                  # y si esta cerca: que este DEBAJO de piso (no de un escalon)
        with np.errstate(invalid="ignore"):
            sigue = (np.abs(zv2 - zref) < 0.10) | ((dh < 0.32) & (np.abs(zp - zref) < 0.10) & (C[:, 2] < zp - 0.15))
            r1 = abajo & (vz > 0.05) & ~lejos & (np.abs(zv - zref) < 0.10) & (C[:, 2] < zv - margen) & sigue
            j = self.idx(C[:, :2])
            zw = self.camino[j[:, 0], j[:, 1]]
            r2 = ~np.isnan(zw) & (C[:, 2] < zw - 0.10)
        return r1 | r2


# ======================================================================= gente / cosas que se movieron (rayos)
def atravesados(S, R, P, ok, kf, C, n, v, s0=None, s1=None, presupuesto=4e7, lote=12, tol=0.03, holgura=1.0):
    """Para cada punto del mapa (voxel kf[i], centro C[i], normal n[i]): cuantas veces un rayo del lidar paso a menos de
    'tol' (1.5 cm) de el y SIGUIO de largo (pego mas lejos). Una pared no deja pasar rayos; donde estuvo una persona,
    despues pasan muchos. El rayo se corta antes de llegar a lo que pego: 12 cm o 4 % de la distancia, y mas si pega de
    costado (un rayo casi paralelo a una pared de pasillo viaja pegado a ella).
    Con s0/s1 (primera y ultima nube que vio cada punto) cuenta aparte las pasadas FUERA de ese intervalo (+-holgura s):
    una persona se fue y despues los rayos pasan; el canto de una puerta deja pasar rayos de costado pero TAMBIEN se lo
    sigue viendo mientras tanto. Devuelve (pasadas, pasadas fuera, paso de nubes: se usa 1 de cada 'paso' para no pasarse
    de 'presupuesto' muestras)."""
    M = len(kf)
    cuenta = np.zeros(M)
    fuera = np.zeros(M)
    tiempos = S["t"]
    idx = np.nonzero(ok)[0]
    if len(idx) == 0 or M == 0:
        return cuenta, fuera, 1
    st = 0.7 * v
    prueba = idx[np.linspace(0, len(idx) - 1, min(30, len(idx))).astype(int)]
    m_por = np.mean([np.linalg.norm(SES.nube(S, s), axis=1).clip(0, 20).sum() / st for s in prueba])
    paso = max(1, int(math.ceil(m_por * len(idx) / presupuesto)))
    sel = idx[::paso]
    Cf = C.astype(np.float32)
    for b in range(0, len(sel), lote):
        Q, U, NS, TS = [], [], [], []
        for s in sel[b:b + lote]:
            q = SES.nube(S, s)
            r = np.linalg.norm(q, axis=1)
            m = (r > 0.5) & (r < 20.0)
            q, r = q[m], r[m]
            u = (q / r[:, None]) @ R[s].T
            fin = q @ R[s].T + P[s]
            j = _buscar_clave(kf, clave(celdas(fin, v)))
            cosi = np.where(j >= 0, np.abs(np.einsum("ij,ij->i", u, n[np.maximum(j, 0)])), 1.0)
            margen = np.maximum(np.maximum(0.12, 0.04 * r), np.minimum(0.10 / np.maximum(cosi, 0.05), 2.0))
            NS.append(np.maximum(0, np.floor((r - margen - 0.35) / st).astype(np.int64)))
            Q.append(np.repeat(P[s][None, :], len(r), 0))
            U.append(u)
            TS.append(np.full(len(r), tiempos[s]))
        O = np.vstack(Q).astype(np.float32)
        Tr = np.concatenate(TS)
        Uu = np.vstack(U).astype(np.float32)
        ns = np.concatenate(NS)
        tot = int(ns.sum())
        if tot == 0:
            continue
        rayo = np.repeat(np.arange(len(ns)), ns)
        t = (0.35 + (np.arange(tot) - np.repeat(np.cumsum(ns) - ns, ns)) * st).astype(np.float32)
        q = O[rayo] + Uu[rayo] * t[:, None]
        j = _buscar_clave(kf, clave(np.floor(q / np.float32(v)).astype(np.int64)))
        h = j >= 0
        if not h.any():
            continue
        jr, rr = j[h], rayo[h]
        # distancia del punto a la recta del rayo (no a la muestra): el rayo paso a menos de tol
        dv = Cf[jr] - O[rr]
        cr = np.cross(dv, Uu[rr])
        cerca = np.einsum("ij,ij->i", cr, cr) < tol * tol
        jr, rr = jr[cerca], rr[cerca]
        if len(jr) == 0:
            continue
        par = np.unique(rr.astype(np.int64) * M + jr)          # cada rayo cuenta una vez por punto
        jp, rp = par % M, par // M
        cuenta += np.bincount(jp, minlength=M)
        if s0 is not None:
            tp = Tr[rp]
            afuera = (tp > tiempos[s1[jp]] + holgura) | (tp < tiempos[s0[jp]] - holgura)
            fuera += np.bincount(jp[afuera], minlength=M)
    return cuenta, fuera, paso


def _buscar_clave(ks, kq):
    if len(ks) == 0:
        return np.full(len(kq), -1)
    pos = np.minimum(np.searchsorted(ks, kq), len(ks) - 1)
    return np.where(ks[pos] == kq, pos, -1)


def _buscar_clave(ks, kq):
    if len(ks) == 0:
        return np.full(len(kq), -1)
    pos = np.minimum(np.searchsorted(ks, kq), len(ks) - 1)
    return np.where(ks[pos] == kq, pos, -1)


def _juntar_cuentas(k0, c0, kk, cc):
    if not kk:
        return k0, c0
    k = np.concatenate([k0] + kk)
    c = np.concatenate([c0] + [x.astype(np.float64) for x in cc])
    uk, inv = np.unique(k, return_inverse=True)
    return uk, np.bincount(inv, c)


# ======================================================================= apoyo (ruido suelto)
def apoyo(C, ns, celda=0.1):
    """Para cada punto: cuantas vistas hay en su cubo de 3x3x3 celdas (ruido suelto: casi nada alrededor)."""
    k = clave(celdas(C, celda))
    uk, inv = np.unique(k, return_inverse=True)
    s = np.bincount(inv, ns.astype(np.float64))
    t = np.zeros(len(uk))
    for d in _D27:
        pos = np.minimum(np.searchsorted(uk, uk + d), len(uk) - 1)
        hay = uk[pos] == uk + d
        t[hay] += s[pos[hay]]
    return t[inv]


# ======================================================================= imagenes (PNG sin librerias)
def escribir_png(ruta, img):
    img = np.ascontiguousarray(np.clip(img, 0, 255).astype(np.uint8))
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    with open(ruta, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
                chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


_FUENTE = {
    "0": "01110100011001110101110011000101110", "1": "00100011000010000100001000010001110",
    "2": "01110100010000100010001000100011111", "3": "11110000010000101110000010000111110",
    "4": "00010001100101010010111110001000010", "5": "11111100001111000001000011000101110",
    "6": "00110010001000011110100011000101110", "7": "11111000010001000100010000100001000",
    "8": "01110100011000101110100011000101110", "9": "01110100011000101111000010001001100",
    "A": "01110100011000111111100011000110001", "B": "11110100011000111110100011000111110",
    "C": "01110100011000010000100001000101110", "D": "11100100101000110001100011001011100",
    "E": "11111100001000011110100001000011111", "F": "11111100001000011110100001000010000",
    "G": "01110100011000010111100011000101111", "H": "10001100011000111111100011000110001",
    "I": "01110001000010000100001000010001110", "J": "00111000100001000010000101001001100",
    "K": "10001100101010011000101001001010001", "L": "10000100001000010000100001000011111",
    "M": "10001110111010110101100011000110001", "N": "10001100011100110101100111000110001",
    "O": "01110100011000110001100011000101110", "P": "11110100011000111110100001000010000",
    "Q": "01110100011000110001101011001001101", "R": "11110100011000111110101001001010001",
    "S": "01111100001000001110000010000111110", "T": "11111001000010000100001000010000100",
    "U": "10001100011000110001100011000101110", "V": "10001100011000110001100010101000100",
    "W": "10001100011000110101101011010101010", "X": "10001100010101000100010101000110001",
    "Y": "10001100010101000100001000010000100", "Z": "11111000010001000100010001000011111",
    "m": "00000000001101010101101011010110101", ".": "00000000000000000000000000110001100",
    ":": "00000011000110000000011000110000000", "-": "00000000000000011111000000000000000",
    "/": "00001000010001000100010001000010000", "%": "11000110010001000100010001001100011",
    " ": "0" * 35, "(": "00010001000100001000010000010000010", ")": "01000001000001000010000100010001000",
    ",": "00000000000000000000001100010001000", "x": "00000000001000101010001000101010001",
}


def texto(img, x, y, s, color=(235, 235, 235), escala=2, sombra=True):
    for ch in s:
        g = _FUENTE.get(ch, _FUENTE.get(ch.upper(), _FUENTE[" "]))
        if ch in ("m", "x"):
            g = _FUENTE[ch]
        b = np.array([int(c) for c in g], bool).reshape(7, 5)
        for (dx, dy, col) in (((1, 1, (0, 0, 0)),) if sombra else ()) + ((0, 0, color),):
            ys, xs = np.nonzero(b)
            for ey in range(escala):
                for ex in range(escala):
                    yy = y + dy + ys * escala + ey
                    xx = x + dx + xs * escala + ex
                    ok = (yy >= 0) & (yy < img.shape[0]) & (xx >= 0) & (xx < img.shape[1])
                    img[yy[ok], xx[ok]] = col
        x += 6 * escala


# rampa de color por altura sobre el piso: piso gris azulado -> verde agua -> celeste -> casi blanco (-> ambar alto)
_RAMPA = np.array([[-0.10, 86, 94, 107], [0.06, 96, 104, 118], [0.12, 38, 140, 132], [0.6, 64, 170, 168],
                   [1.2, 140, 205, 225], [1.9, 236, 244, 246], [3.5, 255, 214, 140], [8.0, 255, 170, 90]])


def colores(h):
    out = np.empty((len(h), 3))
    for c in range(3):
        out[:, c] = np.interp(h, _RAMPA[:, 0], _RAMPA[:, c + 1])
    return out


def edl(prof, fondo, fuerza=1.0, radio=1):
    """Eye-Dome Lighting (como CloudCompare/Potree): oscurece donde el vecino esta mas cerca -> bordes y formas."""
    L = np.where(fondo, np.inf, np.log2(np.maximum(prof, 1e-6)))
    H, W = L.shape
    resp = np.zeros((H, W))
    Lp = np.pad(L, radio, constant_values=np.inf)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)):
        nb = Lp[radio + dy * radio:radio + dy * radio + H, radio + dx * radio:radio + dx * radio + W]
        with np.errstate(invalid="ignore"):
            d = L - nb
        d = np.where(np.isfinite(d), np.maximum(d, 0), 0)
        resp += d
    resp /= 8
    return np.exp(-resp * 300 * fuerza * 0.05)


def render_planta(C, h, n, tray, ruta, titulo, techo=1.9, max_px=2000, fondo=(16, 18, 22), voxel=0.03,
                  color_piso=(66, 72, 82)):
    """Vista desde arriba (planta) sin techo: piso gris liso, muebles y paredes con la rampa de altura, contornos EDL."""
    m = h < techo
    Cm, hm, nm = C[m], h[m], n[m]
    lo = Cm[:, :2].min(0) - 0.5
    hi = Cm[:, :2].max(0) + 0.5
    ext = hi - lo
    px = max(0.008, float(ext.max()) / max_px)
    k = max(1, int(round(voxel / px)))
    while len(Cm) * k * k > 2.5e7 and k > 1:      # mapas grandes: menos resolucion
        px *= 1.25
        k = max(1, int(round(voxel / px)))
    W, H = int(ext[0] / px) + 1, int(ext[1] / px) + 1
    fx = (Cm[:, 0] - lo[0]) / px
    fy = H - 1 - (Cm[:, 1] - lo[1]) / px
    PX, II = [], []
    for dy in range(k):
        for dx in range(k):
            xi = (fx - k / 2.0 + dx + 0.5).astype(np.int64)
            yi = (fy - k / 2.0 + dy + 0.5).astype(np.int64)
            v = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
            PX.append(yi[v] * W + xi[v])
            II.append(np.nonzero(v)[0])
    pix = np.concatenate(PX)
    ii = np.concatenate(II)
    o = np.lexsort((-hm[ii], pix))         # por pixel, el mas alto primero
    pix_o = pix[o]
    prim = np.ones(len(o), bool)
    prim[1:] = pix_o[1:] != pix_o[:-1]
    sel = ii[o[prim]]
    pxs = pix_o[prim]
    img = np.zeros((H * W, 3))
    img[:] = fondo
    alt = np.full(H * W, np.nan)
    alt[pxs] = hm[sel]
    col = colores(hm[sel])
    luz = np.array([-0.4, 0.5, 0.77])
    luz /= np.linalg.norm(luz)
    nn = nm[sel] * np.sign(nm[sel][:, 2:3] + 1e-9)
    lam = 0.8 + 0.2 * np.clip(nn @ luz, 0, 1)
    col = col * lam[:, None]
    col[hm[sel] < 0.06] = color_piso              # el piso liso (sin el ruido de las normales)
    img[pxs] = col
    img = img.reshape(H, W, 3)
    alt = alt.reshape(H, W)
    # huecos chicos en el piso (el lidar no paso justo por ahi): se rellenan solo si casi todo alrededor es piso
    piso = alt < 0.06
    for _ in range(2):
        pp = np.pad(piso, 1)
        vec = sum(pp[1 + a:1 + a + H, 1 + b:1 + b + W].astype(np.int8) for a in (-1, 0, 1) for b in (-1, 0, 1)
                  if a or b)
        hueco = np.isnan(alt) & (vec >= 5)
        alt[hueco] = 0.0
        img[hueco] = color_piso
        piso |= hueco
    # EDL mirando desde arriba (profundidad = techo - altura): contornos nitidos en paredes y muebles
    fondo_m = np.isnan(alt)
    prof = np.where(fondo_m, 1.0, 10.0 - np.nan_to_num(alt))
    sh = edl(prof, fondo_m, fuerza=6.0, radio=max(1, k // 2))
    img = np.where(fondo_m[..., None], img, img * sh[..., None])
    # trayectoria
    if len(tray):
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(tray[:, :2], axis=0), axis=1))]
        tray = tray[np.unique(np.searchsorted(d, np.arange(0, d[-1] + px, 2 * px)).clip(0, len(tray) - 1))]
        tx = ((tray[:, 0] - lo[0]) / px)
        ty = H - 1 - ((tray[:, 1] - lo[1]) / px)
        for a in range(len(tray) - 1):
            L = int(max(abs(tx[a + 1] - tx[a]), abs(ty[a + 1] - ty[a]))) + 1
            xs = np.linspace(tx[a], tx[a + 1], L).astype(int)
            ys = np.linspace(ty[a], ty[a + 1], L).astype(int)
            for e in (0, 1):
                ok = (xs + e < W) & (ys < H) & (xs >= 0) & (ys >= 0)
                img[ys[ok], xs[ok] + e] = (255, 159, 67)
        for (xx, yy, c) in ((tx[0], ty[0], (60, 220, 120)), (tx[-1], ty[-1], (240, 80, 80))):
            yy0, xx0 = int(yy), int(xx)
            img[max(0, yy0 - 4):yy0 + 5, max(0, xx0 - 4):xx0 + 5] = c
    # escala
    esc = 1.0 if ext.max() < 12 else (5.0 if ext.max() < 60 else 10.0)
    L = int(esc / px)
    y0 = H - 40
    img[y0:y0 + 6, 20:20 + L] = (235, 235, 235)
    e = 2 if W < 1400 else 3
    texto(img, 20 + L + 10, y0 - 3 * e, "%g m" % esc, escala=e)
    texto(img, 16, 14, titulo, escala=e)
    escribir_png(ruta, img)
    return W, H, px


def render_3d(C, h, n, ruta, titulo, techo_mask, W=1800, H=1100, az=-135.0, el=50.0, fondo=(16, 18, 22)):
    m = techo_mask
    P = C[m]
    col = colores(h[m])
    nn = n[m]
    cen = (P.min(0) + P.max(0)) / 2
    rad = np.linalg.norm(P.max(0) - P.min(0)) / 2 + 0.5
    a, e = math.radians(az), math.radians(el)
    fwd = -np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    fov = math.radians(32)
    dist = rad / math.sin(fov / 2) * 0.92
    eye = cen - fwd * dist
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    V = P - eye
    z = V @ fwd
    ok = z > 0.1
    f = (H / 2) / math.tan(fov / 2)
    x = (V @ right) / np.maximum(z, 1e-6) * f
    y = -(V @ up) / np.maximum(z, 1e-6) * f
    # encuadre: que el mapa llene ~90 % de la imagen (zoom y centro)
    xs, ys = x[ok], y[ok]
    if len(xs):
        x0_, x1_ = np.percentile(xs, [0.2, 99.8])
        y0_, y1_ = np.percentile(ys, [0.2, 99.8])
        zoom = 0.9 * min(W / max(x1_ - x0_, 1e-6), (H - 60) / max(y1_ - y0_, 1e-6))
        f *= zoom
        x = (x - (x0_ + x1_) / 2) * zoom + W / 2
        y = (y - (y0_ + y1_) / 2) * zoom + H / 2 + 25
    luz = -fwd * 0.4 + np.array([0.3, -0.3, 0.9])
    luz /= np.linalg.norm(luz)
    sgn = np.sign(np.einsum("ij,j->i", nn, -fwd) + 1e-9)
    lam = 0.6 + 0.4 * np.abs(np.clip((nn * sgn[:, None]) @ luz, -1, 1))
    col = col * lam[:, None]
    tam = np.clip(np.ceil(f * 0.035 / np.maximum(z, 1e-6)), 1, 4).astype(int)
    pix_all, z_all, i_all = [], [], []
    base = np.nonzero(ok)[0]
    for r in (1, 2, 3, 4):
        sel = base[tam[base] == r]
        if len(sel) == 0:
            continue
        for dy in range(r):
            for dx in range(r):
                xi = (x[sel] - r / 2 + dx + 0.5).astype(int)
                yi = (y[sel] - r / 2 + dy + 0.5).astype(int)
                v = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
                pix_all.append(yi[v] * W + xi[v])
                z_all.append(z[sel][v])
                i_all.append(sel[v])
    pix = np.concatenate(pix_all)
    zz = np.concatenate(z_all)
    ii = np.concatenate(i_all)
    o = np.lexsort((zz, pix))
    pix, zz, ii = pix[o], zz[o], ii[o]
    prim = np.ones(len(pix), bool)
    prim[1:] = pix[1:] != pix[:-1]
    img = np.zeros((H * W, 3))
    img[:] = fondo
    prof = np.full(H * W, np.inf)
    img[pix[prim]] = col[ii[prim]]
    prof[pix[prim]] = zz[prim]
    img = img.reshape(H, W, 3)
    prof = prof.reshape(H, W)
    fm = ~np.isfinite(prof)
    sh = edl(np.where(fm, 1, prof), fm, fuerza=1.0, radio=1) * edl(np.where(fm, 1, prof), fm, fuerza=0.6, radio=2)
    img = np.where(fm[..., None], img, img * sh[..., None])
    texto(img, 16, 14, titulo, escala=3)
    escribir_png(ruta, img)


# ======================================================================= PCD
def escribir_pcd_xyz(ruta, xyz):
    xyz = np.ascontiguousarray(np.asarray(xyz, np.float32).reshape(-1, 3))
    n = len(xyz)
    cab = ("# .PCD v0.7 - go2v2 mapa HD\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
           "WIDTH %d\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\nDATA binary\n" % (n, n))
    tmp = ruta + ".tmp"
    with open(tmp, "wb") as f:          # entero o nada (go2_mapa lo puede estar mirando)
        f.write(cab.encode("ascii"))
        f.write(xyz.tobytes())
    os.replace(tmp, ruta)


def escribir_pcd_color(ruta, xyz, rgb, inten):
    n = len(xyz)
    rgbu = (rgb[:, 0].astype(np.uint32) << 16) | (rgb[:, 1].astype(np.uint32) << 8) | rgb[:, 2].astype(np.uint32)
    rec = np.zeros(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4"), ("intensity", "<f4")])
    rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    rec["rgb"] = rgbu
    rec["intensity"] = inten
    cab = ("# .PCD v0.7 - go2v2 mapa HD\nVERSION 0.7\nFIELDS x y z rgb intensity\nSIZE 4 4 4 4 4\nTYPE F F F U F\n"
           "COUNT 1 1 1 1 1\nWIDTH %d\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\nDATA binary\n" % (n, n))
    with open(ruta, "wb") as f:
        f.write(cab.encode("ascii"))
        f.write(rec.tobytes())


# ======================================================================= visor 3D (HTML, WebGL2, sin internet)
def escribir_visor(ruta, C, h, inten, tray, titulo, max_pts=1500000):
    if len(C) > max_pts:
        k = np.random.default_rng(0).choice(len(C), max_pts, replace=False)
        k.sort()
        C, h, inten = C[k], h[k], inten[k]
    lo = C.min(0)
    hi = C.max(0)
    paso = np.maximum((hi - lo) / 65535.0, 1e-6)
    q = np.round((C - lo) / paso).astype(np.uint16)
    hq = np.clip(np.round((h + 0.5) / 0.02), 0, 255).astype(np.uint8)
    iq = inten.astype(np.uint8)
    datos = {
        "titulo": titulo, "n": int(len(C)), "lo": lo.tolist(), "paso": paso.tolist(),
        "pos": base64.b64encode(q.tobytes()).decode("ascii"),
        "alt": base64.b64encode(hq.tobytes()).decode("ascii"),
        "int": base64.b64encode(iq.tobytes()).decode("ascii"),
        "tray": np.round(tray[:, :3], 3).tolist() if len(tray) else [],
        "rampa": _RAMPA.tolist(),
    }
    html = _VISOR.replace("__DATOS__", json.dumps(datos, separators=(",", ":")))
    with open(ruta, "w") as f:
        f.write(html)


_VISOR = r"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Mapa HD go2v2</title>
<style>
:root{--fondo:#101216;--panel:rgba(22,25,31,.88);--texto:#e8eaed;--suave:#9aa3ad;--acento:#ff9f43;--borde:#2c313a}
html,body{margin:0;height:100%;background:var(--fondo);color:var(--texto);font:14px/1.35 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;overflow:hidden}
canvas{display:block;width:100vw;height:100vh;touch-action:none}
#panel{position:fixed;left:12px;top:12px;max-width:min(360px,calc(100vw - 24px));background:var(--panel);border:1px solid var(--borde);border-radius:10px;padding:10px 12px;backdrop-filter:blur(6px)}
#panel h1{font-size:15px;margin:0 0 4px;font-weight:600}
#info{color:var(--suave);font-size:12px;margin-bottom:8px}
.fila{display:flex;align-items:center;gap:8px;margin:6px 0;flex-wrap:wrap}
.fila label{min-width:74px;color:var(--suave);font-size:12px}
input[type=range]{flex:1;min-width:120px;accent-color:var(--acento)}
button{background:#232832;color:var(--texto);border:1px solid var(--borde);border-radius:7px;padding:5px 9px;font:inherit;font-size:12px;cursor:pointer}
button.on{border-color:var(--acento);color:var(--acento)}
#ayuda{position:fixed;right:12px;bottom:12px;color:var(--suave);font-size:12px;background:var(--panel);padding:6px 10px;border-radius:8px;border:1px solid var(--borde)}
#ocultar{position:absolute;right:8px;top:8px;padding:2px 7px}
@media (max-width:520px){#ayuda{display:none}}
</style></head><body>
<canvas id="c"></canvas>
<div id="panel"><button id="ocultar" title="ocultar">–</button><h1 id="tit"></h1><div id="info"></div><div id="ctl">
<div class="fila"><button id="v3d" class="on">3D</button><button id="varriba">Desde arriba</button><button id="vcentrar">Centrar</button></div>
<div class="fila"><label>Color</label><button data-c="0" class="cm on">Altura</button><button data-c="1" class="cm">Intensidad</button><button data-c="2" class="cm">Gris</button></div>
<div class="fila"><label>Cortar arriba</label><input id="corte" type="range" min="0.2" max="6" step="0.05" value="2.0"><span id="corteV"></span></div>
<div class="fila"><label>Punto</label><input id="tam" type="range" min="1" max="8" step="0.5" value="3"></div>
<div class="fila"><label>Sombras</label><input id="edl" type="range" min="0" max="3" step="0.1" value="1.2"></div>
<div class="fila"><button id="btray" class="on">Trayectoria</button></div>
</div></div>
<div id="ayuda">arrastrar: girar · derecho / Shift: mover · rueda / pellizco: zoom · doble clic: centrar ahi</div>
<script>
const D=__DATOS__;
function b64(s){const b=atob(s),u=new Uint8Array(b.length);for(let i=0;i<b.length;i++)u[i]=b.charCodeAt(i);return u}
const POS=new Uint16Array(b64(D.pos).buffer),ALT=b64(D.alt),INT=b64(D.int),N=D.n;
document.getElementById('tit').textContent=D.titulo;
const cv=document.getElementById('c'),gl=cv.getContext('webgl2',{antialias:false});
if(!gl){document.getElementById('info').textContent='Este navegador no tiene WebGL2: usa Chrome o Firefox actualizados (o planta.png / vista3d.png).';throw 0}
const lo=D.lo,ps=D.paso,ext=[65535*ps[0],65535*ps[1],65535*ps[2]];
document.getElementById('info').textContent=N.toLocaleString('es')+' puntos · '+ext[0].toFixed(1)+' x '+ext[1].toFixed(1)+' x '+ext[2].toFixed(1)+' m';
function sh(t,s){const o=gl.createShader(t);gl.shaderSource(o,s);gl.compileShader(o);if(!gl.getShaderParameter(o,gl.COMPILE_STATUS))throw gl.getShaderInfoLog(o);return o}
function prog(v,f){const p=gl.createProgram();gl.attachShader(p,sh(gl.VERTEX_SHADER,v));gl.attachShader(p,sh(gl.FRAGMENT_SHADER,f));gl.linkProgram(p);if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw gl.getProgramInfoLog(p);return p}
const R=D.rampa;let rs='';for(let i=0;i<R.length;i++){rs+=`const vec4 R${i}=vec4(${R[i][0].toFixed(3)},${(R[i][1]/255).toFixed(4)},${(R[i][2]/255).toFixed(4)},${(R[i][3]/255).toFixed(4)});`}
let rf='vec3 rampa(float h){';for(let i=0;i<R.length-1;i++){rf+=`if(h<R${i+1}.x)return mix(R${i}.yzw,R${i+1}.yzw,clamp((h-R${i}.x)/(R${i+1}.x-R${i}.x),0.,1.));`}rf+=`return R${R.length-1}.yzw;}`;
const VS=`#version 300 es
precision highp float;layout(location=0)in vec3 q;layout(location=1)in float a;layout(location=2)in float it;
uniform mat4 M;uniform vec3 lo,ps;uniform float tam,corte,escala;uniform int modo;out vec3 col;${rs}${rf}
void main(){vec3 p=lo+q*ps;float h=a*0.02-0.5;if(h>corte){gl_Position=vec4(2.,2.,2.,1.);gl_PointSize=0.;return;}
vec4 c=M*vec4(p,1.);gl_Position=c;gl_PointSize=clamp(tam*escala/max(c.w,0.05),1.,12.);
if(modo==0)col=rampa(h);else if(modo==1){float v=it/255.;v=pow(v,0.6);col=vec3(0.15)+vec3(0.85)*v;}else col=vec3(0.78,0.8,0.82);}`;
const FS=`#version 300 es
precision highp float;in vec3 col;out vec4 o;void main(){vec2 d=gl_PointCoord-0.5;if(dot(d,d)>0.25)discard;o=vec4(col,1.);}`;
const VQ=`#version 300 es
const vec2 v[3]=vec2[3](vec2(-1,-1),vec2(3,-1),vec2(-1,3));out vec2 uv;void main(){uv=v[gl_VertexID]*.5+.5;gl_Position=vec4(v[gl_VertexID],0,1);}`;
const FQ=`#version 300 es
precision highp float;in vec2 uv;uniform sampler2D C,Z;uniform vec2 px;uniform float near,far,fuerza;uniform vec3 fondo;out vec4 o;
float lin(float d){return near*far/(far-d*(far-near));}
void main(){float d=texture(Z,uv).r;if(d>=1.){o=vec4(fondo,1.);return;}float L=log2(lin(d)),r=0.;
vec2 off[8]=vec2[8](vec2(1,0),vec2(-1,0),vec2(0,1),vec2(0,-1),vec2(.7,.7),vec2(-.7,.7),vec2(.7,-.7),vec2(-.7,-.7));
for(int i=0;i<8;i++){float dn=texture(Z,uv+off[i]*px*1.5).r;float Ln=dn>=1.?L:log2(lin(dn));r+=max(0.,L-Ln);}
r/=8.;float s=exp(-r*300.*fuerza*0.06);o=vec4(texture(C,uv).rgb*s,1.);}`;
const P1=prog(VS,FS),P2=prog(VQ,FQ);
const vao=gl.createVertexArray();gl.bindVertexArray(vao);
function buf(arr,loc,n,tipo,norm){const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,arr,gl.STATIC_DRAW);gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,n,tipo,norm,0,0)}
buf(POS,0,3,gl.UNSIGNED_SHORT,false);buf(ALT,1,1,gl.UNSIGNED_BYTE,false);buf(INT,2,1,gl.UNSIGNED_BYTE,false);
const T=D.tray,tv=gl.createVertexArray();gl.bindVertexArray(tv);const tb=new Float32Array(T.length*3);for(let i=0;i<T.length;i++){tb[3*i]=T[i][0];tb[3*i+1]=T[i][1];tb[3*i+2]=T[i][2]}
const PT=prog(`#version 300 es
layout(location=0)in vec3 p;uniform mat4 M;void main(){gl_Position=M*vec4(p,1.);}`,`#version 300 es
precision highp float;out vec4 o;void main(){o=vec4(1.,.62,.26,1.);}`);
{const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,tb,gl.STATIC_DRAW);gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,3,gl.FLOAT,false,0,0)}
let fb,tc,tz,W=0,H=0;
function fbo(){const dpr=Math.min(window.devicePixelRatio||1,2);W=Math.floor(cv.clientWidth*dpr);H=Math.floor(cv.clientHeight*dpr);cv.width=W;cv.height=H;
if(fb){gl.deleteFramebuffer(fb);gl.deleteTexture(tc);gl.deleteTexture(tz)}
tc=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,tc);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,W,H,0,gl.RGBA,gl.UNSIGNED_BYTE,null);
for(const t of[gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,t,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
tz=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,tz);gl.texImage2D(gl.TEXTURE_2D,0,gl.DEPTH_COMPONENT24,W,H,0,gl.DEPTH_COMPONENT,gl.UNSIGNED_INT,null);
for(const t of[gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,t,gl.NEAREST);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
fb=gl.createFramebuffer();gl.bindFramebuffer(gl.FRAMEBUFFER,fb);gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,tc,0);gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,gl.TEXTURE_2D,tz,0);pedir()}
const cen0=[lo[0]+ext[0]/2,lo[1]+ext[1]/2,lo[2]+Math.min(ext[2]/2,1.0)];
function dist0(){const a=cv.clientWidth/Math.max(cv.clientHeight,1);return (Math.max(ext[0],ext[1])*1.1+2)*Math.max(1,0.9/a)}
const cam={t:cen0.slice(),az:-2.3,el:0.75,d:dist0()};
let modo=0,tam=3,corte=2.0,fuerza=1.2,verTray=true;
function mul(a,b){const o=new Float32Array(16);for(let i=0;i<4;i++)for(let j=0;j<4;j++){let s=0;for(let k=0;k<4;k++)s+=a[k*4+j]*b[i*4+k];o[i*4+j]=s}return o}
let near=0.05,far=1000;
function matriz(){const ce=Math.cos(cam.el),e=[cam.t[0]+cam.d*ce*Math.cos(cam.az),cam.t[1]+cam.d*ce*Math.sin(cam.az),cam.t[2]+cam.d*Math.sin(cam.el)];
let f=[cam.t[0]-e[0],cam.t[1]-e[1],cam.t[2]-e[2]];let l=Math.hypot(...f);f=f.map(x=>x/l);let up=[0,0,1];if(Math.abs(f[2])>0.999)up=[Math.cos(cam.az+Math.PI),Math.sin(cam.az+Math.PI),0];
let s=[f[1]*up[2]-f[2]*up[1],f[2]*up[0]-f[0]*up[2],f[0]*up[1]-f[1]*up[0]];l=Math.hypot(...s);s=s.map(x=>x/l);const u=[s[1]*f[2]-s[2]*f[1],s[2]*f[0]-s[0]*f[2],s[0]*f[1]-s[1]*f[0]];
const V=new Float32Array([s[0],u[0],-f[0],0,s[1],u[1],-f[1],0,s[2],u[2],-f[2],0,-(s[0]*e[0]+s[1]*e[1]+s[2]*e[2]),-(u[0]*e[0]+u[1]*e[1]+u[2]*e[2]),(f[0]*e[0]+f[1]*e[1]+f[2]*e[2]),1]);
near=Math.max(0.02,cam.d/500);far=cam.d*4+Math.hypot(...ext);const fy=1/Math.tan(0.5*0.9),a=W/H;
const Pm=new Float32Array([fy/a,0,0,0,0,fy,0,0,0,0,(far+near)/(near-far),-1,0,0,2*far*near/(near-far),0]);return{M:mul(Pm,V),fy}}
let pend=false;function pedir(){if(!pend){pend=true;requestAnimationFrame(dibujar)}}
function dibujar(){pend=false;const {M,fy}=matriz();gl.bindFramebuffer(gl.FRAMEBUFFER,fb);gl.viewport(0,0,W,H);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);
gl.useProgram(P1);gl.bindVertexArray(vao);const U=n=>gl.getUniformLocation(P1,n);gl.uniformMatrix4fv(U('M'),false,M);gl.uniform3fv(U('lo'),lo);gl.uniform3fv(U('ps'),ps);gl.uniform1f(U('tam'),tam*0.012);gl.uniform1f(U('escala'),fy*H/2);gl.uniform1f(U('corte'),corte);gl.uniform1i(U('modo'),modo);gl.drawArrays(gl.POINTS,0,N);
if(verTray&&T.length>1){gl.useProgram(PT);gl.bindVertexArray(tv);gl.uniformMatrix4fv(gl.getUniformLocation(PT,'M'),false,M);gl.drawArrays(gl.LINE_STRIP,0,T.length)}
gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.viewport(0,0,W,H);gl.disable(gl.DEPTH_TEST);gl.useProgram(P2);gl.bindVertexArray(null);
gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,tc);gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,tz);const Q=n=>gl.getUniformLocation(P2,n);
gl.uniform1i(Q('C'),0);gl.uniform1i(Q('Z'),1);gl.uniform2f(Q('px'),1/W,1/H);gl.uniform1f(Q('near'),near);gl.uniform1f(Q('far'),far);gl.uniform1f(Q('fuerza'),fuerza);gl.uniform3f(Q('fondo'),0.063,0.071,0.086);gl.drawArrays(gl.TRIANGLES,0,3)}
window.addEventListener('resize',fbo);
let ptrs=new Map(),last=null,pinch=null;
cv.addEventListener('contextmenu',e=>e.preventDefault());
cv.addEventListener('pointerdown',e=>{cv.setPointerCapture(e.pointerId);ptrs.set(e.pointerId,{x:e.clientX,y:e.clientY,b:e.button,s:e.shiftKey})});
cv.addEventListener('pointerup',e=>{ptrs.delete(e.pointerId);pinch=null});cv.addEventListener('pointercancel',e=>{ptrs.delete(e.pointerId);pinch=null});
function mover(dx,dy){const k=cam.d*0.0016;const s=[-Math.sin(cam.az),Math.cos(cam.az)],f=[-Math.cos(cam.az),-Math.sin(cam.az)];cam.t[0]+=(-dx*s[0]+dy*f[0]*Math.max(Math.sin(cam.el),.3))*k;cam.t[1]+=(-dx*s[1]+dy*f[1]*Math.max(Math.sin(cam.el),.3))*k}
cv.addEventListener('pointermove',e=>{const p=ptrs.get(e.pointerId);if(!p)return;const dx=e.clientX-p.x,dy=e.clientY-p.y;
if(ptrs.size===2){const v=[...ptrs.values()];const o=v.find(q=>q!==p);const d0=Math.hypot(p.x-o.x,p.y-o.y);const d1=Math.hypot(e.clientX-o.x,e.clientY-o.y);cam.d*=d0/Math.max(d1,1);mover(dx/2,dy/2)}
else if(p.b===2||p.s||e.shiftKey)mover(dx,dy);else{cam.az-=dx*0.006;cam.el=Math.min(1.565,Math.max(-0.2,cam.el+dy*0.005))}
p.x=e.clientX;p.y=e.clientY;pedir()});
cv.addEventListener('wheel',e=>{e.preventDefault();cam.d*=Math.exp(e.deltaY*0.0012);cam.d=Math.min(Math.max(cam.d,0.3),5000);pedir()},{passive:false});
cv.addEventListener('dblclick',e=>{const r=cv.getBoundingClientRect();const x=(e.clientX-r.left)/r.width*2-1,y=1-(e.clientY-r.top)/r.height*2;const {M}=matriz();
let best=1e9,bi=-1;const st=Math.max(1,Math.floor(N/400000));for(let i=0;i<N;i+=st){if(ALT[i]*0.02-0.5>corte)continue;const px=lo[0]+POS[3*i]*ps[0],py=lo[1]+POS[3*i+1]*ps[1],pz=lo[2]+POS[3*i+2]*ps[2];
const w=M[3]*px+M[7]*py+M[11]*pz+M[15];if(w<=0)continue;const sx=(M[0]*px+M[4]*py+M[8]*pz+M[12])/w,sy=(M[1]*px+M[5]*py+M[9]*pz+M[13])/w;const d=(sx-x)*(sx-x)+(sy-y)*(sy-y)+w*1e-7;if(d<best){best=d;bi=i}}
if(bi>=0&&best<0.002){cam.t=[lo[0]+POS[3*bi]*ps[0],lo[1]+POS[3*bi+1]*ps[1],lo[2]+POS[3*bi+2]*ps[2]];cam.d*=0.6;pedir()}});
const $=id=>document.getElementById(id);
function vista(arriba){if(arriba){cam.el=1.5699;cam.az=-Math.PI/2}else{cam.el=0.75;cam.az=-2.3}$('v3d').classList.toggle('on',!arriba);$('varriba').classList.toggle('on',arriba);pedir()}
$('v3d').onclick=()=>vista(false);$('varriba').onclick=()=>vista(true);$('vcentrar').onclick=()=>{cam.t=cen0.slice();cam.d=dist0();pedir()};
document.querySelectorAll('.cm').forEach(b=>b.onclick=()=>{modo=+b.dataset.c;document.querySelectorAll('.cm').forEach(x=>x.classList.toggle('on',x===b));pedir()});
const ct=$('corte');function setCorte(){corte=+ct.value;$('corteV').textContent=corte.toFixed(2)+' m';pedir()}ct.oninput=setCorte;setCorte();
$('tam').oninput=e=>{tam=+e.target.value;pedir()};$('edl').oninput=e=>{fuerza=+e.target.value;pedir()};
$('btray').onclick=e=>{verTray=!verTray;e.target.classList.toggle('on',verTray);pedir()};
$('ocultar').onclick=()=>{const c=$('ctl');const v=c.style.display==='none';c.style.display=v?'':'none';$('info').style.display=v?'':'none';$('ocultar').textContent=v?'–':'+'};
if(window.innerWidth<520)$('ocultar').onclick();
fbo();
</script></body></html>
"""


# ======================================================================= todo junto
def poses_hd(S, res, lazos=True, max_nodos=900):
    """Pasos 1-4: tramos, nodos, lazos y grafo -> la pose corregida de cada nube (R, P) y cuales usar (ok)."""
    Sn = len(S["t"])
    res["nubes"] = Sn
    res["duracion_s"] = float(S["t"][-1] - S["t"][0]) if Sn > 1 else 0.0
    if Sn < 30:
        raise ValueError("la sesion tiene %d nubes: muy poco para un mapa" % Sn)
    yaw = yaw_de(S["R"])
    seg, nsaltos = tramos(S["t"], S["pos"], yaw)
    usar = S["sano"].copy()
    res["tramos"] = int(seg.max() + 1)
    res["saltos_slam"] = nsaltos
    res["nubes_dudosas"] = int((~usar).sum())
    cam_tot = float(np.sum(np.linalg.norm(np.diff(S["pos"], axis=0), axis=1) * (seg[1:] == seg[:-1])))
    res["camino_m"] = cam_tot
    paso_d = max(1.0, cam_tot / max_nodos)
    anc, camino = armar_nodos(S["pos"], yaw, seg, usar, paso_d, math.radians(35))
    N = len(anc)
    res["nodos"] = N
    etapa(5, "%d nubes, %.0f s, %.0f m caminados, %d tramo(s) (%d salto(s) del SLAM), %d nodos" %
          (Sn, res["duracion_s"], cam_tot, res["tramos"], nsaltos, N))
    X0 = np.c_[S["pos"][anc], yaw[anc]]
    # aristas del SLAM entre nodos seguidos del mismo tramo
    I, J, Z, OM = [], [], [], []
    for k in range(N - 1):
        if seg[anc[k]] != seg[anc[k + 1]]:
            continue
        z = Lazos(None, None).relativa(X0, k, k + 1)
        I.append(k)
        J.append(k + 1)
        Z.append(z)
        OM.append(info_odom(np.hypot(z[0], z[1]), abs(z[2]), z[3]))
    n_odo = len(I)
    previas = [(0, 1e8)] + [(k, 1e-2) for k in range(1, N) if seg[anc[k]] != seg[anc[k - 1]]]
    X = X0.copy()
    Xref = X0.copy()          # hacia donde tiran las previas (un tramo unido a otro: su pose en el marco comun)
    vivo = np.ones(N, bool)
    res["lazos"] = 0
    res["tramos_unidos"] = 0
    if lazos and N > 3:
        etapa(8, "submapas de cada nodo")
        nodos = submapas(S, anc, camino, seg, usar)
        L = Lazos(nodos, X0)
        grupo = seg[anc].copy()

        def resolver(Xini):
            Ia = np.array(I + [a[0] for a in L.aceptados], np.int64)
            Ja = np.array(J + [a[1] for a in L.aceptados], np.int64)
            Za = np.array(Z + [a[2] for a in L.aceptados]).reshape(-1, 4)
            Oa = np.array(OM + [a[3] for a in L.aceptados]).reshape(-1, 4, 4)
            lz = np.arange(len(Ia)) >= n_odo
            # primero de cero (minimos cuadrados -> DCS); si ya habia solucion, tambien desde ahi: la de menor costo
            mejor = None
            for xi in ([None] if Xini is None else [None, Xini]):
                Xs, ws, c2 = optimizar(Xref, Ia, Ja, Za, Oa, lz, previas, Xini=xi)
                costo = float(np.sum(c2 * ws))
                if mejor is None or costo < mejor[0]:
                    mejor = (costo, Xs, ws, c2)
            return mejor[1:]
        w_l = np.zeros(0)

        def rondas(desde, n):
            nonlocal X, w_l
            for ronda in range(n):
                etapa(desde + 10 * ronda, "buscando lazos (vuelta %d): %d ICP hasta ahora, %d lazos" %
                      (ronda + 1, L.n_icp, len(L.aceptados)))
                nuevos = L.ronda_cercanos(X, grupo)
                if L.aceptados:
                    X, w, _ = resolver(X if (ronda or desde > 15) else None)
                    w_l = w[n_odo:]
                if nuevos == 0:
                    break
        rondas(15, 3)
        # tramos en marcos distintos (el SLAM salto / se reinicio): unirlos solo por consenso de varios lazos
        if len(set(grupo.tolist())) > 1:
            etapa(45, "uniendo %d tramos (el SLAM salto): huellas de lugares" % len(set(grupo.tolist())))
            for _ in range(3):
                cands = L.huellas_entre_grupos(grupo)
                Xu, g2, acept, uniones = unir_tramos(cands, X, grupo)
                if not uniones:
                    break
                movidos = g2 != grupo
                Xref[movidos] = Xu[movidos]
                X, grupo = Xu, g2
                L.aceptados += acept
                res["tramos_unidos"] += uniones
                X, w, _ = resolver(X)
                w_l = w[n_odo:]
                if len(set(grupo.tolist())) == 1:
                    break
            if res["tramos_unidos"]:
                rondas(50, 2)
        buenos = [(a[0], a[1]) for a, ww in zip(L.aceptados, w_l) if ww > 0.25]
        comp = componentes(N, [(I[e], J[e]) for e in range(n_odo)] + buenos)
        res["lazos"] = len(buenos)
        res["lazos_probados"] = L.n_icp
        res["lazos_descartados_grafo"] = int(len(L.aceptados) - len(buenos))
        res["rechazos"] = L.rechazos
        # quedarse con la parte mas grande (por nubes) si hay tramos que no se pudieron unir
        nubes_por_nodo = np.diff(np.r_[anc, Sn])
        tam = {}
        for k in range(N):
            tam[comp[k]] = tam.get(comp[k], 0) + nubes_por_nodo[k]
        mayor = max(tam, key=tam.get)
        vivo = comp == mayor
        res["tramos_sin_unir"] = int(len(tam) - 1)
        res["nubes_sin_unir"] = int(sum(v for c, v in tam.items() if c != mayor))
        d = X - X0
        res["correccion_max_m"] = float(np.linalg.norm(d[vivo, :3], axis=1).max()) if vivo.any() else 0.0
        res["correccion_max_grados"] = float(np.degrees(np.abs(envolver(d[vivo, 3]))).max()) if vivo.any() else 0.0
        etapa(58, "%d lazos (de %d probados): correccion maxima %.2f m / %.1f grados%s" %
              (res["lazos"], L.n_icp, res["correccion_max_m"], res["correccion_max_grados"],
               (" | %d tramo(s) sin unir (%d nubes) quedan afuera" % (res["tramos_sin_unir"], res["nubes_sin_unir"])
                if res["tramos_sin_unir"] else "")))
        if os.environ.get("GO2HD_DEBUG"):
            res["_debug"] = dict(anc=anc, aceptados=[(a[0], a[1], a[2]) for a in L.aceptados], w=w_l, X=X, X0=X0,
                                 grupo=grupo)
        del nodos, L
    else:
        segs = np.array([seg[a] for a in anc])
        if N:
            principal = np.bincount(segs, np.diff(np.r_[anc, Sn])).argmax()
            vivo = segs == principal
    R, P, ok = corregir_nubes(S, anc, seg, X0, X, camino, vivo)
    ok &= usar
    res["nubes_usadas"] = int(ok.sum())
    return R, P, ok


def limpiar(S, R, P, ok, res, voxel=0.03, nivelar=True, celda_plano=0.08, dinam_k=5.0):
    """Pasos 5-7: rearmar con las poses corregidas, limpiar y afinar. -> dict C, h (altura sobre el piso), n, inten,
    tray, piso."""
    tray = P[ok]
    res["voxel"] = voxel
    etapa(58, "rearmando el mapa con %d nubes (voxel %.0f mm)" % (ok.sum(), voxel * 1000))
    fino = fusionar(S, R, P, ok, voxel)
    C = fino.centros()
    ns = fino.ns
    kf = fino.k
    s0, s1 = fino.s0, fino.s1
    inten = fino.si / np.maximum(fino.sw, 1e-12)
    cl = clase_vista(fino.sv)
    vis = fino.sv / np.maximum(np.linalg.norm(fino.sv, axis=1), 1e-9)[:, None]
    res["voxeles_crudos"] = int(len(C))
    del fino
    # ---------- limpieza
    etapa(66, "limpieza: ruido suelto")
    ap = apoyo(C, ns)
    keep = ap >= 8
    res["quitados_ruido"] = int((~keep).sum())
    C, ns, inten, kf, cl, s0, s1, vis = (C[keep], ns[keep], inten[keep], kf[keep], cl[keep], s0[keep], s1[keep],
                                         vis[keep])
    etapa(70, "limpieza: piso y reflejos")
    n, mu, curv, _ = momentos_normales(C, 0.08, cl)
    esp, _ = momentos_normales.extra
    piso = Piso(C, n, esp, tray, celda=max(0.1, float(np.ptp(C[:, :2], axis=0).max()) / 2500))
    refl = piso.reflejos(C, vis)
    res["quitados_reflejos"] = int(refl.sum())
    res["alto_slam_sobre_piso"] = piso.alto
    keep = ~refl
    C, ns, inten, n, kf, cl = C[keep], ns[keep], inten[keep], n[keep], kf[keep], cl[keep]
    s0, s1 = s0[keep], s1[keep]
    etapa(74, "limpieza: gente y cosas que se movieron (rayos)")
    pasadas, fuera, paso = atravesados(S, R, P, ok, kf, C, n, voxel, s0, s1)
    pas, fue = pasadas * paso, fuera * paso
    h = C[:, 2] - piso.altura(C[:, :2])
    en_piso = np.abs(h) < 0.08
    # por celdas de 9 cm (mas rayos por celda que por punto): se fue (los rayos pasan despues de la ultima vez que se lo
    # vio, o antes de la primera, el doble de veces que se lo vio) o casi siempre se ve a traves. Medido en la casa
    # simulada: 98 % de la persona afuera, 0.7 % de la superficie real perdida, las patas de la mesa quedan.
    _, inv = np.unique(clave(celdas(C, 0.09)), return_inverse=True)
    Fc, Pc, Nc = (np.bincount(inv, x)[inv] for x in (fue, pas, ns.astype(np.float64)))
    dinam = (((Fc >= 4) & (Fc >= 2.0 * Nc)) | ((Pc >= 8) & (Pc > dinam_k * Nc))) & ~en_piso
    res["quitados_dinamicos"] = int(dinam.sum())
    res["rayos_cada"] = int(paso)
    keep = ~dinam
    C, ns, inten, h, cl = C[keep], ns[keep], inten[keep], h[keep], cl[keep]
    ap = apoyo(C, ns)
    keep = ap >= 8
    res["quitados_ruido"] += int((~keep).sum())
    C, ns, inten, h, cl = C[keep], ns[keep], inten[keep], h[keep], cl[keep]
    # ---------- nitido: cada punto sobre el plano de su cara (vista del mismo lado), si la superficie es plana
    etapa(82, "nitido: paredes y pisos a 1 punto de espesor")
    n, mu, curv, cnt = momentos_normales(C, celda_plano, cl)
    esp, l1 = momentos_normales.extra
    dist = np.einsum("ij,ij->i", n, C - mu)
    plano = (esp < 0.025) & (l1 > 3 * esp) & (l1 > 0.025) & (cnt >= 10) & (np.abs(dist) < 2.5 * esp + 0.01)
    res["espesor_antes_mm"] = float(np.median(np.abs(dist[plano])) * 1000) if plano.any() else 0.0
    C = np.where(plano[:, None], C - dist[:, None] * n, C)
    res["puntos_planos_pct"] = float(100 * plano.mean()) if len(plano) else 0.0
    # nivelar con el piso de donde arranco
    res["nivelado_grados"] = 0.0
    if nivelar and len(tray):
        cerca = np.linalg.norm(C[:, :2] - tray[0, :2], axis=1) < 6.0
        fl = cerca & (np.abs(h) < 0.04) & (np.abs(n[:, 2]) > 0.95)
        if fl.sum() > 200:
            A = np.c_[C[fl, 0], C[fl, 1], np.ones(fl.sum())]
            zf = C[fl, 2]
            sol = np.linalg.lstsq(A, zf, rcond=None)[0]
            for _ in range(2):
                r = zf - A @ sol
                m = np.abs(r) < 0.03
                sol = np.linalg.lstsq(A[m], zf[m], rcond=None)[0]
            inc = math.degrees(math.atan(math.hypot(sol[0], sol[1])))
            if 0.15 < inc < 5.0:
                nrm = np.array([-sol[0], -sol[1], 1.0])
                nrm /= np.linalg.norm(nrm)
                eje = np.cross(nrm, [0, 0, 1.0])
                s_, c_ = np.linalg.norm(eje), nrm[2]
                eje /= s_
                K = np.array([[0, -eje[2], eje[1]], [eje[2], 0, -eje[0]], [-eje[1], eje[0], 0]])
                Rl = np.eye(3) + s_ * K + (1 - c_) * K @ K
                o = np.array([tray[0, 0], tray[0, 1], sol[0] * tray[0, 0] + sol[1] * tray[0, 1] + sol[2]])
                C = (C - o) @ Rl.T + o
                tray = (tray - o) @ Rl.T + o
                n = n @ Rl.T
                res["nivelado_grados"] = inc
    if not res["nivelado_grados"]:
        h = C[:, 2] - piso.altura(C[:, :2])      # (nivelado: queda la de antes; el piso es el que se nivelo)
    return dict(C=C, h=h, n=n, inten=inten, tray=tray, piso=piso)


def tapar_huecos(M, res, hueco=0.40, celda=0.05, alto_min=0.15, alto_max=1.6, lejos_tray=0.25):
    """10/11: HUECOS EN LAS PAREDES de hasta `hueco` m (el L1 deja huecos donde vio poco) se tapan como pared.
    En planta (celdas de 5 cm) se buscan, en 12 direcciones, celdas vacias con pared a los DOS lados a lo largo de esa
    direccion (a + b <= hueco) y que esas paredes vayan EN esa direccion (normal casi perpendicular): asi se cierra el
    hueco de una pared, pero NO se une un pasillo (dos paredes paralelas enfrentadas) ni una puerta (60+ cm). Tampoco se
    tapa a menos de `lejos_tray` m de donde camino el perro. Se agrega una columna de puntos del piso a la altura de la
    pared de al lado. hueco <= 0 lo apaga."""
    res["tapados_celdas"] = 0
    if hueco <= 0:
        return M
    C, h, n, inten, tray, piso = M["C"], M["h"], M["n"], M["inten"], M["tray"], M["piso"]
    pared = (h > alto_min) & (h < alto_max) & (np.abs(n[:, 2]) < 0.5)
    if pared.sum() < 50:
        return M
    Pp, Np, Hp = C[pared], n[pared], h[pared]
    lo = Pp[:, :2].min(0) - hueco
    g = np.floor((Pp[:, :2] - lo) / celda).astype(np.int64)
    W, H = g.max(0) + int(math.ceil(hueco / celda)) + 2
    occ = np.zeros((W, H), bool)
    occ[g[:, 0], g[:, 1]] = True
    nx = np.zeros((W, H)); ny = np.zeros((W, H)); cnt = np.zeros((W, H)); top = np.zeros((W, H))
    np.add.at(nx, (g[:, 0], g[:, 1]), Np[:, 0])
    np.add.at(ny, (g[:, 0], g[:, 1]), Np[:, 1])
    np.add.at(cnt, (g[:, 0], g[:, 1]), 1)
    np.maximum.at(top, (g[:, 0], g[:, 1]), Hp)
    # el signo de la normal depende del lado que se vio: se usa la direccion doble (angulo * 2)
    ang = np.arctan2(ny, nx)
    c2, s2 = np.cos(2 * ang), np.sin(2 * ang)
    nmax = int(round(hueco / celda))
    tapar = np.zeros((W, H), bool)
    alto = np.zeros((W, H))
    I, J = np.nonzero(~occ)
    if len(I) == 0:
        return M
    for k in range(12):
        a = math.pi * k / 12
        dx, dy = math.cos(a), math.sin(a)
        # pared que va EN la direccion a: su normal forma > 60 grados con a -> cos(2(ang - a)) < -0.5
        alin = occ & ((c2 * math.cos(2 * a) + s2 * math.sin(2 * a)) < -0.5)
        f = np.full(len(I), 10 ** 6)
        b = np.full(len(I), 10 ** 6)
        tf = np.zeros(len(I)); tb = np.zeros(len(I))
        for st in range(nmax, 0, -1):
            for sg, dist, tt in ((1, f, tf), (-1, b, tb)):
                ii = I + int(round(sg * st * dx)); jj = J + int(round(sg * st * dy))
                okk = (ii >= 0) & (jj >= 0) & (ii < W) & (jj < H)
                hit = np.zeros(len(I), bool)
                hit[okk] = alin[ii[okk], jj[okk]]
                dist[hit] = st
                tt[hit] = top[ii[hit], jj[hit]]
        m = (f + b) <= nmax + 1
        # que el hueco este EN la linea de la pared, no al lado: sin pared alineada a 1-2 celdas hacia los costados
        # (si no, una pared en diagonal se engorda: la linea paralela de al lado la toca escalonada)
        if m.any():
            for st in (1, 2):
                for sg in (1, -1):
                    ii = I + int(round(-sg * st * dy)); jj = J + int(round(sg * st * dx))
                    okk = (ii >= 0) & (jj >= 0) & (ii < W) & (jj < H)
                    lado = np.zeros(len(I), bool)
                    lado[okk] = alin[ii[okk], jj[okk]]
                    m &= ~lado
        tapar[I[m], J[m]] = True
        alto[I[m], J[m]] = np.maximum(alto[I[m], J[m]], np.minimum(tf[m], tb[m]))
    ti, tj = np.nonzero(tapar)
    if len(ti) == 0:
        return M
    xy = lo + (np.c_[ti, tj] + 0.5) * celda
    if len(tray):
        tr = tray[:, :2]
        lejos = np.ones(len(xy), bool)
        for i0 in range(0, len(xy), 4096):
            d = np.linalg.norm(xy[i0:i0 + 4096, None, :] - tr[None, ::3, :], axis=2).min(1)
            lejos[i0:i0 + 4096] = d > lejos_tray
        xy, ti, tj = xy[lejos], ti[lejos], tj[lejos]
    if len(xy) == 0:
        return M
    hs = np.minimum(alto[ti, tj], alto_max)
    paso = 0.03
    filas = []
    z0 = piso.altura(xy)
    for i in range(len(xy)):
        for hh in np.arange(0.05, max(hs[i], 0.3) + 1e-6, paso):
            filas.append((xy[i, 0], xy[i, 1], z0[i] + hh, hh))
    F = np.array(filas)
    nn = np.zeros((len(F), 3))
    res["tapados_celdas"] = int(len(xy))
    res["tapados_puntos"] = int(len(F))
    M = dict(M)
    M["C"] = np.r_[C, F[:, :3]]
    M["h"] = np.r_[h, F[:, 3]]
    M["n"] = np.r_[n, nn]
    M["inten"] = np.r_[inten, np.zeros(len(F))]
    return M


def mapa_hd(carpeta, voxel=0.03, lazos=True, nivelar=True, max_nodos=900, salida=None, tapar=0.40):
    res = {"version": VERSION, "sesion": os.path.basename(os.path.normpath(carpeta))}
    salida = salida or os.path.join(carpeta, "hd")
    os.makedirs(salida, exist_ok=True)
    etapa(0, "leyendo la sesion %s" % carpeta)
    S = SES.leer_sesion(carpeta, log=log)
    R, P, ok = poses_hd(S, res, lazos=lazos, max_nodos=max_nodos)
    np.savez_compressed(os.path.join(salida, "poses_hd.npz"), t=S["t"], R=R, P=P, ok=ok)
    M = limpiar(S, R, P, ok, res, voxel=voxel, nivelar=nivelar)
    etapa(86, "tapando huecos de pared de hasta %.0f cm" % (tapar * 100))
    M = tapar_huecos(M, res, hueco=tapar)
    salidas(S, ok, M, res, salida)
    return res, M["C"]


def salidas(S, ok, M, res, salida):
    C, h, n, inten, tray = M["C"], M["h"], M["n"], M["inten"], M["tray"]
    res["puntos"] = int(len(C))
    lo, hi = C.min(0), C.max(0)
    res["tamano_m"] = [float(v) for v in (hi - lo)]
    etapa(88, "guardando %d puntos" % len(C))
    escribir_pcd_xyz(os.path.join(salida, "mapa_hd.pcd"), C)
    rgb = np.clip(colores(h), 0, 255).astype(np.uint8)
    escribir_pcd_color(os.path.join(salida, "mapa_hd_color.pcd"), C, rgb, inten.astype(np.float32))
    np.savetxt(os.path.join(salida, "trayectoria.csv"), np.c_[S["t"][ok], tray], delimiter=",",
               header="t,x,y,z", comments="", fmt="%.4f")
    # techo: celdas de 0.5 m con algo horizontal arriba de 1.9 m
    techo = np.zeros(len(C), bool)
    alto = (h > 1.9) & (np.abs(n[:, 2]) > 0.9)
    if alto.sum() > 100:
        g = np.floor(C[:, :2] / 0.5).astype(np.int64)
        kg = (g[:, 0] << 32) + g[:, 1]
        ka, ha = kg[alto], h[alto]
        o = np.lexsort((ha, ka))
        prim = np.ones(len(o), bool)
        prim[1:] = ka[o][1:] != ka[o][:-1]
        uk, hm = ka[o][prim], ha[o][prim]          # el techo mas bajo de cada celda
        j = _buscar_clave(uk, kg)
        hmin = np.where(j >= 0, hm[np.maximum(j, 0)], 1e9)
        techo = h > hmin - 0.25
    res["techo_pct"] = float(100 * techo.mean())
    # para RViz (/go2/mapa_hd, lo publica go2_mapa si es la sesion actual): sin techo (desde arriba tapa todo)
    escribir_pcd_xyz(os.path.join(salida, "mapa_hd_rviz.pcd"), C[~techo])
    titulo = "MAPA HD  %s  %s PUNTOS  %d LAZOS" % (res["sesion"], format(len(C), ",").replace(",", "."), res["lazos"])
    etapa(91, "imagenes (planta y 3D)")
    render_planta(C, h, n, tray, os.path.join(salida, "planta.png"), titulo, voxel=res.get("voxel", 0.03))
    render_3d(C, h, n, os.path.join(salida, "vista3d.png"), titulo, ~techo)
    etapa(96, "visor 3D (visor.html)")
    hv = np.where(techo, 9.9, h)
    escribir_visor(os.path.join(salida, "visor.html"), C, hv, np.clip(inten, 0, 255), tray[::5],
                   "Mapa HD · %s · %d lazos" % (res["sesion"], res.get("lazos", 0)))
    res["segundos"] = time.time() - T0
    with open(os.path.join(salida, "informe.json"), "w") as f:
        json.dump({k: v for k, v in res.items() if not k.startswith("_")}, f, indent=1)
    with open(os.path.join(salida, "informe.txt"), "w") as f:
        f.write(informe(res))
    etapa(100, "listo: %s" % salida)
    return res, C


def informe(r):
    g = r.get
    L = ["MAPA HD - %s" % g("sesion", "?"), ""]
    L.append("sesion: %d nubes, %.0f s, %.0f m caminados" % (g("nubes", 0), g("duracion_s", 0), g("camino_m", 0)))
    L.append("SLAM: %d tramo(s), %d salto(s), %d nubes dudosas (golpes)" % (g("tramos", 1), g("saltos_slam", 0),
                                                                          g("nubes_dudosas", 0)))
    if g("tramos_unidos"):
        L.append("  %d salto(s) del SLAM corregido(s): los tramos se unieron por consenso de lazos" % g("tramos_unidos"))
    L.append("lazos: %d aceptados de %d probados; correccion maxima %.2f m / %.1f grados" % (
        g("lazos", 0), g("lazos_probados", 0), g("correccion_max_m", 0), g("correccion_max_grados", 0)))
    if g("tramos_sin_unir"):
        L.append("  OJO: %d tramo(s) que no se pudieron unir (%d nubes) quedaron afuera" % (g("tramos_sin_unir"),
                                                                                         g("nubes_sin_unir", 0)))
    L.append("limpieza: %d voxeles de ruido, %d de reflejos (debajo del piso), %d de cosas que se movieron" % (
        g("quitados_ruido", 0), g("quitados_reflejos", 0), g("quitados_dinamicos", 0)))
    L.append("nitido: %.0f %% de los puntos en superficies planas; espesor antes de afinar %.1f mm (mediana)" % (
        g("puntos_planos_pct", 0), g("espesor_antes_mm", 0)))
    if g("nivelado_grados"):
        L.append("nivelado: el piso estaba inclinado %.2f grados" % g("nivelado_grados"))
    if g("tapados_celdas"):
        L.append("huecos tapados: %d celdas de 5 cm de pared agregadas (%d puntos)" % (g("tapados_celdas"),
                                                                                    g("tapados_puntos", 0)))
    L.append("resultado: %d puntos, %.1f x %.1f x %.1f m" % ((g("puntos", 0),) + tuple(g("tamano_m", [0, 0, 0]))))
    L.append("tiempo: %.0f s" % g("segundos", 0))
    return "\n".join(L) + "\n"


def usar_como_ultimo(salida, mapas):
    os.makedirs(mapas, exist_ok=True)
    dst = os.path.join(mapas, "mapa_ultimo.pcd")
    if os.path.exists(dst):
        shutil.copy(dst, os.path.join(mapas, "mapa_ultimo_antes_hd.pcd"))
    shutil.copy(os.path.join(salida, "mapa_hd.pcd"), dst)
    return dst


def main(argv=None):
    ap = argparse.ArgumentParser(description="mapa HD desde una sesion cruda de go2_mapa")
    ap.add_argument("sesion", help="carpeta de la sesion (~/.go2_v2/sesiones/FECHA)")
    ap.add_argument("--voxel", type=float, default=0.03)
    ap.add_argument("--sin-lazos", action="store_true")
    ap.add_argument("--sin-nivelar", action="store_true")
    ap.add_argument("--tapar", type=float, default=0.40, help="tapa huecos de pared de hasta esto (m); 0 = no")
    ap.add_argument("--usar", action="store_true", help="copiarlo como ~/.go2_v2/mapas/mapa_ultimo.pcd")
    ap.add_argument("--mapas", default=os.path.expanduser("~/.go2_v2/mapas"))
    a = ap.parse_args(argv)
    try:
        res, _ = mapa_hd(a.sesion, voxel=a.voxel, lazos=not a.sin_lazos, nivelar=not a.sin_nivelar,
                         tapar=a.tapar)
    except (IOError, ValueError) as e:
        log("ERROR: %s" % e)
        return 1
    log("")
    log(informe(res))
    if a.usar:
        log("copiado como %s: 'go2v2 lanzar mapa:=ultimo' localiza en el mapa HD" %
            usar_como_ultimo(os.path.join(a.sesion, "hd"), a.mapas))
    return 0


if __name__ == "__main__":
    sys.exit(main())
