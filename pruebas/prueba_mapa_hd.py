"""Prueba del MAPA HD (31/10) sin el perro ni ROS: una casa simulada, un L1 simulado (direcciones al azar en cada nube,
ruido de 2 cm), un SLAM con DERIVA (el mapa sale doble), reflejos del porcelanato y una persona caminando.

  1. graba la sesion con GrabadorSesion + Emparejador (como go2_mapa: poses y nubes en cualquier orden)
  2. arma el mapa "como en vivo" (voxel 5 cm, 5 vistas: lo de go2_mapa) y el mapa HD (mapa_hd.py)
  3. mide contra la casa de verdad: distancia de cada punto a la superficie real, puntos fantasma (> 10 cm de todo),
     reflejos (debajo del piso), rastro de la persona, patas de la mesa (no se tienen que borrar), espesor de pared.

  python3 pruebas/prueba_mapa_hd.py [--salto] [--guardar CARPETA]
"""
import math
import os
import shutil
import sys
import tempfile
import time

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "..", "ros_ws", "src", "go2_v2"))
sys.path.insert(0, AQUI)

from go2_v2 import sesion as SES      # noqa: E402
from go2_v2 import mapa_hd as HD      # noqa: E402
import casa_sim as CS                 # noqa: E402

ALTO = CS.ALTO
TECHO = CS.TECHO


def casa_gruesa():
    """La casa de casa_sim con paredes de verdad: las interiores de 12 cm (dos caras + cantos), las de afuera de una cara."""
    S = []
    for x0, y0, x1, y1, z0, z1 in CS.casa():
        afuera = (x0 == x1 and x0 in (0, 9)) or (y0 == y1 and y0 in (0, 7))
        if z1 < TECHO - 0.01 or afuera:
            S.append((x0, y0, x1, y1, z0, z1))
            continue
        L = math.hypot(x1 - x0, y1 - y0)
        nx, ny = -(y1 - y0) / L * 0.06, (x1 - x0) / L * 0.06
        S += [(x0 + nx, y0 + ny, x1 + nx, y1 + ny, z0, z1), (x0 - nx, y0 - ny, x1 - nx, y1 - ny, z0, z1),
              (x0 + nx, y0 + ny, x0 - nx, y0 - ny, z0, z1), (x1 + nx, y1 + ny, x1 - nx, y1 - ny, z0, z1)]
    return np.array(S, np.float64)


CASA = None


def segmentos(persona=None):
    global CASA
    if CASA is None:
        CASA = casa_gruesa()
    S = list(CASA)
    if persona is not None:
        px, py = persona
        S += CS._caja(px - 0.2, py - 0.2, px + 0.2, py + 0.2, 1.7)
    return np.array(S, np.float64)


def rayos(S, o, d, piso=True):
    """Distancia a lo primero que toca cada rayo (origen o en coordenadas del piso: z = altura) o inf."""
    x, y, z = o
    dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
    rango = np.full(len(d), np.inf)
    for x0, y0, x1, y1, z0, z1 in S:
        ex, ey = x1 - x0, y1 - y0
        den = dx * ey - dy * ex
        ok = np.abs(den) > 1e-9
        den = np.where(ok, den, 1.0)
        t = ((x0 - x) * ey - (y0 - y) * ex) / den
        u = ((x0 - x) * dy - (y0 - y) * dx) / den
        hit = ok & (t > 0.02) & (u >= 0) & (u <= 1)
        zz = z + np.where(hit, t, 0.0) * dz
        hit &= (zz >= z0) & (zz <= z1)
        rango = np.where(hit & (t < rango), t, rango)
    if piso:
        with np.errstate(divide="ignore", invalid="ignore"):
            tp = np.where(dz < -1e-6, -z / dz, np.inf)
            tt = np.where(dz > 1e-6, (TECHO - z) / dz, np.inf)
        rango = np.minimum(rango, np.minimum(tp, tt))
    return rango


def recorrido():
    """Dos vueltas por la casa (sala, cocina, pieza, pasillo) a 0.5 m/s."""
    W = [(1.5, 3.0), (3.0, 3.6), (4.5, 3.5), (6.0, 2.5), (7.8, 2.4), (7.6, 4.8), (6.5, 5.5), (5.5, 4.2), (4.5, 3.6),
         (2.95, 4.0), (2.95, 5.5), (1.8, 5.9), (2.9, 5.6), (2.95, 4.0), (1.5, 3.0)]
    W = W + W[1:]
    pts = [np.array(W[0], float)]
    for a, b in zip(W[:-1], W[1:]):
        a, b = np.array(a, float), np.array(b, float)
        n = max(1, int(np.linalg.norm(b - a) / (0.5 / 15)))
        for k in range(1, n + 1):
            pts.append(a + (b - a) * k / n)
    P = np.array(pts)
    yaw = np.zeros(len(P))
    d = np.diff(P, axis=0)
    yaw[1:] = np.arctan2(d[:, 1], d[:, 0])
    yaw[0] = yaw[1]
    # suavizar el rumbo (el perro gira de a poco)
    yu = np.unwrap(yaw)
    k = np.ones(9) / 9
    yu = np.convolve(np.pad(yu, 4, mode="edge"), k, mode="valid")
    return P, yu


def persona_en(t):
    """Una persona que camina por la sala entre (1.2, 1.5) y (3.6, 2.6) durante los primeros 60 s, despues se va."""
    if t > 60:
        return None
    f = 0.5 - 0.5 * math.cos(t / 6.0)
    return (1.2 + 2.4 * f, 1.5 + 1.1 * f)


def simular(carpeta, rng, salto=None, n_rayos=1300, ruido=0.018, reflejos=True, persona=True):
    """Graba la sesion simulada; devuelve las poses de verdad (S, 4: x y z_cuerpo yaw)."""
    P, yaw = recorrido()
    n = len(P)
    t = np.arange(n) / 15.0
    g = SES.GrabadorSesion(carpeta, max_gb=2, cada_s=10.0, motivo="simulacion", extra={"simulado": True})
    E = SES.Emparejador()
    # deriva del SLAM: rumbo (sesgo + paseo al azar), escala 1 %, altura
    camino = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    dyaw = np.radians(0.08) * camino + np.cumsum(rng.normal(0, np.radians(0.03), n))
    dz = 0.0025 * camino
    o = np.zeros((n, 3))
    o[0] = (P[0, 0], P[0, 1], 0.0)
    for k in range(1, n):
        a = dyaw[k - 1]
        step = (P[k] - P[k - 1]) * 1.002
        o[k, :2] = o[k - 1, :2] + np.array([math.cos(a) * step[0] - math.sin(a) * step[1],
                                            math.sin(a) * step[0] + math.cos(a) * step[1]])
    o[:, 2] = dz
    oyaw = yaw + dyaw
    if salto is not None:
        # el SLAM salta y sigue coherente desde ahi (como FAST-LIO): todo lo que sigue, girado y corrido en bloque
        k0 = int(salto["en"] * n)
        a = math.radians(salto["dyaw"])
        c0 = o[k0, :2].copy()
        Rj = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        o[k0:, :2] = (o[k0:, :2] - c0) @ Rj.T + c0 + salto["dxy"]
        oyaw[k0:] += a
    verdad = np.c_[P, np.zeros(n), yaw]
    for k in range(n):
        roll, pitch = np.radians(rng.normal(0, 1.0)), np.radians(rng.normal(0, 1.0))
        Rrp = HD.rz(0) @ _rx(roll) @ _ry(pitch)
        Rt = HD.rz(yaw[k]) @ Rrp           # cuerpo -> mundo (verdad)
        # direcciones al azar (el L1 no repite el patron): elevacion -40..+55
        el = np.radians(rng.uniform(-40, 55, n_rayos))
        az = rng.uniform(-np.pi, np.pi, n_rayos)
        dloc = np.c_[np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]
        dw = dloc @ Rt.T
        origen = (P[k, 0], P[k, 1], ALTO)
        S = segmentos(persona_en(t[k]) if persona else None)
        r = rayos(S, origen, dw)
        ok = np.isfinite(r) & (r > 0.3) & (r < 25)
        rr = r + rng.normal(0, ruido, len(r))
        pw = np.array(origen)[None, :] + dw * rr[:, None]
        if reflejos:
            # porcelanato en la sala (x 0..5, y 0..4.5): rayos que pegan en el piso de costado -> reflejo
            hp = np.array(origen)[None, :] + dw * r[:, None]
            en_piso = ok & (np.abs(hp[:, 2]) < 1e-6) & (hp[:, 0] < 5) & (hp[:, 1] < 4.5) & (dw[:, 2] > -0.5)
            en_piso &= rng.random(len(r)) < 0.35
            if en_piso.any():
                d2 = dw[en_piso].copy()
                d2[:, 2] *= -1
                r2 = np.array([rayos(S, hp[i], d2[j:j + 1])[0] for j, i in enumerate(np.nonzero(en_piso)[0])])
                fin = np.isfinite(r2) & (r2 < 15)
                idx = np.nonzero(en_piso)[0][fin]
                pw[idx] = np.array(origen)[None, :] + dw[idx] * (r[idx] + r2[fin])[:, None]
        pw = pw[ok]
        # puntos raros sueltos
        raros = rng.uniform([0, 0, 0], [9, 7, 2.4], (int(0.01 * len(pw)), 3))
        pw = np.vstack([pw, raros])
        cuerpo = (pw - np.array(origen)) @ Rt          # R^T (p - o)
        # lo que publica FAST-LIO: la nube con la pose del SLAM (con deriva) + esa pose
        Ro = HD.rz(oyaw[k]) @ Rrp
        to = np.array([o[k, 0], o[k, 1], o[k, 2]])
        reg = cuerpo @ Ro.T + to
        q = _quat(Ro)
        inten = rng.uniform(20, 200, len(reg))
        # orden mezclado: a veces la nube llega antes que la pose
        datos = (reg.astype(np.float32), inten, True, "camera_init")
        if rng.random() < 0.5:
            listos = E.nube(t[k], datos) + E.pose(t[k], to, q)
        else:
            listos = E.pose(t[k], to, q) + E.nube(t[k], datos)
        for lst in listos:
            g.agregar(lst[0], lst[1], lst[2], *lst[3])
    g.cerrar()
    return g.carpeta, verdad, np.c_[o, oyaw]


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _quat(R):
    w = math.sqrt(max(0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-6:
        return np.array([(R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w])
    raise ValueError("cuaternion")


# ---------------------------------------------------------------- medir contra la casa de verdad
def distancia_casa(Pm, origen_mapa):
    """Distancia de cada punto (marco del mapa) a la superficie real mas cercana (paredes, muebles, piso, techo)."""
    # marco del mapa -> casa: el mapa arranca en la pose 0 del SLAM (x0, y0, L1 a ALTO) con rumbo 0 del SLAM
    x0, y0, yaw0 = origen_mapa
    c, s = math.cos(yaw0), math.sin(yaw0)
    X = Pm[:, 0] * c - Pm[:, 1] * s + x0
    Y = Pm[:, 0] * s + Pm[:, 1] * c + y0
    Zf = Pm[:, 2] + ALTO
    best = np.minimum(np.abs(Zf), np.abs(Zf - TECHO))
    for x0_, y0_, x1, y1, z0, z1 in segmentos():
        ex, ey = x1 - x0_, y1 - y0_
        L2 = ex * ex + ey * ey
        u = np.clip(((X - x0_) * ex + (Y - y0_) * ey) / L2, 0, 1)
        dh = np.hypot(X - (x0_ + u * ex), Y - (y0_ + u * ey))
        dv = np.maximum(0, np.maximum(z0 - Zf, Zf - z1))
        best = np.minimum(best, np.hypot(dh, dv))
    return best, np.c_[X, Y, Zf]


def mapa_en_vivo(S, voxel=0.05, min_vistas=5):
    """Lo que arma go2_mapa: las nubes con la pose del SLAM, voxel 5 cm, vistos en 5+ nubes (centro del voxel)."""
    from go2_v2.filtros import AcumuladorMapa
    A = AcumuladorMapa(tam=voxel)
    for s in range(len(S["t"])):
        A.agregar(HD.puntos_mundo(S, s))
        if s % 200 == 0:
            A.consolidar()
    return A.puntos(min_vistas=min_vistas).astype(np.float64)


def medir(nombre, Pm, origen):
    d, Q = distancia_casa(Pm, origen)
    X, Y, Z = Q[:, 0], Q[:, 1], Q[:, 2]
    dentro = (X > -0.3) & (X < 9.3) & (Y > -0.3) & (Y < 7.3)
    r = {}
    r["puntos"] = len(Pm)
    r["dist_mediana_mm"] = float(np.median(d) * 1000)
    r["dist_p90_mm"] = float(np.percentile(d, 90) * 1000)
    r["fantasmas_pct"] = float(100 * np.mean(d > 0.10))
    r["reflejos"] = int(np.sum(dentro & (Z < -0.08)))
    # rastro de la persona: corredor (1.2,1.5)-(3.6,2.6), 0.3..1.5 m de alto, lejos de patas de mesa
    ax, ay, bx, by = 1.2, 1.5, 3.6, 2.6
    ex, ey = bx - ax, by - ay
    u = np.clip(((X - ax) * ex + (Y - ay) * ey) / (ex * ex + ey * ey), 0, 1)
    dper = np.hypot(X - (ax + u * ex), Y - (ay + u * ey))
    r["persona"] = int(np.sum((dper < 0.25) & (Z > 0.9) & (Z < 1.6)))
    # patas de la mesa (x 1.0/2.0, y 1.0/2.0, 6 cm, 0.75 m de alto)
    patas = 0
    for px, py in ((1.03, 1.03), (2.03, 1.03), (1.03, 2.03), (2.03, 2.03)):
        patas += int(np.sum((np.hypot(X - px, Y - py) < 0.08) & (Z > 0.15) & (Z < 0.7)))
    r["patas_mesa"] = patas
    # espesor de la pared interior x = 5 (12 cm: caras en 4.94 y 5.06; y 0.3..2.7, z 0.3..2.0): desvio a su cara
    w = (np.abs(X - 5) < 0.25) & (Y > 0.3) & (Y < 2.7) & (Z > 0.3) & (Z < 2.0)
    dc = np.where(X < 5, X - 4.94, X - 5.06)
    r["pared_desvio_mm"] = float(np.sqrt(np.mean(dc[w] ** 2)) * 1000) if w.sum() > 10 else -1
    print("  %-10s %8d pts | dist mediana %5.1f mm, p90 %6.1f mm | fantasmas %5.2f %% | reflejos %5d | persona %5d |"
          " patas mesa %4d | pared: desvio %5.1f mm" % (nombre, r["puntos"], r["dist_mediana_mm"], r["dist_p90_mm"],
                                                       r["fantasmas_pct"], r["reflejos"], r["persona"], r["patas_mesa"],
                                                       r["pared_desvio_mm"]))
    return r


def prueba_escalera_y_reflejos():
    """Piso.reflejos solo: una escalera que BAJA (3 escalones de 17 cm) tiene que quedar entera; el reflejo de la casa
    debajo de un piso plano (y debajo de una pared), afuera."""
    rng = np.random.default_rng(1)
    P = []
    xs, ys = np.meshgrid(np.arange(0, 6, 0.03), np.arange(0, 4, 0.03))
    piso = np.c_[xs.ravel(), ys.ravel(), np.zeros(xs.size)]
    hueco = (piso[:, 0] > 4.0) & (piso[:, 1] > 1.0) & (piso[:, 1] < 2.0)
    P.append(piso[~hueco])
    esc = []
    for k in range(3):                                   # pisadas de 28 cm y contrahuellas de 17 cm, 1 m de ancho
        x0 = 4.0 + 0.28 * k
        gx, gy = np.meshgrid(np.arange(x0, x0 + 0.28, 0.03), np.arange(1.0, 2.0, 0.03))
        esc.append(np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, -0.17 * (k + 1))])
        gz, gy2 = np.meshgrid(np.arange(-0.17 * (k + 1), -0.17 * k, 0.03), np.arange(1.0, 2.0, 0.03))
        esc.append(np.c_[np.full(gz.size, x0), gy2.ravel(), gz.ravel()])
    gx, gy = np.meshgrid(np.arange(4.84, 6.0, 0.03), np.arange(1.0, 2.0, 0.03))
    esc.append(np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, -0.51)])          # el piso de abajo
    E = np.vstack(esc)
    gz, gy = np.meshgrid(np.arange(0, 2.4, 0.03), np.arange(0, 4, 0.03))
    pared = np.c_[np.zeros(gz.size), gy.ravel(), gz.ravel()]                     # pared en x = 0
    gx, gz = np.meshgrid(np.arange(0, 3.5, 0.03), np.arange(0, 2.4, 0.03))
    pared2 = np.c_[gx.ravel(), np.full(gx.size, 4.0), gz.ravel()]                # pared en y = 4
    refl = np.vstack([pared[::3], pared2[::3]]) * np.array([1, 1, -1]) + [0.02, -0.02, 0]   # la casa en espejo
    refl = refl[refl[:, 2] < -0.05]
    C = np.vstack([P[0], E, pared, pared2, refl]) + rng.normal(0, 0.004, (len(P[0]) + len(E) + len(pared) +
                                                                         len(pared2) + len(refl), 3))
    C[:, 2] -= ALTO + 0.13                         # marco del SLAM: el perro (IMU) a 45 cm del piso
    tipo = np.r_[np.zeros(len(P[0])), np.ones(len(E)), np.zeros(len(pared) + len(pared2)), 2 * np.ones(len(refl))]
    tray = np.c_[np.linspace(0.8, 3.7, 60), np.full(60, 1.5), np.zeros(60)]
    # de donde se vio cada punto: el lidar a 45 cm del piso; la escalera desde el borde (si no, el borde la tapa); el
    # reflejo, a traves del piso (la recta al lidar cruza el piso)
    lid = np.where((tipo == 1)[:, None], [3.7, 1.5, 0.0], [2.0, 2.5, 0.0])
    vis = lid - C
    vis /= np.linalg.norm(vis, axis=1)[:, None]
    n, _, _, _ = HD.momentos_normales(C, 0.08)
    esp, _ = HD.momentos_normales.extra
    pz = HD.Piso(C, n, esp, tray, celda=0.1)
    r = pz.reflejos(C, vis)
    quedan_esc = 1 - r[tipo == 1].mean()
    fuera_refl = r[tipo == 2].mean()
    estat = r[tipo == 0].mean()
    print("  escalera que baja: queda %.1f %% | reflejos afuera %.1f %% | piso y paredes borrados %.2f %% | alto %.2f m"
          % (100 * quedan_esc, 100 * fuera_refl, 100 * estat, pz.alto))
    return quedan_esc, fuera_refl, estat


def correr(salto=None, guardar=None, semilla=3):
    rng = np.random.default_rng(semilla)
    raiz = tempfile.mkdtemp(prefix="go2hd_")
    try:
        t0 = time.time()
        carpeta, verdad, odo = simular(os.path.join(raiz, "sesiones"), rng, salto=salto)
        print("sesion simulada: %s (%.0f s)%s" % (carpeta, time.time() - t0, "  CON SALTO DEL SLAM" if salto else ""))
        S = SES.leer_sesion(carpeta)
        # el recorder guarda bien: la nube vuelve al marco del cuerpo
        assert len(S["t"]) >= 0.97 * len(verdad), (len(S["t"]), len(verdad))
        HD.T0 = time.time()
        res, C = HD.mapa_hd(carpeta)
        # el marco del mapa es el del SLAM, que arranca en la pose de verdad (con z = 0 a la altura del L1)
        origen = (0.0, 0.0, 0.0)
        Mv = mapa_en_vivo(S)
        print("contra la casa de verdad:")
        rv = medir("en vivo", Mv, origen)
        rh = medir("HD", C, origen)
        if guardar:
            os.makedirs(guardar, exist_ok=True)
            for f in os.listdir(os.path.join(carpeta, "hd")):
                shutil.copy(os.path.join(carpeta, "hd", f), os.path.join(guardar, f))
            HD.escribir_pcd_xyz(os.path.join(guardar, "mapa_en_vivo.pcd"), Mv)
            h = Mv[:, 2] + ALTO
            m = h < 1.9
            HD.render_planta(Mv[m], h[m], np.tile([0, 0, 1.0], (m.sum(), 1)), np.zeros((0, 3)),
                             os.path.join(guardar, "planta_en_vivo.png"), "MAPA EN VIVO (SIMULADO)")
        return res, rv, rh
    finally:
        shutil.rmtree(raiz, ignore_errors=True)


def main():
    guardar = None
    if "--guardar" in sys.argv:
        guardar = sys.argv[sys.argv.index("--guardar") + 1]
    fallas = []
    print("=== 1) deriva + reflejos + persona")
    res, rv, rh = correr(guardar=guardar)

    def chk(cond, msg):
        print(("  ok   " if cond else "  FALLA ") + msg)
        if not cond:
            fallas.append(msg)
    chk(res["lazos"] >= 5, "cerro lazos (%d)" % res["lazos"])
    chk(rh["fantasmas_pct"] < 0.5 * rv["fantasmas_pct"] and rh["fantasmas_pct"] < 2.0,
        "fantasmas (mapa doble): %.2f %% -> %.2f %%" % (rv["fantasmas_pct"], rh["fantasmas_pct"]))
    chk(rh["dist_p90_mm"] < 40, "p90 de distancia a la superficie real < 40 mm (%.1f)" % rh["dist_p90_mm"])
    chk(rh["reflejos"] < 0.1 * max(rv["reflejos"], 1) + 20, "reflejos: %d -> %d" % (rv["reflejos"], rh["reflejos"]))
    # (el mapa en vivo ya pierde casi todo lo que no se vio 5 veces: lo real ralo y la persona. El HD sin sacar gente
    # tiene ~3500 puntos de la persona en esa zona)
    chk(rh["persona"] < 60, "rastro de la persona: %d puntos (en vivo %d; sin sacarla ~3500)" % (rh["persona"],
                                                                                              rv["persona"]))
    chk(rh["patas_mesa"] >= 30, "las patas de la mesa siguen (%d puntos)" % rh["patas_mesa"])
    chk(0 <= rh["pared_desvio_mm"] < 12, "pared nitida: desvio %.1f mm (en vivo %.1f)" % (rh["pared_desvio_mm"],
                                                                                        rv["pared_desvio_mm"]))
    print("=== 0) escalera que baja + reflejos (solo la limpieza del piso)")
    qe, fr, es = prueba_escalera_y_reflejos()
    chk(qe > 0.9 and fr > 0.95 and es < 0.01, "escalera (%.0f %%), reflejos afuera (%.0f %%), nada real borrado" % (100 * qe, 100 * fr))
    if "--salto" in sys.argv or "--todo" in sys.argv:
        print("=== 2) el SLAM salta 3.5 m y 25 grados a mitad de la segunda vuelta")
        res2, rv2, rh2 = correr(salto={"en": 0.7, "dxy": np.array([2.5, -2.5]), "dyaw": 25.0}, semilla=5)
        chk(res2["tramos"] == 2, "detecto el salto (tramos %d)" % res2["tramos"])
        chk(res2.get("tramos_sin_unir", 1) == 0, "unio los dos tramos")
        chk(rh2["fantasmas_pct"] < 2.0, "sin mapa doble despues del salto: %.2f %% (en vivo %.2f %%)" %
            (rh2["fantasmas_pct"], rv2["fantasmas_pct"]))
        chk(rh2["reflejos"] < 100 and rh2["persona"] < 60,
            "reflejos %d, persona %d (en vivo %d, %d)" % (rh2["reflejos"], rh2["persona"], rv2["reflejos"], rv2["persona"]))
    print("FALLAS: %d" % len(fallas) if fallas else "TODO OK")
    return 1 if fallas else 0


if __name__ == "__main__":
    sys.exit(main())
