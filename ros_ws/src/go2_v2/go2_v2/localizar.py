"""UBICARSE en un mapa guardado mirando las PAREDES (sin ROS, sin scipy: solo numpy). Lo usa go2_ubicar (ubicar_nodo.py).
Se prueba solo: pruebas/prueba_localizar.py (una casa simulada).

30/10 noche. Por que: con el mapa armandose mientras camina (SLAM puro), cualquier deriva queda pegada en el mapa para siempre
(la raya del empujon, las paredes dobles). Lo "industrial" (lo que hace la app de Unitree): se mapea UNA vez con calma,
se guarda, y despues el perro solo se UBICA en ese mapa, que no se toca mas (FAST-LIO con go2.congelar_mapa). Para eso
hay que saber donde esta el perro al arrancar (o despues de que lo levanten y lo dejen en otro lado). Esto lo resuelve
como lo haria una persona: mira a que distancia estan las paredes alrededor y busca en el plano el unico lugar donde
esas distancias encajan.

Como:
  * del mapa (PCD de go2_mapa) se toma una FRANJA de paredes (0.15 a 1.6 m sobre el piso: muebles altos, paredes,
    puertas; sin piso ni techo) -> plano 2D -> "campo de parecido": 1 sobre una pared, cae como una campana (sigma)
    al alejarse;
  * del lidar, ~1.5 s quieto (el L1 es ralo: se juntan barridos), nivelado con la gravedad de la IMU del cuerpo, la
    misma franja -> puntos 2D alrededor del perro;
  * BUSQUEDA GLOBAL: para cada rumbo (cada 2.5 grados) se prueban TODAS las posiciones de una vez con una correlacion
    por FFT (el plano del barrido contra el plano del mapa): ~1-2 s para una casa. Se quedan los mejores candidatos
    (separados), se afinan (1 cm, 0.25 grados) y se comparan: si el segundo es casi tan bueno, es AMBIGUO (una pieza
    simetrica): no se adivina;
  * con PISTA (la ultima pose guardada, el origen, o la que marcas en RViz) se busca solo cerca (+-0.75 m, +-30 grados);
  * 'coincide' = fraccion de los puntos de pared del barrido que caen a menos de ~6 cm de una pared del mapa. Sano: 0.6
    a 0.9 (muebles movidos y gente bajan un poco). Menos de 0.3 = el perro no esta donde cree.
"""
import math
import time

import numpy as np

BANDA = (0.15, 1.6)        # m sobre el piso: lo que cuenta como pared


# ------------------------------------------------------------------------------------------------------ utilidades
def leer_pcd(ruta):
    """PCD con x y z float (binario o ascii; el que escribe go2_mapa y el de FAST-LIO/PCL) -> (n, 3) float64."""
    with open(ruta, "rb") as f:
        cab = {}
        while True:
            linea = f.readline()
            if not linea:
                raise ValueError("PCD sin DATA")
            t = linea.decode("ascii", "replace").strip()
            if not t or t.startswith("#"):
                continue
            k, _, v = t.partition(" ")
            cab[k.upper()] = v.split()
            if k.upper() == "DATA":
                break
        campos = cab["FIELDS"]
        tam = [int(s) for s in cab["SIZE"]]
        tipo = cab["TYPE"]
        cuenta = [int(c) for c in cab.get("COUNT", ["1"] * len(campos))]
        n = int(cab["POINTS"][0])
        modo = cab["DATA"][0].lower()
        if not all(c in campos for c in "xyz"):
            raise ValueError("el PCD no tiene x y z")
        if modo == "ascii":
            datos = np.loadtxt(f, ndmin=2)
            cols = []
            i = 0
            for c, k in zip(campos, cuenta):
                cols.append((c, i))
                i += k
            ix = dict(cols)
            return datos[:n, [ix["x"], ix["y"], ix["z"]]].astype(np.float64)
        if modo != "binary":
            raise ValueError("PCD '%s' no soportado (binary o ascii)" % modo)
        mapa_tipo = {("F", 4): "<f4", ("F", 8): "<f8", ("U", 1): "u1", ("U", 2): "<u2", ("U", 4): "<u4",
                     ("I", 1): "i1", ("I", 2): "<i2", ("I", 4): "<i4"}
        dt = np.dtype([(c if k == 1 else c, mapa_tipo[(tp, s)], (k,) if k > 1 else ())
                       for c, s, tp, k in zip(campos, tam, tipo, cuenta)])
        crudo = np.frombuffer(f.read(n * dt.itemsize), dtype=dt, count=n)
        return np.c_[crudo["x"], crudo["y"], crudo["z"]].astype(np.float64)


def piso_de(z, desde=-1.2, hasta=0.2, paso=0.02):
    """z del piso: el escalon de 2 cm con mas puntos entre 'desde' y 'hasta' (el piso es la superficie mas grande)."""
    z = np.asarray(z, np.float64)
    z = z[(z > desde) & (z < hasta)]
    if len(z) < 20:
        return None
    b = np.floor((z - desde) / paso).astype(np.int64)
    c = np.bincount(b)
    k = int(np.argmax(c))
    sel = z[b == k]
    return float(np.median(sel))


def rot_entre(a, b):
    a = np.asarray(a, np.float64) / np.linalg.norm(a)
    b = np.asarray(b, np.float64) / np.linalg.norm(b)
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    c = float(np.dot(a, b))
    if s < 1e-12:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]) / s
    th = math.atan2(s, c)
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def envolver(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _ocupacion(xy, x0, y0, res, forma):
    i = np.floor((xy[:, 0] - x0) / res).astype(np.int64)
    j = np.floor((xy[:, 1] - y0) / res).astype(np.int64)
    ok = (i >= 0) & (i < forma[0]) & (j >= 0) & (j < forma[1])
    occ = np.zeros(forma, bool)
    occ[i[ok], j[ok]] = True
    return occ


def _campo(occ, res, sigma):
    """1 sobre una pared, exp(-d^2 / 2 sigma^2) al alejarse (hasta 3 sigma): maximo sobre una ventana."""
    r = max(1, int(math.ceil(3.0 * sigma / res)))
    L = np.zeros(occ.shape, np.float32)
    H, W = occ.shape
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            d2 = (di * di + dj * dj) * res * res
            if d2 > 9 * sigma * sigma:
                continue
            w = math.exp(-d2 / (2 * sigma * sigma))
            a0, a1 = max(0, di), H + min(0, di)
            b0, b1 = max(0, dj), W + min(0, dj)
            src = occ[a0 - di:a1 - di, b0 - dj:b1 - dj]
            dst = L[a0:a1, b0:b1]
            np.maximum(dst, np.where(src, w, 0.0).astype(np.float32), out=dst)
    return L


class Nivel(object):
    """El mapa de paredes a una resolucion: campo de parecido + su FFT (para la busqueda global)."""

    def __init__(self, xy, piso_xy, x0, y0, ancho, alto, res, sigma):
        self.res = float(res)
        self.x0, self.y0 = x0, y0
        self.forma = (int(math.ceil(ancho / res)) + 1, int(math.ceil(alto / res)) + 1)
        self.L = _campo(_ocupacion(xy, x0, y0, res, self.forma), res, sigma)
        # donde hay PISO en el mapa (con 0.35 m de margen): el perro solo puede estar ahi (no adentro de una pared ni
        # afuera de la casa). Sin piso en el mapa (mapa sin piso): todo vale
        if piso_xy is not None and len(piso_xy) > 50:
            p = _ocupacion(piso_xy, x0, y0, res, self.forma)
            self.piso = _campo(p, res, 0.12) > 0.05
        else:
            self.piso = np.ones(self.forma, bool)
        self._fft = {}

    def consultar(self, x, y):
        """Campo en (x, y) (arrays), interpolado bilineal; 0 fuera del mapa."""
        fi = (np.asarray(x) - self.x0) / self.res - 0.5
        fj = (np.asarray(y) - self.y0) / self.res - 0.5
        i0 = np.floor(fi).astype(np.int64)
        j0 = np.floor(fj).astype(np.int64)
        a, b = fi - i0, fj - j0
        H, W = self.forma
        out = np.zeros(np.shape(fi), np.float64)
        for di, dj, w in ((0, 0, (1 - a) * (1 - b)), (1, 0, a * (1 - b)), (0, 1, (1 - a) * b), (1, 1, a * b)):
            i, j = i0 + di, j0 + dj
            ok = (i >= 0) & (i < H) & (j >= 0) & (j < W)
            v = np.zeros(np.shape(fi), np.float64)
            v[ok] = self.L[i[ok], j[ok]]
            out += w * v
        return out

    def en_piso(self, x, y):
        i = int(math.floor((x - self.x0) / self.res))
        j = int(math.floor((y - self.y0) / self.res))
        H, W = self.forma
        return 0 <= i < H and 0 <= j < W and bool(self.piso[i, j])

    def fft(self, forma):
        if forma not in self._fft:
            P = np.zeros(forma, np.float32)
            P[:self.forma[0], :self.forma[1]] = self.L
            self._fft[forma] = np.fft.rfft2(P)
        return self._fft[forma]


class MapaParedes(object):
    """El mapa guardado listo para ubicarse: dos niveles (10 cm para buscar, 5 cm para afinar)."""

    def __init__(self, xyz, banda=BANDA, piso=None):
        xyz = np.asarray(xyz, np.float64).reshape(-1, 3)
        xyz = xyz[np.all(np.isfinite(xyz), axis=1)]
        self.piso = piso_de(xyz[:, 2]) if piso is None else float(piso)
        if self.piso is None:
            raise ValueError("no encuentro el piso en el mapa (hay piso en el PCD?)")
        z = xyz[:, 2] - self.piso
        self.paredes = xyz[(z > banda[0]) & (z < banda[1]), :2]
        if len(self.paredes) < 50:
            raise ValueError("el mapa casi no tiene paredes (%d puntos entre %.2f y %.2f m del piso)"
                             % (len(self.paredes), banda[0], banda[1]))
        piso_xy = xyz[np.abs(z) < 0.06, :2]
        self.banda = banda
        lo = self.paredes.min(0) - 1.0
        hi = self.paredes.max(0) + 1.0
        self.x0, self.y0 = float(lo[0]), float(lo[1])
        self.ancho, self.alto = float(hi[0] - lo[0]), float(hi[1] - lo[1])
        self.grueso = Nivel(self.paredes, piso_xy, self.x0, self.y0, self.ancho, self.alto, 0.10, 0.10)
        self.fino = Nivel(self.paredes, piso_xy, self.x0, self.y0, self.ancho, self.alto, 0.05, 0.05)

    # ------------------------------------------------------------------------------------------------------------
    def coincide(self, xy_mundo, tol=0.5):
        """Fraccion de los puntos de pared (en el marco del mapa) que caen sobre una pared del mapa (campo > tol:
        a menos de ~6 cm). None si hay muy pocos puntos."""
        xy = np.asarray(xy_mundo, np.float64).reshape(-1, 2)
        if len(xy) < 30:
            return None
        return float(np.mean(self.fino.consultar(xy[:, 0], xy[:, 1]) > tol))

    def _puntaje(self, nivel, xy, x, y, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        X = x + c * xy[:, 0] - s * xy[:, 1]
        Y = y + s * xy[:, 0] + c * xy[:, 1]
        return float(nivel.consultar(X, Y).mean())

    def afinar(self, xy, x, y, yaw, pasos=((0.04, 1.0), (0.02, 0.5), (0.01, 0.25))):
        """Busqueda local en escalera (posicion y rumbo) sobre el campo fino."""
        mejor = self._puntaje(self.fino, xy, x, y, yaw)
        for dp, dg in pasos:
            da = math.radians(dg)
            mejoro = True
            n = 0
            while mejoro and n < 30:
                mejoro = False
                n += 1
                for ddx, ddy, dda in ((dp, 0, 0), (-dp, 0, 0), (0, dp, 0), (0, -dp, 0), (0, 0, da), (0, 0, -da)):
                    p = self._puntaje(self.fino, xy, x + ddx, y + ddy, yaw + dda)
                    if p > mejor + 1e-6:
                        mejor, x, y, yaw = p, x + ddx, y + ddy, yaw + dda
                        mejoro = True
        return x, y, envolver(yaw), mejor

    def buscar(self, xy, pista=None, radio=0.75, grados=30.0, paso_grados=2.5, candidatos=8, separacion=0.5):
        """xy: (n, 2) puntos de pared del barrido, alrededor del LIDAR, ya nivelados (x adelante del perro).
        pista: (x, y, yaw) o None (busqueda global). Devuelve dict: x, y, yaw, coincide, segundo, ambiguo,
        candidatos [(x, y, yaw, coincide)], ms."""
        t0 = time.perf_counter()
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        if len(xy) < 30:
            return None
        nv = self.grueso
        res = nv.res
        R = float(np.max(np.hypot(xy[:, 0], xy[:, 1]))) + res      # girado, ningun punto se sale de la imagen
        ns = int(math.ceil(2 * R / res)) + 1
        cs = ns // 2                                     # indice del perro en la imagen del barrido
        forma = (nv.forma[0] + ns, nv.forma[1] + ns)
        F = nv.fft(forma)
        if pista is None:
            yaws = np.radians(np.arange(0.0, 360.0, paso_grados))
        else:
            yaws = pista[2] + np.radians(np.arange(-grados, grados + 1e-6, paso_grados))
        cand = []
        for yaw in yaws:
            c, s = math.cos(yaw), math.sin(yaw)
            u = c * xy[:, 0] - s * xy[:, 1]
            v = s * xy[:, 0] + c * xy[:, 1]
            i = np.floor(u / res + 0.5).astype(np.int64) + cs
            j = np.floor(v / res + 0.5).astype(np.int64) + cs
            S = np.zeros(forma, np.float32)
            np.add.at(S, (i, j), 1.0)
            S = np.minimum(S, 1.0)                       # una celda cuenta una vez (no gana lo que tiene mas puntos)
            n = float(S.sum())
            C = np.fft.irfft2(np.conj(np.fft.rfft2(S)) * F, s=forma) / max(n, 1.0)
            # C[t] = sum S(u) L(u + t): el perro en la celda t + cs del mapa (t negativo da la vuelta)
            ti = np.arange(forma[0])
            tj = np.arange(forma[1])
            pi = np.where(ti >= forma[0] - cs, ti - forma[0], ti) + cs
            pj = np.where(tj >= forma[1] - cs, tj - forma[1], tj) + cs
            okj = (pj >= 0) & (pj < nv.forma[1])
            oki = (pi >= 0) & (pi < nv.forma[0])
            Cv = C[np.ix_(oki, okj)]
            PI, PJ = pi[oki], pj[okj]
            X = nv.x0 + (PI + 0.5) * res
            Y = nv.y0 + (PJ + 0.5) * res
            valido = nv.piso[np.ix_(PI, PJ)]
            if pista is not None:
                valido = valido & ((X[:, None] - pista[0]) ** 2 + (Y[None, :] - pista[1]) ** 2 <= radio * radio)
            Cv = np.where(valido, Cv, -1.0)
            # los 3 mejores de este rumbo (separados)
            plano = Cv.ravel()
            k = min(len(plano), 40)
            if k == 0:
                continue
            idx = np.argpartition(-plano, k - 1)[:k]
            idx = idx[np.argsort(-plano[idx])]
            tomados = []
            for f in idx:
                if plano[f] <= 0:
                    break
                a, b = divmod(int(f), Cv.shape[1])
                x, y = float(X[a]), float(Y[b])
                if all((x - q[0]) ** 2 + (y - q[1]) ** 2 > separacion ** 2 for q in tomados):
                    tomados.append((x, y))
                    cand.append((float(plano[f]), x, y, float(yaw)))
                if len(tomados) >= 3:
                    break
        if not cand:
            return None
        cand.sort(key=lambda c: -c[0])
        # los mejores distintos (posicion o rumbo), afinados
        elegidos = []
        for p, x, y, yaw in cand:
            if all(math.hypot(x - e[1], y - e[2]) > separacion or abs(envolver(yaw - e[3])) > math.radians(20)
                   for e in elegidos):
                elegidos.append((p, x, y, yaw))
            if len(elegidos) >= candidatos:
                break
        finos = []
        for _, x, y, yaw in elegidos:
            fx, fy, fyaw, _p = self.afinar(xy, x, y, yaw)
            c, s = math.cos(fyaw), math.sin(fyaw)
            co = self.coincide(np.c_[fx + c * xy[:, 0] - s * xy[:, 1], fy + s * xy[:, 0] + c * xy[:, 1]])
            finos.append((co if co is not None else 0.0, fx, fy, fyaw))
        finos.sort(key=lambda c: -c[0])
        mejor = finos[0]
        segundo = 0.0
        for co, x, y, yaw in finos[1:]:
            if math.hypot(x - mejor[1], y - mejor[2]) > separacion or abs(envolver(yaw - mejor[3])) > math.radians(20):
                segundo = co
                break
        return {"x": mejor[1], "y": mejor[2], "yaw": mejor[3], "coincide": round(mejor[0], 3),
                "segundo": round(segundo, 3), "ambiguo": bool(segundo > 0.85 * mejor[0] and mejor[0] - segundo < 0.12),
                "candidatos": [(round(c[1], 3), round(c[2], 3), round(math.degrees(c[3]), 1), round(c[0], 3))
                               for c in finos[:5]],
                "ms": round(1000 * (time.perf_counter() - t0), 1), "puntos": int(len(xy))}


# ------------------------------------------------------------------------------------------------------ el barrido
def barrido_paredes(xyz_cuerpo, arriba=None, banda=BANDA, r_min=0.4, r_max=10.0, celda=0.05):
    """Nubes del L1 en el marco 'body' de go2_sensores (n, 3) -> (puntos de pared 2D nivelados, piso del barrido).
    arriba: la vertical vista desde el cuerpo (la aceleracion media de la IMU del cuerpo, quieto); None = el cuerpo
    derecho. Un punto por celda de 'celda' m (el L1 junta muchos puntos cerca y pocos lejos)."""
    p = np.asarray(xyz_cuerpo, np.float64).reshape(-1, 3)
    p = p[np.all(np.isfinite(p), axis=1)]
    if arriba is not None:
        p = p @ rot_entre(arriba, [0.0, 0.0, 1.0]).T
    r = np.hypot(p[:, 0], p[:, 1])
    piso = piso_de(p[(r > 0.5) & (r < 3.0), 2], desde=-0.8, hasta=0.0)
    if piso is None:
        return None, None
    z = p[:, 2] - piso
    k = (z > banda[0]) & (z < banda[1]) & (r > r_min) & (r < r_max)
    xy = p[k, :2]
    if len(xy) == 0:
        return xy, piso
    c = np.floor(xy / celda).astype(np.int64)
    _, idx = np.unique(c[:, 0] * 1000003 + c[:, 1], return_index=True)
    return xy[np.sort(idx)], piso
