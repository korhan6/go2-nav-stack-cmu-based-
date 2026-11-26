"""Campo de distancias 2D (sin ROS, sin scipy).

Dos usos:
  1) CampoDistancias: grilla fina (4 cm) centrada en el robot. El planificador local consulta
     la distancia a obstaculos en los 3 circulos del cuerpo a lo largo de cada camino candidato.
     Propagacion iterativa con vecinos de 8 (Chamfer), solo hasta max_dist: ~1 ms para 200x200.
  2) distancias_cajas(cajas, puntos): distancia exacta de un conjunto de puntos a un conjunto de
     cajas alineadas (para A* en ruta.py).
"""
import numpy as np


def distancias_cajas(cajas, puntos):
    """Distancia minima de cada punto (n, 2) a la caja alineada mas cercana.
    cajas: (m, 4) con (xmin, ymin, xmax, ymax).  Devuelve (n,)."""
    if len(puntos) == 0:
        return np.empty(0)
    if len(cajas) == 0:
        return np.full(len(puntos), 1e6)
    c = np.asarray(cajas, np.float64)                # (m, 4)
    p = np.asarray(puntos, np.float64)               # (n, 2)
    px, py = p[:, 0:1], p[:, 1:2]                    # (n, 1)
    dx = np.maximum(np.maximum(c[np.newaxis, :, 0] - px, px - c[np.newaxis, :, 2]), 0.0)
    dy = np.maximum(np.maximum(c[np.newaxis, :, 1] - py, py - c[np.newaxis, :, 3]), 0.0)
    return np.sqrt(dx * dx + dy * dy).min(axis=1)    # (n,)


def sueltos(xy, celda=0.05, min_vecinos=3):
    """Mascara de los puntos (n, 2) que tienen COMPANIA: al menos 'min_vecinos' puntos (contando el propio) en su
    celda de 'celda' m y las 8 de alrededor. 30/10: el planificador tomaba un punto suelto (ruido del L1, el domo) como
    pared: dos puntos sueltos en las diagonales del perro le prohibian girar ('no paso' cuando si pasaba). Lo real (una
    pared, la pata de una silla, una persona) deja muchos puntos juntos en el mapa de terreno."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    if len(xy) == 0 or min_vecinos <= 1:
        return np.ones(len(xy), bool)
    c = np.floor(xy / celda).astype(np.int64)
    clave = c[:, 0] * 1000003 + c[:, 1]
    uni, cnt = np.unique(clave, return_counts=True)
    tot = np.zeros(len(xy), np.int64)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            v = (c[:, 0] + di) * 1000003 + (c[:, 1] + dj)
            pos = np.clip(np.searchsorted(uni, v), 0, len(uni) - 1)
            tot += np.where(uni[pos] == v, cnt[pos], 0)
    return tot >= min_vecinos


class CampoDistancias(object):
    """Grilla centrada en el robot que guarda, por celda, el PUNTO de obstaculo mas cercano a su centro.

    30/10: antes guardaba una distancia 'chamfer' en celdas enteras: el obstaculo y la consulta caian al
    borde de su celda y la diagonal se aproximaba -> error de hasta ~5 cm, justo la holgura que se exige en
    un paso angosto. Ahora: cada celda con obstaculos guarda el punto mas cercano a su centro; ese punto se
    propaga a las vecinas (8) mientras mejore; la consulta mide la distancia EXACTA de (x, y) a ese punto.
    Error tipico < 1 cm (salvo varios puntos en celdas vecinas a la misma distancia)."""

    def __init__(self, res=0.04, lado=8.0):
        self.res = float(res)
        self.n = int(round(lado / res))
        self.px = None      # (n, n) x del obstaculo mas cercano (nan = ninguno a menos de max_dist)
        self.py = None
        self.ox = 0.0       # esquina inferior (metros en el mapa)
        self.oy = 0.0
        self.max_dist = 0.6

    def calcular(self, obs_xy, cx, cy, max_dist=0.6):
        """Construye el campo centrado en (cx, cy).
        obs_xy: (n, 2) puntos obstaculo en el mapa. max_dist: propaga hasta aca (mas lejos = max_dist)."""
        n, r = self.n, self.res
        self.max_dist = float(max_dist)
        self.ox = cx - n * r * 0.5
        self.oy = cy - n * r * 0.5
        px = np.full((n, n), np.nan)
        py = np.full((n, n), np.nan)
        ctr = self.ox + (np.arange(n) + 0.5) * r          # centros en x (filas)
        cty = self.oy + (np.arange(n) + 0.5) * r          # centros en y (columnas)
        CX, CY = ctr[:, None], cty[None, :]
        if obs_xy is not None and len(obs_xy) > 0:
            obs = np.asarray(obs_xy, np.float64).reshape(-1, 2)
            i = np.floor((obs[:, 0] - self.ox) / r).astype(np.intp)
            j = np.floor((obs[:, 1] - self.oy) / r).astype(np.intp)
            # cada punto se ofrece a su celda y a las de alrededor (+-2): si dos puntos caen en la misma celda,
            # el que no queda ahi igual queda en las vecinas a las que esta mas cerca (antes se perdia ~1 de 6)
            off = np.arange(-2, 3)
            di, dj = np.meshgrid(off, off, indexing="ij")
            I = (i[:, None] + di.ravel()[None]).ravel()
            J = (j[:, None] + dj.ravel()[None]).ravel()
            Q = np.repeat(obs, di.size, axis=0)
            ok = (I >= 0) & (I < n) & (J >= 0) & (J < n)
            I, J, Q = I[ok], J[ok], Q[ok]
            if len(Q):
                flat = I * n + J
                d2 = (Q[:, 0] - ctr[I]) ** 2 + (Q[:, 1] - cty[J]) ** 2
                orden = np.lexsort((d2, flat))             # por celda, el mas cercano al centro primero
                _, primero = np.unique(flat[orden], return_index=True)
                sel = orden[primero]
                px.flat[flat[sel]] = Q[sel, 0]
                py.flat[flat[sel]] = Q[sel, 1]
        D = (px - CX) ** 2 + (py - CY) ** 2
        D[np.isnan(D)] = np.inf
        vecinos = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
        for _ in range(int(max_dist / r) + 2):
            cambio = False
            for di, dj in vecinos:
                # destino [a:b, c:d] recibe de la celda (i - di, j - dj)
                a, b = max(di, 0), n + min(di, 0)
                c, d = max(dj, 0), n + min(dj, 0)
                sx = px[a - di:b - di, c - dj:d - dj]
                sy = py[a - di:b - di, c - dj:d - dj]
                cd = (sx - CX[a:b]) ** 2 + (sy - CY[:, c:d]) ** 2
                mejor = cd < D[a:b, c:d]                   # nan < x es False
                if mejor.any():
                    cambio = True
                    D[a:b, c:d][mejor] = cd[mejor]
                    px[a:b, c:d][mejor] = sx[mejor]
                    py[a:b, c:d][mejor] = sy[mejor]
            if not cambio:
                break
        self.px, self.py = px, py

    def consultar(self, x, y):
        """Distancia al obstaculo mas cercano en (x, y), con tope max_dist.  Escalar o array (cualquier forma)."""
        xa = np.asarray(x, np.float64)
        ya = np.asarray(y, np.float64)
        escalar = xa.ndim == 0
        xf, yf = np.atleast_1d(xa).ravel(), np.atleast_1d(ya).ravel()
        r = np.full(xf.shape, self.max_dist)
        if self.px is not None:
            # la consulta no cae en el centro de su celda: se miran los puntos guardados en la celda y sus 8
            # vecinas (el mas cercano a (x, y) esta casi siempre entre esos 9)
            i0 = np.floor((xf - self.ox) / self.res).astype(np.intp)
            j0 = np.floor((yf - self.oy) / self.res).astype(np.intp)
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    i, j = i0 + di, j0 + dj
                    ok = (i >= 0) & (i < self.n) & (j >= 0) & (j < self.n)
                    qx, qy = self.px[i[ok], j[ok]], self.py[i[ok], j[ok]]
                    dd = np.sqrt((xf[ok] - qx) ** 2 + (yf[ok] - qy) ** 2)
                    dd[np.isnan(dd)] = self.max_dist
                    r[ok] = np.minimum(r[ok], dd)
        return float(r[0]) if escalar else r.reshape(np.shape(xa))
