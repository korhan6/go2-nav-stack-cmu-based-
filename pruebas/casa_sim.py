"""Una CASA simulada para probar la localizacion y la calibracion sin el perro (sin ROS: solo numpy).

  * paredes (segmentos verticales con alto), muebles (cajas con alto), piso y techo;
  * mapa() = la nube que guardaria go2_mapa (voxeles de 5 cm, marco del mapa: el L1 arranco en z = 0, piso en -ALTO);
  * barrido(x, y, yaw) = lo que ve el L1 desde esa pose en el marco 'body' de go2_sensores (x adelante, z arriba,
    origen en el L1 a ALTO m del piso), ralo y con ruido como el L1.
"""
import math

import numpy as np

ALTO = 0.32          # m: el L1 ('body') sobre el piso con el perro parado
TECHO = 2.4


def _seg(x0, y0, x1, y1, z0=0.0, z1=TECHO):
    return (x0, y0, x1, y1, z0, z1)


def _caja(x0, y0, x1, y1, alto):
    return [_seg(x0, y0, x1, y0, 0, alto), _seg(x1, y0, x1, y1, 0, alto), _seg(x1, y1, x0, y1, 0, alto),
            _seg(x0, y1, x0, y0, 0, alto)]


def casa():
    """9 x 7 m: sala-comedor, cocina, dos piezas, puertas de 0.9-1 m, muebles."""
    S = [_seg(0, 0, 9, 0), _seg(9, 0, 9, 7), _seg(9, 7, 0, 7), _seg(0, 7, 0, 0),
         _seg(5, 0, 5, 3), _seg(5, 4, 5, 7),                    # pared con puerta (y 3..4)
         _seg(0, 4.5, 2.5, 4.5), _seg(3.4, 4.5, 5, 4.5),        # pared con puerta (x 2.5..3.4)
         _seg(5, 3.6, 7.2, 3.6), _seg(8.1, 3.6, 9, 3.6)]        # pasillo / pieza
    S += _caja(6.5, 0.4, 8.6, 1.3, 0.8)                         # sillon
    S += _caja(1.0, 1.0, 1.06, 1.06, 0.75) + _caja(2.0, 1.0, 2.06, 1.06, 0.75)   # patas de la mesa
    S += _caja(1.0, 2.0, 1.06, 2.06, 0.75) + _caja(2.0, 2.0, 2.06, 2.06, 0.75)
    S += _caja(0.0, 5.0, 0.6, 7.0, 0.9)                         # mesada de la cocina
    S += _caja(3.9, 1.6, 4.2, 1.9, 2.4)                         # columna
    S += _caja(7.6, 5.2, 8.9, 6.9, 0.6)                         # cama
    S += _caja(5.1, 6.4, 6.3, 6.95, 1.9)                        # ropero
    return np.array(S, np.float64)


def sala_vacia():
    """Una pieza rectangular VACIA (simetrica: desde el centro no se sabe para que lado mira)."""
    return np.array([_seg(0, 0, 5, 0), _seg(5, 0, 5, 4), _seg(5, 4, 0, 4), _seg(0, 4, 0, 0)], np.float64)


def mapa(S, rng, paso=0.02, voxel=0.05, limite=None):
    """La nube del mapa (marco del mapa: piso en z = -ALTO) en voxeles de 'voxel' m."""
    pts = []
    for x0, y0, x1, y1, z0, z1 in S:
        L = math.hypot(x1 - x0, y1 - y0)
        n = max(2, int(L / paso))
        t = np.linspace(0, 1, n)
        zs = np.arange(z0, z1, paso)
        T, Z = np.meshgrid(t, zs)
        pts.append(np.c_[x0 + T.ravel() * (x1 - x0), y0 + T.ravel() * (y1 - y0), Z.ravel()])
        if z1 < TECHO - 0.01:   # tapa de un mueble
            pass
    lo = S[:, [0, 1]].min(0) if limite is None else limite[0]
    hi = S[:, [2, 3]].max(0) if limite is None else limite[1]
    xs, ys = np.meshgrid(np.arange(lo[0], hi[0], 0.05), np.arange(lo[1], hi[1], 0.05))
    pts.append(np.c_[xs.ravel(), ys.ravel(), np.zeros(xs.size)])            # piso
    P = np.vstack(pts) + rng.normal(0, 0.01, (sum(len(p) for p in pts), 3))
    v = np.floor(P / voxel).astype(np.int64)
    _, idx = np.unique(v, axis=0, return_index=True)
    P = P[idx]
    P[:, 2] -= ALTO
    return P


def barrido(S, x, y, yaw, rng, ruido=0.02, densidad=0.35, raros=0.03, persona=None, roll=0.0, pitch=0.0, sesgo=0.0):
    """Lo que ve el L1 en el marco 'body' (sin nivelar si roll/pitch != 0: el cuerpo inclinado). sesgo: m que el L1
    suma a cada distancia (error de rango)."""
    az = np.radians(np.arange(0, 360, 0.5))
    el = np.radians(np.arange(-40, 50, 2.5))
    A, E = np.meshgrid(az, el)
    A, E = A.ravel(), E.ravel()
    d = np.c_[np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)]    # en el cuerpo nivelado
    # direccion en el mundo (rumbo)
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]
    rango = np.full(len(d), np.inf)
    segs = list(S)
    if persona is not None:     # un cilindro (como 4 caras) de 0.4 m, 1.7 m de alto
        px, py = persona
        segs += _caja(px - 0.2, py - 0.2, px + 0.2, py + 0.2, 1.7)
    for x0, y0, x1, y1, z0, z1 in segs:
        ex, ey = x1 - x0, y1 - y0
        den = dx * ey - dy * ex
        ok = np.abs(den) > 1e-9
        den = np.where(ok, den, 1.0)
        t = ((x0 - x) * ey - (y0 - y) * ex) / den           # distancia horizontal (proyectada) al plano
        u = ((x0 - x) * dy - (y0 - y) * dx) / den
        hit = ok & (t > 0.05) & (u >= 0) & (u <= 1)
        r = np.where(hit, t, np.inf)                           # (dx, dy) es la parte horizontal de d: t = rango 3D
        zz = ALTO + np.where(hit, r, 0.0) * d[:, 2]
        hit &= (zz >= z0) & (zz <= z1)
        rango = np.where(hit & (r < rango), r, rango)
    piso = np.where(d[:, 2] < -1e-6, ALTO / np.maximum(-d[:, 2], 1e-9), np.inf)
    techo = np.where(d[:, 2] > 1e-6, (TECHO - ALTO) / np.maximum(d[:, 2], 1e-9), np.inf)
    rango = np.minimum(rango, np.minimum(piso, techo))
    ok = np.isfinite(rango) & (rango < 25) & (rango > 0.3) & (rng.random(len(d)) < densidad)
    p = d[ok] * (rango[ok] + sesgo + rng.normal(0, ruido, ok.sum()))[:, None]
    p[:, 2] -= 0.0
    n_raros = int(raros * len(p))
    if n_raros:
        p = np.vstack([p, rng.uniform([-3, -3, -0.3], [3, 3, 1.5], (n_raros, 3))])
    if roll or pitch:
        # el cuerpo inclinado: lo que se mide en sus ejes = R^T p
        cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
        Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        p = p @ (Ry @ Rx)
    return p
