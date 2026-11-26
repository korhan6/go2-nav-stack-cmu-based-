"""Planificador local para el Go2 en espacios estrechos (sin ROS, sin scipy: solo numpy).

Elige, ~10 veces por segundo, un camino corto (hasta 1.6 m) que el pathFollower de CMU sigue. El cuerpo
se modela con 3 circulos de radio 0.165 m a lo largo del eje (0.70 x 0.33 m) y se mide la HOLGURA real
contra un campo de distancias exacto (campo.py).

30/10 (el perro se paso de la meta y se fue contra una pared). Lo que hace el localPlanner de CMU y esta
version anterior NO hacia, verificado contra el codigo de CMU (pathFollower.cpp / localPlanner.cpp):
  * el camino se CORTA en la meta (pathCropByGoal): el pathFollower frena por la distancia al FINAL del
    camino (slowDwnDisThre) y para a stopDisThre de el. Sin el corte el camino siempre media 1.6 m: nunca
    frenaba y se pasaba de la meta.
  * sin camino libre se publica un camino de UN punto: el pathFollower para (pathSize <= 1 -> velocidad 0
    y sin giro). Sin publicar nada el pathFollower SIGUE el ultimo camino hasta el final (no tiene
    timeout): se iba contra lo que lo habia bloqueado.
  * el camino sale del CENTRO del cuerpo ('vehicle'), no del lidar: /state_estimation es la pose del L1,
    0.3 m adelante (sensorOffsetX). Antes el cuerpo se revisaba 0.3 m adelante de donde esta.
Ademas:
  * caminos en 24 direcciones (como CMU, que tiene 36): si la meta queda al costado o atras, gira en el
    sitio SOLO si el giro cabe (se revisa el barrido del cuerpo), si no busca otra cosa o se queda quieto.
  * cada camino vale hasta donde esta libre (no todo o nada): frente a una puerta sirve el tramo que llega.
  * holgura exigida: 'holgura_min' (5 cm); si ya esta mas apretado que eso (entro a un paso justo), no
    puede acercarse mas de lo que ya esta.
  * sigue la ruta de A* (/go2/ruta) y si ningun camino acerca a la meta se queda QUIETO (no da vueltas).
"""
import math

import numpy as np

from go2_v2.campo import CampoDistancias, sueltos

# ---------------------------------------------------------------------------- cuerpo (Go2 con patas)
R_CIRCULO = 0.165                  # m: radio de cada circulo (= medio ancho)
D_CIRCULO = 0.185                  # m: circulos delantero / trasero a +-0.185 del centro -> 0.70 de largo
CIRC_X = np.array([D_CIRCULO, 0.0, -D_CIRCULO])


def poner_cuerpo(r, d_frente, d_atras):
    """31/10 noche: el cuerpo MEDIDO ('go2v2 calibrar-ancho', huella.py): radio de los circulos (= medio ancho) y
    centros del delantero / trasero. Vale para los PlanLocal que se creen despues (precalculan los caminos)."""
    global R_CIRCULO, D_CIRCULO, CIRC_X
    R_CIRCULO = float(r)
    D_CIRCULO = float(max(d_frente, d_atras))
    CIRC_X = np.array([float(d_frente), 0.0, -float(d_atras)])

# ---------------------------------------------------------------------------- biblioteca de caminos
ROTACIONES = np.radians(np.arange(-165.0, 180.1, 15.0))   # 24 direcciones de salida (0 = adelante)
CURVATURAS = np.array([-3.0, -2.4, -1.8, -1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2, 1.8, 2.4, 3.0])  # radio min 0.33 m
LARGO_MAX = 1.6                                            # m (como CMU con pathScale 0.75: ~1.6 m)
PASO = 0.04                                                # m entre muestras del camino
LARGO_MIN = 0.35                                           # m: un camino mas corto no sirve (salvo la meta)
GIRO_PASO = math.radians(7.5)                              # revision del giro en el sitio
OMNI = 0.48                                                # m: tramo que puede ir de costado (goalCloseDis 0.4)

# pathFollower de CMU con los parametros de go2_v2.launch (para predecir por donde va a pasar DE VERDAD)
PF_MIRA = 0.5            # lookAheadDis: apunta a un punto 0.5 m adelante -> corta las curvas por dentro
PF_GANANCIA = 1.5        # yawRateGain / stopYawRateGain
PF_GIRO_MAX = math.radians(60.0)
PF_ACEL = 2.0            # maxAccel
PF_DIR = 0.4             # dirDiffThre
PF_OMNI = 1.5            # omniDirDiffThre
PF_CERCA = 0.4           # goalCloseDis
PF_PARA = 0.3            # stopDisThre
PF_FRENA = 0.4           # slowDwnDisThre
PRED_DT = 0.05
PRED_T = 1.5             # s que se predicen (se replanifica cada 0.1 s)
TAU_V, TAU_GIRO = 0.15, 0.2   # retardo del perro + suavizado del guardian
N_PRED = 60              # candidatos (los de mejor puntaje) cuya trayectoria se predice
TOL_PRED = 0.01          # m: la prediccion es aproximada

# ---------------------------------------------------------------------------- puntaje
W_RUTA = 1.5        # seguir la ruta de A* (va por el centro: en una L de 75 cm, con 0.6 entraba a la esquina pegado
SIGMA_RUTA = 0.12   # m  al lado de adentro y ya no podia doblar; con 1.5 dobla con 10 cm de holgura)
W_HOLGURA = 0.25    # preferir el centro del pasillo
HOLGURA_COMODA = 0.20
W_GIRO = 0.35       # no girar en el sitio si no hace falta (x |angulo| / pi)
W_CURVA = 0.03
W_SEGUIR = 0.08     # histeresis: el mismo camino que el ciclo anterior
AVANCE_MIN = 0.05   # m: si el mejor camino no acerca a la meta al menos esto -> quieto
AVANCE_FRAC = 0.5   # y lo que acerca tiene que ser >= 50% de lo que camina (rumbo a menos de ~60 grados)


def _biblioteca():
    """Caminos en el marco 'vehicle' (x adelante, centro del cuerpo).
    Devuelve xy (K, S, 2), rumbo (K, S), rot (K,), curv (K,), s (S,) distancia recorrida."""
    s = np.arange(1, int(round(LARGO_MAX / PASO)) + 1) * PASO          # (S,)
    rot, curv = np.meshgrid(ROTACIONES, CURVATURAS, indexing="ij")
    rot, curv = rot.ravel(), curv.ravel()                               # (K,)
    k = curv[:, None]
    ks = k * s[None, :]
    recto = np.abs(k) < 1e-9
    kk = np.where(recto, 1.0, k)
    x = np.where(recto, s[None, :], np.sin(ks) / kk)
    y = np.where(recto, 0.0, (1.0 - np.cos(ks)) / kk)
    c, sn = np.cos(rot)[:, None], np.sin(rot)[:, None]
    xy = np.stack([c * x - sn * y, sn * x + c * y], axis=-1)            # (K, S, 2)
    rumbo = rot[:, None] + ks                                           # (K, S)
    # un arco cerrado no da mas de media vuelta (con radio 0.33 m, 1.6 m serian 1.5 vueltas sobre si mismo)
    dentro = np.abs(ks) <= math.pi + 1e-9
    return xy, rumbo, rot, curv, s, dentro


COD_BAJADA, COD_BORDE = 1.3, 1.4      # codigos de go2_terreno en la intensidad


def obstaculos_de_terreno(pts, cx, cy, altura_obs=0.3, altura_max=0.8, altura_baja=0.18, cerca_bajo=0.8,
                          min_vecinos=3):
    """(n, 4) x y z altura -> (m, 2) obstaculos para el planificador.
      * altura_obs .. altura_max sobre el piso (como CMU);
      * altura_baja .. altura_obs si esta a menos de 'cerca_bajo' m del centro: a los costados el L1 casi no ve
        por encima de su altura (~0.3 m), de una pared al costado llegan sobre todo puntos BAJOS;
      * 1.3 (bajada) y 1.4 (borde) de go2_terreno: un escalon para abajo / un borde (antes se ignoraban: el
        tope 0.8 los dejaba afuera). 1.5 (sin datos) no: como el freno del guardian.
      * 30/10: los puntos medidos tienen que tener compania ('min_vecinos' en 15 x 15 cm, ver campo.sueltos): un
        punto suelto del L1 no es una pared. Los codigos de go2_terreno (bajada, borde) valen siempre."""
    if pts is None or len(pts) == 0:
        return np.zeros((0, 2))
    h = pts[:, 3]
    d2 = (pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2
    k = (h >= altura_obs) & (h <= altura_max)
    k |= (h >= altura_baja) & (h < altura_obs) & (d2 <= cerca_bajo * cerca_bajo)
    cod = (np.abs(h - COD_BAJADA) < 0.02) | (np.abs(h - COD_BORDE) < 0.02)
    medidos = pts[k & ~cod, :2].astype(np.float64)
    if min_vecinos > 1 and len(medidos):
        medidos = medidos[sueltos(medidos, 0.05, min_vecinos)]
    return np.vstack([medidos, pts[cod, :2].astype(np.float64)])


def _envolver_v(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _dist_a_polilinea(p, linea):
    """Distancia de cada punto p (..., 2) a la polilinea (m, 2)."""
    q = np.asarray(linea, np.float64)
    pp = p.reshape(-1, 2)
    if len(q) < 2:
        d = np.hypot(pp[:, 0] - q[0, 0], pp[:, 1] - q[0, 1])
        return d.reshape(p.shape[:-1])
    a, b = q[:-1], q[1:]
    ab = b - a
    L2 = (ab * ab).sum(1) + 1e-12
    ap = pp[:, None, :] - a[None, :, :]                                 # (N, m-1, 2)
    t = np.clip((ap * ab[None]).sum(-1) / L2[None], 0.0, 1.0)
    proy = a[None] + t[..., None] * ab[None]
    d = np.sqrt(((pp[:, None, :] - proy) ** 2).sum(-1)).min(1)
    return d.reshape(p.shape[:-1])


class PlanLocal(object):
    """calcular() -> dict con el camino (marco 'vehicle', ya cortado en la meta) o la orden de parar."""

    def __init__(self, holgura_min=0.05, res_campo=0.04, lado_campo=4.8, sensor_x=0.3, llegada=0.25):
        self.holgura_min = float(holgura_min)
        self.sensor_x = float(sensor_x)
        self.llegada = float(llegada)        # m: con la meta (way_point) mas cerca que esto del centro, quieto
        self.campo = CampoDistancias(res=res_campo, lado=lado_campo)
        self.xy, self.rumbo, self.rot, self.curv, self.s, self.dentro = _biblioteca()
        K, S = self.rumbo.shape
        # los 3 circulos de cada muestra, en 'vehicle': (K, S, 3, 2)
        cr, sr = np.cos(self.rumbo)[..., None], np.sin(self.rumbo)[..., None]
        self.circ = np.stack([self.xy[..., 0:1] + cr * CIRC_X, self.xy[..., 1:2] + sr * CIRC_X], axis=-1)
        # el cuerpo TRASLADADO sin girar (rumbo de ahora) por las primeras muestras: modo omni del pathFollower
        self.n_omni = int(round(OMNI / PASO))
        self.tras = np.stack([self.xy[..., 0:1] + CIRC_X, np.repeat(self.xy[..., 1:2], 3, -1)], axis=-1)
        # el giro en el sitio hasta cada rotacion: circulos delantero y trasero barriendo (por rotacion)
        self.giro_circ = []
        for a in ROTACIONES:
            n = max(1, int(math.ceil(abs(a) / GIRO_PASO)))
            ang = np.linspace(0.0, a, n + 1)
            pts = np.stack([np.cos(ang)[:, None] * CIRC_X[[0, 2]], np.sin(ang)[:, None] * CIRC_X[[0, 2]]], -1)
            self.giro_circ.append(pts.reshape(-1, 2))
        self.ultimo = None                   # indice del camino del ciclo anterior

    # ------------------------------------------------------------------------------------------------
    def predecir(self, idx, n_ok, v0=0.0, w0=0.0, vmax=1.0):
        """Por donde va a pasar el CENTRO del perro siguiendo cada camino 'idx' (cortado en n_ok muestras) con el
        pathFollower de CMU (pathFollower.cpp, commit 43d5f54: punto a seguir lookAheadDis adelante, giro
        proporcional, ir en diagonal hacia ese punto, frenar por la distancia al final). -> (M, T, 3) en 'vehicle'.
        30/10: en un pasillo en L de 65 cm el perro cortaba la esquina 3 cm hacia adentro siguiendo un camino
        que tenia 5 cm de holgura: hay que revisar lo que va a hacer, no el dibujo."""
        P = self.xy[idx]                                                 # (M, S, 2)
        M, S = P.shape[:2]
        ar = np.arange(M)
        ultimo = np.maximum(n_ok[idx] - 1, 0)
        valido = np.arange(S)[None, :] <= ultimo[:, None]
        fin = P[ar, ultimo]
        x = np.zeros(M)
        y = np.zeros(M)
        th = np.zeros(M)
        v = np.full(M, float(v0))                                        # velocidad del pathFollower
        vb = np.zeros((M, 2))
        vb[:, 0] = v0
        w = np.full(M, float(w0))
        pid = np.zeros(M, np.intp)
        T = int(round(PRED_T / PRED_DT))
        out = np.zeros((M, T, 3))
        jj = np.arange(S)[None, :]
        dv = PF_ACEL * PRED_DT
        for t in range(T):
            d = np.hypot(P[..., 0] - x[:, None], P[..., 1] - y[:, None])
            cand = (jj >= pid[:, None]) & (d >= PF_MIRA) & valido
            pid = np.where(cand.any(1), cand.argmax(1), ultimo)
            dx, dy = P[ar, pid, 0] - x, P[ar, pid, 1] - y
            dis = np.hypot(dx, dy)
            dif = _envolver_v(th - np.arctan2(dy, dx))
            fin_d = np.hypot(fin[:, 0] - x, fin[:, 1] - y)
            yr = np.clip(-PF_GANANCIA * dif, -PF_GIRO_MAX, PF_GIRO_MAX)
            yr = np.where(dis < PF_PARA, 0.0, yr)
            js = vmax * np.minimum(fin_d / PF_FRENA, 1.0)
            anda = ((np.abs(dif) < PF_DIR) | ((dis < PF_CERCA) & (np.abs(dif) < PF_OMNI))) & (dis > PF_PARA)
            v = np.where(anda, np.where(v < js, np.minimum(v + dv, js), np.maximum(v - dv, js)),
                         np.where(v > 0, np.maximum(v - dv, 0.0), np.minimum(v + dv, 0.0)))
            orden = np.stack([np.cos(dif) * v, -np.sin(dif) * v], -1)
            vb += (orden - vb) * min(1.0, PRED_DT / TAU_V)
            w += (yr - w) * min(1.0, PRED_DT / TAU_GIRO)
            c, s = np.cos(th), np.sin(th)
            x = x + (c * vb[:, 0] - s * vb[:, 1]) * PRED_DT
            y = y + (s * vb[:, 0] + c * vb[:, 1]) * PRED_DT
            th = th + w * PRED_DT
            out[:, t, 0], out[:, t, 1], out[:, t, 2] = x, y, th
        return out

    def calcular(self, x, y, yaw, obs_xy, wp_x, wp_y, ruta_xy=None, v0=0.0, w0=0.0, vmax=1.0):
        """x, y, yaw: pose del L1 (/state_estimation, mapa). obs_xy: (n, 2) obstaculos (mapa).
        wp_x, wp_y: way_point (mapa). ruta_xy: (m, 2) ruta de A* o None.
        v0, w0: velocidad de avance (m/s) y giro (rad/s) de ahora; vmax: maxSpeed del pathFollower."""
        c, s = math.cos(yaw), math.sin(yaw)
        cx, cy = x - self.sensor_x * c, y - self.sensor_x * s           # centro del cuerpo
        self.campo.calcular(obs_xy, cx, cy, max_dist=R_CIRCULO + HOLGURA_COMODA + 0.1)
        res = {"camino": np.zeros((1, 3)), "holgura": 0.0, "valido": False, "motivo": "", "largo": 0.0,
               "giro": 0.0, "puede_girar": False, "dist_meta": None}

        def a_mapa(p):
            return np.stack([cx + c * p[..., 0] - s * p[..., 1], cy + s * p[..., 0] + c * p[..., 1]], -1)

        # holgura donde esta parado ahora (con el rumbo actual)
        h0 = float(self.campo.consultar(*a_mapa(np.c_[CIRC_X, np.zeros(3)]).T).min()) - R_CIRCULO
        # si ya esta mas apretado que holgura_min (entro a un paso justo) puede seguir, sin acercarse mas
        req = min(self.holgura_min, h0 - 0.01)
        res["holgura"] = h0

        # la meta en 'vehicle'
        dx, dy = wp_x - cx, wp_y - cy
        gx, gy = c * dx + s * dy, -s * dx + c * dy
        dmeta = math.hypot(gx, gy)
        res["dist_meta"] = dmeta
        if dmeta < self.llegada:
            res["motivo"] = "en_meta"
            return res

        # giro en el sitio hasta cada rotacion: cabe?
        hg = np.array([self.campo.consultar(*a_mapa(g).T).min() for g in self.giro_circ]) - R_CIRCULO
        rot_ok = hg >= req
        rot_ok[np.abs(ROTACIONES) < 1e-6] = True
        res["puede_girar"] = bool(rot_ok.all())

        # holgura de cada muestra de cada camino: (K, S)
        pc = a_mapa(self.circ)                                           # (K, S, 3, 2)
        hol = self.campo.consultar(pc[..., 0], pc[..., 1]).min(-1) - R_CIRCULO
        K, S = hol.shape
        malo = (hol < req) | ~self.dentro
        primero_malo = np.where(malo.any(1), malo.argmax(1), S)          # muestras libres seguidas
        # corte en la meta (como CMU: en la primera muestra que queda mas lejos del centro que la meta)
        r_muestra = np.hypot(self.xy[..., 0], self.xy[..., 1])          # (K, S)
        pasa = r_muestra > dmeta + 1e-9
        hasta_meta = np.where(pasa.any(1), pasa.argmax(1), S)
        n_ok = np.minimum(primero_malo, hasta_meta)
        # el pathFollower de CMU, con el punto a seguir a menos de goalCloseDis (0.4 m) y a menos de 86 grados,
        # camina en diagonal SIN girar primero (omni). Pasa cuando el camino es corto (< lookAheadDis 0.5 m):
        # ahi tambien tiene que caber el cuerpo trasladado con el rumbo de ahora.
        corto = n_ok * PASO < OMNI
        if corto.any():
            pt = a_mapa(self.tras[:, :self.n_omni])                      # (K, n_omni, 3, 2)
            malo_t = (self.campo.consultar(pt[..., 0], pt[..., 1]).min(-1) - R_CIRCULO) < req
            pm_t = np.where(malo_t.any(1), malo_t.argmax(1), self.n_omni)
            n_ok = np.where(corto, np.minimum(n_ok, pm_t), n_ok)
        rot_k = np.repeat(rot_ok, len(CURVATURAS))
        n_ok[~rot_k] = 0
        largo = n_ok * PASO
        llega = (n_ok == hasta_meta) & (hasta_meta >= 2)                # el camino libre llega a la meta
        sirve = (n_ok >= 2) & ((largo >= LARGO_MIN) | llega)
        if not sirve.any():
            res["motivo"] = "bloqueado"
            self.ultimo = None
            return res

        # puntaje
        idx_fin = np.clip(n_ok - 1, 0, S - 1)
        fin = self.xy[np.arange(K), idx_fin]                             # (K, 2)
        avance = dmeta - np.hypot(gx - fin[:, 0], gy - fin[:, 1])        # m que se acerca a la meta
        puntaje = avance.copy()
        if ruta_xy is not None and len(ruta_xy) >= 2:
            # desvio medio de la ruta en 4 puntos del tramo libre
            fr = np.array([0.25, 0.5, 0.75, 1.0])
            ii = np.clip((idx_fin[:, None] * fr[None, :]).astype(int), 0, S - 1)
            pts = self.xy[np.arange(K)[:, None], ii]                    # (K, 4, 2)
            desvio = _dist_a_polilinea(a_mapa(pts), ruta_xy).mean(1)
            puntaje += W_RUTA * np.exp(-(desvio / SIGMA_RUTA) ** 2) * np.minimum(largo, 1.0)
        # holgura minima del tramo libre
        hmin = np.where(np.arange(S)[None, :] < n_ok[:, None], hol, np.inf).min(1)
        puntaje += W_HOLGURA * np.clip(hmin / HOLGURA_COMODA, 0.0, 1.0)
        puntaje -= W_GIRO * np.abs(self.rot) / math.pi + W_CURVA * np.abs(self.curv)
        if self.ultimo is not None:
            puntaje[self.ultimo] += W_SEGUIR
        # que de verdad acerque: al menos la mitad de lo que camina (o que llegue a la meta). Si no, con la meta
        # detras de una pared se arrastraria de costado contra ella para ganar unos centimetros
        puntaje[~(llega | (avance >= AVANCE_FRAC * largo))] = -np.inf
        puntaje[~sirve] = -np.inf
        # lo que el perro va a hacer DE VERDAD con cada camino (los N_PRED mejores): solo vale si esa
        # trayectoria tambien deja la holgura. Los que no se predijeron no se usan.
        hpred = np.full(K, np.inf)
        validos = np.flatnonzero(np.isfinite(puntaje))
        if len(validos):
            orden = validos[np.argsort(-puntaje[validos])][:N_PRED]
            pred = self.predecir(orden, n_ok, v0, w0, vmax)               # (M, T, 3)
            cp, sp = np.cos(pred[..., 2])[..., None], np.sin(pred[..., 2])[..., None]
            circ = a_mapa(np.stack([pred[..., 0:1] + cp * CIRC_X, pred[..., 1:2] + sp * CIRC_X], -1))
            hp = (self.campo.consultar(circ[..., 0], circ[..., 1]).min(-1) - R_CIRCULO).min(1)
            hpred[orden] = hp
            puntaje[orden[hp < req - TOL_PRED]] = -np.inf
            puntaje[np.setdiff1d(validos, orden)] = -np.inf
        k = int(np.argmax(puntaje))
        if not np.isfinite(puntaje[k]) or avance[k] < min(AVANCE_MIN, 0.5 * dmeta):
            res["motivo"] = "sin_avance"            # nada acerca a la meta: quieto (no dar vueltas)
            self.ultimo = None
            return res
        self.ultimo = k
        n = int(n_ok[k])
        camino = np.c_[self.xy[k, :n], self.rumbo[k, :n]]
        # holgura para el guardian: la del primer 0.8 m del camino elegido (o la de ahora si es menor)
        cerca = min(n, int(0.8 / PASO))
        res.update(camino=camino, valido=True, motivo="ok", largo=n * PASO,
                   giro=float(math.degrees(self.rot[k])),
                   holgura=float(min(h0, hol[k, :max(cerca, 1)].min(), hpred[k])))
        return res
