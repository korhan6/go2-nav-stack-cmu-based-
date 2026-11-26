"""18/11 PERFIL DE VELOCIDAD (Korhan: "que dependiendo de la distancia suba la velocidad gradualmente para llegar rapido, y si
se le cruza algo que lo esquive en diagonal rapido"). Logica pura (sin ROS): la usa go2_planlocal cada ciclo (10 Hz) y publica
el tope en /go2/v_tope; go2_guardian lo aplica (y si deja de llegar, vuelve solo al tope de siempre, vx_max de guardian.yaml).

El tope de cada ciclo es el MENOR de:
  * vel_max (launch, 0.8 m/s): lo mas rapido, solo en recta libre y lejos de la meta;
  * LLEGADA: v = sqrt(v_llegada^2 + 2 a_meta (d - d_llegada)), con d = lo que FALTA por la ruta de A* (no el way_point):
    lejos va rapido, cerca baja de a poco (sin frenazo) hasta lo de siempre;
  * FRENADO ANTE ALGO: v = sqrt(2 a_freno (d_libre - margen)), con d_libre = metros libres hacia donde va (el camino elegido y
    un pasillo recto de 3 m del ancho del cuerpo): con algo adelante frena con tiempo, aunque nada lo haya parado todavia;
  * CURVA: v <= giro_max / curvatura (en una curva cerrada no puede ir rapido: el giro esta topado a 35 grados/s);
  * MODO del planlocal: esquivando en diagonal (omni) hasta v_esquiva (0.6); en pasillo / puerta / pegado / paso angosto /
    girando en el sitio: v_base (0.4, lo de siempre, probado);
  * ESCALON: si el terreno marca una BAJADA o un BORDE (codigos 1.3 / 1.4 de go2_terreno) a menos de d_escalon m: v_base.
    (09/11: a 1.0 m/s se fue de frente por un escalon. Por eso el tope de siempre era 0.4.)
SUBE de a poco (a_sube m/s^2, gradual) y BAJA de una (frenar lo hace el guardian con su dec_lin). Si el planlocal no tiene
camino (bloqueado, en la meta, sin pose...) vuelve a v_base: al arrancar otra vez, sube de nuevo desde ahi.
"""
import math

import numpy as np

COD_BAJADA, COD_BORDE = 1.3, 1.4

# modos de planlocal.calcular() que van como antes (v_base): pasillo / puerta, pegado a algo, no puede girar, recien salio
# de un pasillo, de costado no habia camino, paso justo
MODOS_LENTOS = ("pasillo", "cerca", "no_gira", "espera", "sin_camino_omni", "angosto")


def largo_restante(ruta, p):
    """Metros que faltan por la polilinea 'ruta' (m, 2) desde su punto mas cercano a p."""
    q = np.asarray(ruta, np.float64)
    if len(q) < 2:
        return float(np.hypot(*(q[0] - p))) if len(q) else 0.0
    a, b = q[:-1], q[1:]
    ab = b - a
    L = np.hypot(ab[:, 0], ab[:, 1])
    t = np.clip(((p - a) * ab).sum(1) / (L * L + 1e-12), 0.0, 1.0)
    proy = a + t[:, None] * ab
    d = np.hypot(proy[:, 0] - p[0], proy[:, 1] - p[1])
    i = int(np.argmin(d))
    return float(d[i] + (1.0 - t[i]) * L[i] + L[i + 1:].sum())


def _dist_a_ruta(ruta, p):
    q = np.asarray(ruta, np.float64)
    p = np.asarray(p, np.float64)
    a, b = q[:-1], q[1:]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / ((ab * ab).sum(1) + 1e-12), 0.0, 1.0)
    proy = a + t[:, None] * ab
    return float(np.hypot(proy[:, 0] - p[0], proy[:, 1] - p[1]).min())


def libre_adelante(obs_xy, cx, cy, ang, medio_ancho, d_frente, alcance=3.0):
    """Metros libres desde la NARIZ en la direccion 'ang' (rad, mapa): el primer obstaculo dentro de un pasillo recto del
    ancho del cuerpo. alcance si no hay nada."""
    if obs_xy is None or len(obs_xy) == 0:
        return alcance
    c, s = math.cos(ang), math.sin(ang)
    dx, dy = obs_xy[:, 0] - cx, obs_xy[:, 1] - cy
    u, v = c * dx + s * dy, -s * dx + c * dy
    k = (u > 0.0) & (np.abs(v) < medio_ancho) & (u < d_frente + alcance)
    if not k.any():
        return alcance
    return float(max(0.0, u[k].min() - d_frente))


def visto_adelante(terreno, cx, cy, ang, medio_ancho, d_frente, alcance=6.0, paso=0.3, min_pts=2):
    """18/11 (rapido): metros adelante (desde la nariz, pasillo del ancho del cuerpo) que el terreno de verdad VIO: hasta el
    primer tramo de 'paso' m sin puntos medidos (piso u otra cosa) o con el codigo 1.5 (sin datos). Lo que no se vio no esta
    libre: a 2 m/s se recorre en un segundo."""
    if terreno is None or len(terreno) == 0:
        return 0.0
    c, s = math.cos(ang), math.sin(ang)
    dx, dy = terreno[:, 0] - cx, terreno[:, 1] - cy
    u, v = c * dx + s * dy, -s * dx + c * dy
    u = u - d_frente
    k = (u >= 0.0) & (u < alcance) & (np.abs(v) < medio_ancho)
    sin = k & (np.abs(terreno[:, 3] - 1.5) < 0.02)
    n = int(math.ceil(alcance / paso))
    cnt = np.bincount(np.floor(u[k & ~sin] / paso).astype(np.int64), minlength=n)[:n]
    malos = np.flatnonzero(cnt < min_pts)
    if sin.any():
        malos = np.union1d(malos, np.unique(np.floor(u[sin] / paso).astype(np.int64)))
    return alcance if len(malos) == 0 else float(malos[0] * paso)


def escalon_cerca(terreno, cx, cy, d_max, ang=None, medio_ancho=0.6):
    """Distancia (m) del centro a la bajada / borde mas cercano del terreno (codigos de go2_terreno), o None.
    19/11 (Korhan: "hay escaleras de subida, pero no se cruzo con su ruta"): con 'ang' (rumbo de hacia donde va, rad) solo
    cuenta lo que esta ADELANTE en esa direccion, en una franja de +-medio_ancho m (el cuerpo + ~0.4 m de cada lado). Una
    escalera al costado o atras ya no lo frena."""
    if terreno is None or len(terreno) == 0:
        return None
    h = terreno[:, 3]
    k = (np.abs(h - COD_BAJADA) < 0.02) | (np.abs(h - COD_BORDE) < 0.02)
    if not k.any():
        return None
    dx, dy = terreno[k, 0] - cx, terreno[k, 1] - cy
    if ang is not None:
        c, s = math.cos(ang), math.sin(ang)
        u, v = c * dx + s * dy, -s * dx + c * dy
        f = (u > -0.1) & (np.abs(v) < medio_ancho)
        if not f.any():
            return None
        dx, dy = dx[f], dy[f]
    dm = float(np.hypot(dx, dy).min())
    return dm if dm <= d_max else None


class Perfil(object):
    def __init__(self, vel_max=0.8, v_base=0.4, v_esquiva=0.6, a_sube=0.25, a_meta=0.15, a_freno=0.8,
                 margen_freno=0.35, v_llegada=0.25, d_llegada=0.4, giro_max=math.radians(35.0), d_escalon=2.5,
                 alcance=6.0, exigir_visto=True):
        # 18/11 (rapido, hasta el limite del perro): alcance = m que mira adelante; con exigir_visto lo que el terreno no vio
        # cuenta como ocupado. Con a_freno 0.8: 2.5 m/s pide ~4.3 m libres y vistos adelante
        self.vel_max = float(vel_max)
        self.v_base = float(min(v_base, vel_max))
        self.v_esquiva = float(min(max(v_esquiva, self.v_base), vel_max))
        self.a_sube, self.a_meta, self.a_freno = float(a_sube), float(a_meta), float(a_freno)
        self.margen_freno = float(margen_freno)
        self.v_llegada, self.d_llegada = float(v_llegada), float(d_llegada)
        self.giro_max = float(giro_max)
        self.d_escalon = float(d_escalon)
        self.alcance = float(alcance)
        self.exigir_visto = bool(exigir_visto)
        self.v = self.v_base           # el tope publicado (con la rampa)
        self.t = None
        self.motivo = "base"

    def reiniciar(self):
        self.v = self.v_base
        self.t = None
        self.motivo = "base"

    def calcular(self, t, valido, modo="normal", d_meta=None, d_libre=None, curv=0.0, giro=0.0, escalon=None):
        """t (s); valido: el planlocal tiene camino; modo: res['modo']; d_meta: m que faltan (por la ruta); d_libre: m libres
        hacia donde va; curv: 1/m del camino elegido; giro: grados de salida del camino (giro en el sitio); escalon: m a la
        bajada / borde mas cercano o None. -> (tope m/s, motivo)."""
        if not valido:
            self.reiniciar()
            return self.v, "sin_camino"
        topes = [(self.vel_max, "libre")]
        if d_meta is not None:
            d = max(0.0, d_meta - self.d_llegada)
            # suave los ultimos metros (a_meta) y, lejos, frenando como ante algo (a_freno): si no, a 2.5 m/s haria falta
            # empezar a frenar 20 m antes. Los dos se juntan a ~1.5-2 m de la meta, a ~0.7 m/s
            v_ll = max(math.sqrt(self.v_llegada ** 2 + 2.0 * self.a_meta * d),
                       math.sqrt(2.0 * self.a_freno * max(0.0, d - 1.5)))
            topes.append((v_ll, "llegando"))
        if d_libre is not None:
            d = max(0.0, d_libre - self.margen_freno)
            topes.append((max(self.v_llegada, math.sqrt(2.0 * self.a_freno * d)), "algo_adelante"))
        if abs(curv) > 1e-3:
            topes.append((max(self.v_base, self.giro_max / abs(curv)), "curva"))
        if modo == "omni" and abs(giro) > 15.0:
            topes.append((self.v_esquiva, "esquivando"))
        if modo in MODOS_LENTOS:
            topes.append((self.v_base, modo))
        if modo != "omni" and abs(giro) > 30.0:
            topes.append((self.v_base, "girando"))       # el pathFollower de siempre gira en el sitio / dobla fuerte
        if escalon is not None:
            topes.append((self.v_base, "escalon"))
        obj, motivo = min(topes, key=lambda z: z[0])
        obj = max(obj, min(self.v_llegada, self.v_base))
        dt = 0.1 if self.t is None else max(0.0, min(0.5, t - self.t))
        self.t = t
        if obj > self.v:
            # 18/11: sube a a_sube hasta 1 m/s y al doble por encima (0.4 -> 2.5 m/s en ~6 s, no en 8.4)
            a = self.a_sube if self.v < 1.0 else 2.0 * self.a_sube
            self.v = min(obj, self.v + a * dt)
            if self.v < obj - 1e-6:
                motivo = "subiendo"
        else:
            self.v = obj                                  # bajar: de una (el guardian frena suave con dec_lin)
        self.motivo = motivo
        return self.v, motivo


def del_plan(perfil, t, r, obs, terreno, ruta, wp, cx, cy, yaw, medio_ancho, d_frente, largo_max):
    """El tope de este ciclo a partir del resultado de PlanLocal.calcular() (lo usan go2_planlocal y las pruebas).
    r: dict del planlocal; obs: (n, 2) obstaculos; terreno: (n, 4) (codigos); ruta: (m, 2) o None; wp: (x, y) way_point;
    cx, cy, yaw: centro del cuerpo y rumbo; medio_ancho / d_frente: del cuerpo (circulos); largo_max: biblioteca."""
    d_meta = r.get("dist_meta")
    if ruta is not None and len(ruta) >= 2 and d_meta is not None:
        # el way_point de go2_metas va 1-2 m adelante SOBRE la ruta de A*, que llega a la meta final: lo que falta de
        # verdad es lo que queda de la ruta (si el way_point no esta sobre la ruta, la ruta es de otra cosa: no se usa)
        if largo_restante(ruta, np.asarray(wp, np.float64)) < largo_restante(ruta, np.array([cx, cy])) and \
                _dist_a_ruta(ruta, wp) < 0.5:
            d_meta = max(d_meta, largo_restante(ruta, np.array([cx, cy])))
    d_libre = None
    ang = None
    if r.get("valido"):
        cam = r["camino"]
        k = min(len(cam) - 1, 4)           # direccion de salida del camino (~0.2 m adelante)
        ang = yaw + math.atan2(cam[k, 1], cam[k, 0]) if k > 0 else yaw
        d_libre = libre_adelante(obs, cx, cy, ang, medio_ancho, d_frente, perfil.alcance)
        if perfil.exigir_visto:
            d_libre = min(d_libre, visto_adelante(terreno, cx, cy, ang, medio_ancho, d_frente, perfil.alcance))
        lc = r.get("libre_camino")
        if lc is not None and lc < largo_max - 1e-6:
            d_libre = min(d_libre, lc)
    esc = escalon_cerca(terreno, cx, cy, perfil.d_escalon, ang)   # 19/11: solo adelante, hacia donde va
    return perfil.calcular(t, bool(r.get("valido")), r.get("modo", "normal"), d_meta, d_libre,
                           r.get("curv", 0.0), r.get("desvio", 0.0), esc)
