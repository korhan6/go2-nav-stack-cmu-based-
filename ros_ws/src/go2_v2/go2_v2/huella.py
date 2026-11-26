"""HUELLA del perro: cuanto ocupa DE VERDAD, medido tocando cosas ('go2v2 calibrar-ancho'). Sin ROS: se prueba
sola (pruebas/prueba_huella.py).

31/10 noche (Korhan): "lo mande del punto A al B por una puerta y se fue a buscar una punta, un lugar que no habia
mapeado, porque penso que no cabia por esa puerta donde cabia perfectamente". Cada parte decidia con su propio
tamano del perro escrito a mano: la ruta (A*) con 0.25 m de 'radio', el planificador local con 3 circulos de 0.165,
el freno del guardian con 0.70 x 0.36. Ninguno medido en ESTE perro con ESTE lidar.

Como se mide (calibrar_huella_nodo.py; 31/10 20:53: con CINTA, ver ese archivo; lo de abajo era el metodo de tocar, que no
sirvio: el L1 no ve a menos de 0.3 m y empujando la pared el SLAM se corre): el perro avanza despacio hacia una pared o el
marco de una puerta; cuando TOCA, aprietas ESPACIO. En ese instante, donde esta lo que toco respecto del CENTRO del cuerpo, segun el
lidar = cuanto ocupa el perro hacia ese lado. El L1 no ve a menos de 0.3 m (la zona ciega de FAST-LIO): lo que toca la
nariz se vio ANTES, mas lejos, y queda en el marco del mapa (BufferPuntos); se lleva al cuerpo con la pose de ahora.
Como se mide con el mismo lidar y el mismo SLAM que usan los planificadores, su error (2-3 cm) queda adentro.
Modo PUERTA: lo pasas por la puerta mas angosta por la que cabe; el paso mas angosto que vio el lidar con el cuerpo
adentro = 'puerta_min': la ruta tiene que aceptar pasos de ese ancho.

Resultado en ~/.go2_v2/huella.yaml (medio_ancho, frente, atras, puerta_min). Lo leen solos (al lanzar y cada 3 s):
go2_metas (radio de la ruta A*), go2_planlocal (los 3 circulos) y go2_guardian (el freno de cercania).
usar_huella:=false en cada nodo = los valores de antes.
"""
import datetime
import math
import os

import numpy as np

RUTA = os.path.expanduser("~/.go2_v2/huella.yaml")
# lo de antes (sin calibrar): 3 circulos de 0.165 con centros a +-0.185 -> 0.70 x 0.33
POR_DEFECTO = {"medio_ancho": 0.165, "frente": 0.35, "atras": 0.35}
# lo creible para un Go2 (fuera de esto la medida esta mal: no toco, o el lidar vio otra cosa)
LIMITES = {"adelante": (0.28, 0.60), "atras": (0.25, 0.60), "izquierda": (0.13, 0.32), "derecha": (0.13, 0.32)}
LADOS = ("adelante", "izquierda", "derecha", "atras")
# m: lo que la ruta (A*) le suma al medio ancho. El A* va por centros de celda de 10 cm y mide contra la caja de lo
# solido de cada celda (ruta.Grilla.caja): solo, ya pide ~5 cm de mas por lado (simulado: pasa pasos de ~2 radio + 10
# cm). Con medio ancho + 2 cm queda como el planificador local (2 x (medio + 5 cm de holgura))
MARGEN_RUTA = 0.02
# m sobre el piso: la franja del cuerpo. 31/10 20:28: desde 0.06 entraban puntos del PISO (6-9 cm: ruido + mapa un poco
# inclinado) a los costados de las patas: 'cerca izq 18 der 13' sin nada al lado. 20:34: con 0.12 seguian entrando
# ('ade 9 izq 7 der 6', 'atras 12 cm no es creible'): piso visto unos segundos antes con la pose corrida unos cm en
# altura. Ahora la altura se mide sobre el PISO AJUSTADO alrededor (al_cuerpo), desde 0.15, y nada DENTRO del cuerpo
# cuenta (el perro esta ahi: no puede haber nada solido)
ALTO = (0.15, 0.60)
# m: mas cerca es el propio cuerpo (Go2: 0.70 x 0.31; 20:44 'der 14' y 'adelante 23' eran el SLAM corrido, no algo real)
DENTRO = {"adelante": 0.28, "atras": 0.25, "izquierda": 0.13, "derecha": 0.13}


# --------------------------------------------------------------------------------------------- puntos
class BufferPuntos(object):
    """Puntos del lidar (marco del mapa) de los ultimos 'ventana' s, en voxeles de 'voxel' m y a menos de 'radio' m
    del perro. Lo que toca la nariz el L1 lo vio antes (no ve a menos de 0.3 m)."""

    def __init__(self, ventana=5.0, voxel=0.02, radio=2.0):
        self.ventana = float(ventana)
        self.voxel = float(voxel)
        self.radio = float(radio)
        self.trozos = []              # [(t, (n, 3))]

    def agregar(self, t, xyz, centro_xy):
        p = np.asarray(xyz, np.float64).reshape(-1, 3)
        p = p[np.hypot(p[:, 0] - centro_xy[0], p[:, 1] - centro_xy[1]) < self.radio]
        if len(p):
            _, i = np.unique(np.floor(p / self.voxel).astype(np.int64), axis=0, return_index=True)
            self.trozos.append((float(t), p[i]))
        self.trozos = [(tt, q) for tt, q in self.trozos if t - tt <= self.ventana]

    def puntos(self, t=None, desde_s=None):
        """Todo lo de la ventana (o lo de los ultimos 'desde_s' s)."""
        tr = self.trozos
        if desde_s is not None and t is not None:
            tr = [(tt, q) for tt, q in tr if t - tt <= desde_s]
        if not tr:
            return np.zeros((0, 3))
        return np.vstack([q for _, q in tr])

    def borrar(self):
        self.trozos = []


def al_cuerpo(xyz, pos_l1, R_l1, sensor_x=0.3, alto_l1=0.32, piso=True):
    """Puntos del mapa -> marco del CENTRO del cuerpo: x adelante, y izquierda, z = altura sobre el piso.
    pos_l1, R_l1: la pose del L1 (/state_estimation: el centro esta sensor_x detras); alto_l1: del piso al L1.
    piso: la altura sobre el PLANO DEL PISO ajustado con los puntos de alrededor (0.3-2 m), no sobre z = -alto_l1: si la pose
    esta corrida o inclinada unos cm, el piso visto hace un rato no queda 'encima' del piso de ahora."""
    p = (np.asarray(xyz, np.float64).reshape(-1, 3) - np.asarray(pos_l1, np.float64)) @ np.asarray(R_l1, np.float64)
    p[:, 0] += sensor_x
    p[:, 2] += alto_l1
    if piso and len(p) > 50:
        a = ajustar_piso(p)
        if a is not None:
            p[:, 2] -= a[0] + a[1] * p[:, 0] + a[2] * p[:, 1]
    return p


def ajustar_piso(p):
    """Plano z = a + b x + c y del piso alrededor del perro (puntos a 0.3-2 m con z en -0.3..0.3), robusto (3 pasadas
    quedandose con los que estan a < 3 cm). None si hay pocos puntos o sale empinado (> 10 grados)."""
    r = np.hypot(p[:, 0], p[:, 1])
    q = p[(r > 0.3) & (r < 2.0) & (np.abs(p[:, 2]) < 0.3)]
    if len(q) < 40 or q[:, 0].std() < 0.15 or q[:, 1].std() < 0.15:     # piso de verdad: puntos repartidos alrededor
        return None
    a = np.array([np.median(q[:, 2]), 0.0, 0.0])
    for _ in range(3):
        res = q[:, 2] - (a[0] + a[1] * q[:, 0] + a[2] * q[:, 1])
        q = q[np.abs(res) < max(0.03, 2.5 * np.median(np.abs(res)))]
        if len(q) < 40:
            return None
        A = np.c_[np.ones(len(q)), q[:, 0], q[:, 1]]
        a = np.linalg.lstsq(A, q[:, 2], rcond=None)[0]
    if math.hypot(a[1], a[2]) > math.tan(math.radians(10)) or abs(a[0]) > 0.25:
        return None
    return a


def distancia(pc, lado, banda=0.12, largo=0.30, alto=ALTO):
    """Del centro a lo mas cercano hacia 'lado' (m), o None si no hay nada. pc: marco del centro (al_cuerpo).
    adelante/atras: en la franja |y| < banda; izquierda/derecha: a lo largo del cuerpo |x| < largo.
    Robusta y sin sesgo: en tiras de 3 cm a lo ancho, la MEDIANA de los puntos de la superficie mas cercana de cada tira
    (los que estan a menos de 5 cm del 10 % mas cercano: el ruido del L1 no la acorta, unos pocos fantasmas tampoco), y
    la tira mas cercana (una pared en diagonal toca por un costado)."""
    pc = np.asarray(pc, np.float64).reshape(-1, 3)
    ok = (pc[:, 2] > alto[0]) & (pc[:, 2] < alto[1])
    x, y = pc[:, 0], pc[:, 1]
    m = DENTRO[lado] if lado in DENTRO else 0.0
    if lado == "adelante":
        s = ok & (x > m) & (np.abs(y) < banda)
        v, w = x[s], y[s]
    elif lado == "atras":
        s = ok & (x < -m) & (np.abs(y) < banda)
        v, w = -x[s], y[s]
    elif lado == "izquierda":
        s = ok & (y > m) & (np.abs(x) < largo)
        v, w = y[s], x[s]
    elif lado == "derecha":
        s = ok & (y < -m) & (np.abs(x) < largo)
        v, w = -y[s], x[s]
    else:
        raise ValueError(lado)
    if len(v) < 5:
        return None
    tira = np.floor(w / 0.03).astype(np.int64)
    mejores = []
    for k in np.unique(tira):
        vb = np.sort(v[tira == k])
        if len(vb) < 5:
            continue
        base = vb[int(0.1 * len(vb))]
        mejores.append(float(np.median(vb[vb <= base + 0.05])))
    if not mejores:
        vs = np.sort(v)
        return float(np.median(vs[vs <= vs[int(0.1 * len(vs))] + 0.05]))
    return min(mejores)


# --------------------------------------------------------------------------------------------- medidas
class MedidorPuerta(object):
    """Mientras pasa por una puerta: el paso mas angosto con las dos paredes a los costados del CUERPO (|x| < largo).
    Se toma el 2o mas angosto (un cuadro raro no manda) y solo pasos de menos de 'max_ancho'."""

    def __init__(self, max_ancho=1.2, largo=0.30):
        self.max_ancho = float(max_ancho)
        self.largo = float(largo)
        self.anchos = []              # [(ancho, izq, der)]

    def agregar(self, pc):
        iz = distancia(pc, "izquierda", largo=self.largo)
        de = distancia(pc, "derecha", largo=self.largo)
        if iz is None or de is None or iz + de > self.max_ancho:
            return None
        self.anchos.append((iz + de, iz, de))
        return iz + de

    def resultado(self):
        if len(self.anchos) < 3:
            return None
        a = sorted(self.anchos)
        return a[1]


class Huella(object):
    """Junta las medidas (contactos por lado y puertas) y da el resultado."""

    def __init__(self, previa=None):
        self.med = {k: [] for k in LADOS}
        self.puertas = []
        self.previa = previa or {}

    def contacto(self, lado, d):
        """Agrega una medida. Devuelve (ok, texto)."""
        if d is None:
            return False, "no veo nada hacia %s cerca del cuerpo: no cuenta (estaba tocando?)" % lado
        lo, hi = LIMITES[lado]
        if not lo <= d <= hi:
            return False, ("%s: %.0f cm del centro no es creible para un Go2 (%.0f-%.0f): no cuenta"
                           % (lado, 100 * d, 100 * lo, 100 * hi))
        self.med[lado].append(float(d))
        return True, "%s: %.1f cm del centro (medida %d)" % (lado, 100 * d, len(self.med[lado]))

    def puerta(self, r):
        """r = (ancho, izq, der) de MedidorPuerta.resultado()."""
        if r is None:
            return False, "puerta: no vi las dos paredes a los costados del cuerpo (pasa por el medio y despacio)"
        self.puertas.append(tuple(float(v) for v in r))
        return True, "puerta: paso de %.1f cm (%.1f a la izquierda + %.1f a la derecha)" % tuple(100 * v for v in r)

    def resultado(self):
        """dict con lo medido; lo que no se midio queda como estaba (la huella anterior o POR_DEFECTO)."""
        base = dict(POR_DEFECTO)
        base.update({k: v for k, v in self.previa.items() if k in ("medio_ancho", "frente", "atras", "puerta_min")})
        lados = self.med["izquierda"] + self.med["derecha"]
        r = dict(base)
        if lados:
            r["medio_ancho"] = float(np.median(lados))
        if self.med["adelante"]:
            r["frente"] = float(np.median(self.med["adelante"]))
        if self.med["atras"]:
            r["atras"] = float(np.median(self.med["atras"]))
        if self.puertas:
            r["puerta_min"] = float(min(p[0] for p in self.puertas))
        r["n_contactos"] = float(sum(len(v) for v in self.med.values()))
        r["n_puertas"] = float(len(self.puertas))
        if self.med["izquierda"] and self.med["derecha"]:
            r["asimetria"] = float(np.median(self.med["izquierda"]) - np.median(self.med["derecha"]))
        return r

    def hay_algo(self):
        return any(self.med.values()) or bool(self.puertas)


def parametros(h, m=None):
    """De la huella (dict) a lo que usa cada nodo. m = medidas_robot.py (dict de leer_medidas) o None (como antes).
    08/11: con m['USAR_ESTAS_MEDIDAS'] el cuerpo sale de medidas_robot.py y la huella calibrada no cuenta."""
    m = m or {}
    propio = bool(m.get("USAR_ESTAS_MEDIDAS"))
    if propio:
        h = {"medio_ancho": m.get("MEDIO_ANCHO", POR_DEFECTO["medio_ancho"]),
             "frente": m.get("FRENTE", POR_DEFECTO["frente"]), "atras": m.get("ATRAS", POR_DEFECTO["atras"])}
    medio = float(np.clip(h.get("medio_ancho", POR_DEFECTO["medio_ancho"]), 0.12, 0.30))
    frente = float(np.clip(h.get("frente", POR_DEFECTO["frente"]), 0.25, 0.60))
    atras = float(np.clip(h.get("atras", POR_DEFECTO["atras"]), 0.20, 0.60))
    margen_ruta = MARGEN_RUTA if m.get("MARGEN_RUTA") is None else float(np.clip(m["MARGEN_RUTA"], -0.05, 0.30))
    radio = medio + margen_ruta
    pm = None if propio else h.get("puerta_min")
    if pm:
        # el A* acepta pasos de ~2 radio + 10 cm: la puerta por la que paso tiene que entrar
        radio = min(radio, (float(pm) - 0.10) / 2.0)
    radio = max(radio, medio - 0.03)
    return {"medio_ancho": medio, "frente": frente, "atras": atras,
            "planlocal_r": medio, "planlocal_d_frente": max(0.0, frente - medio), "planlocal_d_atras": max(0.0, atras - medio),
            "freno_ancho": 2.0 * medio, "freno_largo": 2.0 * max(frente, atras),
            "ruta_radio": radio}


# --------------------------------------------------------------------------------------------- medidas_robot.py
# 08/11 (Korhan: "mete las variables en un .py donde esten las medidas del robot, para ir jugando hasta que no se choque
# pero si pase por espacios pequenos"). El archivo vive en la RAIZ del paquete (ros_ws/src/go2_v2/medidas_robot.py), que el
# Docker monta en /ws/src/go2_v2: se edita en la laptop y los nodos lo releen solos (Vigia), sin 'go2v2 instalar'.
NOMBRES_MEDIDAS = (
    "USAR_ESTAS_MEDIDAS", "MEDIO_ANCHO", "FRENTE", "ATRAS",
    "MARGEN_RUTA", "RUTA_MARGEN_CENTRO", "RUTA_MIN_PUNTOS",
    "HOLGURA_MIN", "HOLGURA_ANGOSTA", "OMNI_HOLGURA_EXTRA", "PASILLO_LADO",
    "ALTURA_OBSTACULO", "ALTURA_BAJA", "CERCA_BAJO", "OBSTACULO_MIN_VECINOS",
    "FRENO_MARGEN", "FRENO_MARGEN_V", "FRENO_LADO_FRAC", "FRENO_ALTO",
    "HOLGURA_LENTA", "HOLGURA_RAPIDA", "V_LENTA",
    "FANTASMAS_ACTIVO", "FANTASMAS_MIN_PUNTOS", "FANTASMAS_VENTANA", "FANTASMAS_VOXEL")
# lo creible (fuera de esto es un error de tipeo: se recorta al limite y se avisa)
LIMITES_MEDIDAS = {
    "MEDIO_ANCHO": (0.12, 0.30), "FRENTE": (0.25, 0.60), "ATRAS": (0.20, 0.60),
    "MARGEN_RUTA": (-0.05, 0.30), "RUTA_MARGEN_CENTRO": (0.05, 2.0), "RUTA_MIN_PUNTOS": (1, 20),
    "HOLGURA_MIN": (0.0, 0.30), "HOLGURA_ANGOSTA": (0.0, 0.30), "OMNI_HOLGURA_EXTRA": (0.0, 0.30),
    "PASILLO_LADO": (0.0, 1.0), "ALTURA_OBSTACULO": (0.05, 0.8), "ALTURA_BAJA": (0.03, 0.8), "CERCA_BAJO": (0.0, 3.0),
    "OBSTACULO_MIN_VECINOS": (1, 20), "FRENO_MARGEN": (0.0, 0.6), "FRENO_MARGEN_V": (0.0, 2.0),
    "FRENO_LADO_FRAC": (0.0, 2.0), "FRENO_ALTO": (0.05, 1.0), "HOLGURA_LENTA": (0.0, 0.5),
    "HOLGURA_RAPIDA": (0.01, 1.0), "V_LENTA": (0.1, 1.0), "FANTASMAS_MIN_PUNTOS": (1, 50),
    "FANTASMAS_VENTANA": (0.05, 5.0), "FANTASMAS_VOXEL": (0.02, 0.5)}
ENTEROS = ("RUTA_MIN_PUNTOS", "OBSTACULO_MIN_VECINOS", "FANTASMAS_MIN_PUNTOS")
BOOLEANOS = ("USAR_ESTAS_MEDIDAS", "FANTASMAS_ACTIVO")


def ruta_medidas():
    """Donde esta medidas_robot.py: GO2V2_MEDIDAS, o la raiz del paquete (al lado de go2_v2/, siguiendo el symlink del
    'colcon build --symlink-install' hasta /ws/src/go2_v2), o /ws/src/go2_v2."""
    env = os.environ.get("GO2V2_MEDIDAS")
    if env:
        return os.path.expanduser(env)
    for base in (os.path.realpath(__file__), os.path.abspath(__file__)):
        c = os.path.join(os.path.dirname(os.path.dirname(base)), "medidas_robot.py")
        if os.path.exists(c):
            return c
    return "/ws/src/go2_v2/medidas_robot.py"


def leer_medidas(ruta=None):
    """(dict, avisos). dict con los valores que NO son None (vacio si no hay archivo). Si el archivo tiene un error de
    Python devuelve (None, [error]): el que llama sigue con lo que tenia."""
    ruta = ruta or ruta_medidas()
    avisos = []
    try:
        with open(ruta) as f:
            codigo = f.read()
    except OSError:
        return {}, avisos
    ns = {}
    try:
        exec(compile(codigo, ruta, "exec"), ns)       # noqa: S102  (archivo propio del usuario)
    except Exception as e:                             # noqa: BLE001
        return None, ["medidas_robot.py tiene un error (%s: %s): sigo con lo de antes" % (type(e).__name__, e)]
    d = {}
    for k in NOMBRES_MEDIDAS:
        v = ns.get(k)
        if v is None:
            continue
        try:
            if k in BOOLEANOS:
                v = bool(v)
            else:
                v = int(round(float(v))) if k in ENTEROS else float(v)
                lo, hi = LIMITES_MEDIDAS.get(k, (-1e9, 1e9))
                if not lo <= v <= hi:
                    avisos.append("medidas_robot.py: %s = %s fuera de [%s, %s]: uso %s" % (k, v, lo, hi, min(max(v, lo), hi)))
                    v = type(v)(min(max(v, lo), hi))
        except (TypeError, ValueError):
            avisos.append("medidas_robot.py: %s = %r no es un numero: lo ignoro" % (k, ns.get(k)))
            continue
        d[k] = v
    return d, avisos


def texto_medidas(m):
    if not m:
        return "sin medidas_robot.py"
    return "medidas_robot.py: " + ", ".join("%s=%s" % (k, ("%.3f" % v).rstrip("0").rstrip(".") if isinstance(v, float) else v)
                                            for k, v in m.items())


def texto(h, p=None):
    p = p or parametros(h)
    s = "medio ancho %.1f cm (ancho %.1f), nariz %.1f cm y cola %.1f cm del centro" % (
        100 * p["medio_ancho"], 200 * p["medio_ancho"], 100 * p["frente"], 100 * p["atras"])
    if h.get("puerta_min"):
        s += ", paso por %.1f cm" % (100 * h["puerta_min"])
    return s + " -> ruta: radio %.1f cm (pasos de ~%.0f cm o mas)" % (100 * p["ruta_radio"], 100 * (2 * p["ruta_radio"] + 0.10))


# --------------------------------------------------------------------------------------------- rango del L1
def rango_crudo(d, sesgo=0.0, tabla=None):
    """Lo que midio el L1 de verdad (antes de la correccion de go2_sensores) para un rango ya corregido d: invierte
    r -> (r - sesgo) + interp(r - sesgo, tabla)."""
    t = sorted(tabla or [])
    ks, cs = np.array([k for k, _ in t]), np.array([c for _, c in t])
    r = float(d)
    for _ in range(12):
        r1 = max(r - sesgo, 0.0)
        g = r1 + (float(np.interp(r1, ks, cs)) if len(t) else 0.0)
        r += float(d) - g
    return r


def tabla_pura(sesgo, tabla):
    """El sesgo constante viejo metido en la tabla (las claves pasan a rango crudo); sin tabla, se pierde (es la idea: la
    tabla reemplaza al sesgo constante)."""
    return [(k + sesgo, c - sesgo) for k, c in (tabla or [])]


def tabla_con(tabla, r, corr, junto=0.05):
    """31/10 21:20: el L1 mide CORTO DE CERCA y bien de lejos (12 cm de menos a 0.4 m, 1 cm a 0.73 m; el piso cerca del
    perro sale 7-10 cm mas alto que a 1 m en todas las grabaciones): no sirve un sesgo constante. Tabla (rango crudo ->
    cuanto sumarle); una medida nueva reemplaza a las que esten a menos de 'junto' m."""
    t = [(a, b) for a, b in (tabla or []) if abs(a - r) > junto]
    t.append((float(r), float(corr)))
    return sorted(t)


# --------------------------------------------------------------------------------------------- archivo
def guardar(h, ruta=None):
    ruta = ruta or RUTA
    tmp = ruta + ".tmp"
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    with open(tmp, "w") as f:
        f.write("# huella del perro ('go2v2 calibrar-ancho'), %s. Metros desde el CENTRO del cuerpo.\n"
                % datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))
        f.write("# La leen go2_metas (ruta), go2_planlocal y go2_guardian. Borrar este archivo = valores de antes.\n")
        for k in ("medio_ancho", "frente", "atras", "puerta_min", "asimetria", "n_contactos", "n_puertas"):
            if h.get(k) is not None:
                f.write("%s: %.4f\n" % (k, float(h[k])))
    os.replace(tmp, ruta)


def leer(ruta=None):
    """dict o None (sin archivo o roto)."""
    ruta = ruta or RUTA
    try:
        d = {}
        with open(ruta) as f:
            for l in f:
                l = l.split("#")[0].strip()
                if ":" in l:
                    k, v = l.split(":", 1)
                    d[k.strip()] = float(v)
        return d if "medio_ancho" in d else None
    except (OSError, ValueError):
        return None


class Vigia(object):
    """Para los nodos: avisa cuando cambia huella.yaml (al lanzar y cada vez que 'go2v2 calibrar-ancho' guarda) o
    medidas_robot.py (08/11: cada vez que lo guardas).

    cambio() -> None si nada cambio; si no, un dict:
        '_cuerpo': True  -> trae el cuerpo (claves de parametros()); False -> volver al cuerpo de antes
        '_medidas': dict de medidas_robot.py (solo lo que no es None; vacio = volver a lo del launch)
        '_texto': para el log
    self.avisos: lista de avisos para el log (el nodo la vacia)."""

    def __init__(self, ruta=None, ruta_med=None):
        self.ruta = ruta or RUTA
        self.ruta_med = ruta_med or ruta_medidas()
        self.mtime = None
        self.medidas = {}
        self.avisos = []

    def cambio(self):
        def mt(r):
            try:
                return os.path.getmtime(r)
            except OSError:
                return -1.0
        m = (mt(self.ruta), mt(self.ruta_med))
        if m == self.mtime:
            return None
        antes, self.mtime = self.mtime, m
        if m[1] != (antes[1] if antes else None):
            med, av = leer_medidas(self.ruta_med)
            self.avisos.extend(av)
            if med is not None:
                self.medidas = med
            elif antes is not None and m[0] == antes[0]:
                return None                          # solo cambio medidas_robot.py y quedo roto: nada
        med = self.medidas
        h = leer(self.ruta) if m[0] >= 0 else None
        if med.get("USAR_ESTAS_MEDIDAS") or h is not None:
            p = parametros(h or {}, med)
            p["_cuerpo"] = True
            propio = bool(med.get("USAR_ESTAS_MEDIDAS"))
            p["_texto"] = ("cuerpo de medidas_robot.py: " if propio else "") + texto({} if propio else h, p)
        else:
            if not med:
                # al lanzar sin nada: nada (None); si los borraron: {} = volver a lo de antes (como siempre)
                return None if antes is None else {}
            p = {"_cuerpo": False, "_texto": "sin huella: el cuerpo de antes"}
        p["_medidas"] = dict(med)
        if med:
            p["_texto"] += " | " + texto_medidas(med)
        return p


def valor(med, clave, base):
    """El valor de medidas_robot.py si esta (no None), si no el de antes (launch / yaml)."""
    v = (med or {}).get(clave)
    return base if v is None else v
