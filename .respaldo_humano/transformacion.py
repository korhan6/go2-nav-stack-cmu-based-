"""Matematica de los sensores del Go2 (sin ROS: se prueba sola, ver v2/pruebas/prueba_transformacion.py).

Es EXACTAMENTE la de transform_everything.py del stack de CMU (autonomy_stack_go2), que es la que
Point-LIO espera, pero vectorizada con numpy. La original recorria la nube punto por punto en
Python (read_points_list + un for + del de a uno): en una laptop eso agregaba la "demora de mas de
1 s" que CMU reporta fuera del perro. Aca una nube del L1 (~5-10 mil puntos) toma ~1 ms.

Marcos:
  L1 (utlidar_lidar): el lidar va boca abajo, inclinado ~15 grados hacia el suelo.
  body: el marco que usa Point-LIO = el L1 "enderezado" (z arriba), 4.7 cm mas abajo.
"""
import math

import numpy as np

PITCH_L1 = 2.87820258505555555556         # rad: giro del L1 respecto del cuerpo (URDF de Unitree)
CAM_OFFSET = 0.046825                       # m: altura del L1 sobre 'body' (se resta a z)
THETA_IMU = 15.1 / 180.0 * 3.1415926        # rad: inclinacion de la IMU del L1 (como en CMU)

# caja del propio perro en el marco 'body' (patas y lomo que el L1 ve): se borra
CAJA_X = (-0.7, -0.1)
CAJA_Y = (-0.3, 0.3)
CAJA_Z = (-0.6 - CAM_OFFSET, 0.0 - CAM_OFFSET)

CALIB_DEFECTO = {
    "acc_bias_x": 0.0, "acc_bias_y": 0.0, "acc_bias_z": 0.0,
    "ang_bias_x": 0.0, "ang_bias_y": 0.0, "ang_bias_z": 0.0,
    "ang_z2x_proj": 0.15, "ang_z2y_proj": -0.28,
}


def quat_desde_euler(roll, pitch, yaw):
    """Igual que tf_transformations.quaternion_from_euler(roll, pitch, yaw) (ejes 'sxyz').
    Devuelve (x, y, z, w)."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy)


def quat_por(a, b):
    """Producto de cuaterniones (x, y, z, w), igual que tf_transformations.quaternion_multiply."""
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return (w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2)


def matriz_de_quat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


Q_NUBE = quat_desde_euler(0.0, PITCH_L1, 0.0)            # body <- L1 (nube)
Q_IMU = quat_desde_euler(0.0, PITCH_L1, 3.14159265358)   # body <- IMU del L1
R_NUBE = matriz_de_quat(Q_NUBE)

# 30/10 noche: CALIBRACION DEL L1 ('go2v2 calibrar-lidar', ~/.go2_v2/calib_lidar.yaml, ver calib_lidar.py): el montaje real
# (rotacion chica despues de la nominal) y el sesgo del rango. go2_sensores la fija al arrancar.
R_CORR = np.eye(3)
SESGO_RANGO = 0.0
R_TOTAL = R_NUBE.copy()
# 31/10 21:20: el L1 mide CORTO DE CERCA y bien de lejos (cinta: 12 cm de menos a 0.4 m, 1 cm a 0.73 m; el piso cerca del
# perro sale 7-10 cm mas alto que a 1 m en todas las grabaciones). Tabla (rango medido -> cuanto sumarle), interpolada;
# afuera de la tabla, el valor del extremo. La mide 'go2v2 calibrar-ancho' (tecla L) en calib_lidar.yaml (rango_tabla_m)
TABLA_RANGO = None


def fijar_tabla_rango(tabla):
    """tabla: [(rango_medido, correccion), ...] en m (o vacia / None = sin tabla)."""
    global TABLA_RANGO
    if not tabla:
        TABLA_RANGO = None
        return
    t = sorted((float(r), float(c)) for r, c in tabla)
    TABLA_RANGO = (np.array([r for r, _ in t]), np.array([c for _, c in t]))


def fijar_calibracion(R_corr, sesgo=0.0):
    """La nube sale como R_corr (R_NUBE p_L1), con el rango corregido: p_L1 *= (r - sesgo) / r."""
    global R_CORR, SESGO_RANGO, R_TOTAL
    R_CORR = np.asarray(R_corr, np.float64).reshape(3, 3)
    SESGO_RANGO = float(sesgo)
    R_TOTAL = R_CORR @ R_NUBE


def transformar_xyz(xyz, caja_x_max=CAJA_X[1]):
    """(n, 3) en el marco del L1 -> (n, 3) en 'body' y mascara de los puntos que NO son del perro.
    caja_x_max: hasta donde (adelante del L1) llega la caja del perro. CMU: -0.1, con la zona ciega de
    Point-LIO en 0.5 m las patas de adelante quedaban tapadas igual; con la zona ciega en 0.3 m hay que
    llevarla a +0.05 (las patas de adelante pisan hasta ~0.0 del L1)."""
    p = np.asarray(xyz, np.float64)
    if SESGO_RANGO != 0.0:
        r = np.linalg.norm(p, axis=1)
        p = p * (np.maximum(r - SESGO_RANGO, 0.0) / np.maximum(r, 1e-6))[:, None]
    if TABLA_RANGO is not None:
        r = np.linalg.norm(p, axis=1)
        c = np.interp(r, TABLA_RANGO[0], TABLA_RANGO[1])
        p = p * (np.maximum(r + c, 0.0) / np.maximum(r, 1e-6))[:, None]
    p = p @ R_TOTAL.T
    p[:, 2] -= CAM_OFFSET
    en_caja = ((p[:, 0] > CAJA_X[0]) & (p[:, 0] < caja_x_max)
               & (p[:, 1] > CAJA_Y[0]) & (p[:, 1] < CAJA_Y[1])
               & (p[:, 2] > CAJA_Z[0]) & (p[:, 2] < CAJA_Z[1]))
    return p, ~en_caja


def transformar_imu(giro, acel, calib):
    """giro, acel: (x, y, z) de /utlidar/imu. Devuelve (giro, acel) en 'body', ya corregidos con la
    calibracion ('go2v2 calibrar'). Misma cuenta que CMU (incluye la proyeccion z->x, z->y)."""
    th = THETA_IMU
    c, s = math.cos(th), math.sin(th)
    x, y, z = giro[0], -giro[1], -giro[2]
    x2 = c * x - s * z
    y2 = y
    z2 = s * x + c * z
    x2 -= calib["ang_bias_x"]
    y2 -= calib["ang_bias_y"]
    z2 -= calib["ang_bias_z"]
    x2 += calib["ang_z2x_proj"] * z2
    y2 += calib["ang_z2y_proj"] * z2
    ax, ay, az = acel[0], -acel[1], -acel[2]
    ax2 = c * ax - s * az
    ay2 = ay
    az2 = s * ax + c * az
    return ((x2, y2, z2),
            (ax2 - calib["acc_bias_x"], ay2 - calib["acc_bias_y"], az2 - calib["acc_bias_z"]))


def orientacion_imu(q):
    """Orientacion de la IMU (x, y, z, w) llevada a 'body' (Q_IMU * q, como CMU)."""
    return quat_por(Q_IMU, q)


# ---------------------------------------------------------------------------- NIVELACION (27/10)
# Por que: CMU le pasa a Point-LIO la IMU SIN aceleracion y con gravedad [0,0,0]: el SLAM no sabe donde
# es "abajo", su "arriba" es la postura del primer instante y la inclinacion deriva sin que nada la
# corrija (26/10: mapas inclinados 13-16 grados, piso doblado 1.2 m). Ademas la IMU del L1, con los ejes
# fijos de CMU, queda 10-14 grados fuera de la vertical (la calibracion lo mide; CMU lo tapaba con dos
# "proyecciones" que solo sirven girando en el piso). Aca: la IMU del L1 se lleva al cuerpo con una
# ROTACION de verdad, y a Point-LIO se le da la gravedad (la vertical que mide la IMU del CUERPO del Go2,
# o el acelerometro del L1 ya alineado) con gravity_align: el mapa queda nivelado y no se tuerce.
G = 9.81


def _unit(v):
    v = np.asarray(v, np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def antisimetrica(w):
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def rot_entre(a, b):
    """Rotacion MINIMA R (3x3) con R @ a apuntando como b (no agrega giro alrededor de b)."""
    a, b = _unit(a), _unit(b)
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    c = float(np.dot(a, b))
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        eje = _unit(np.cross(a, [1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.cross(a, [0.0, 1.0, 0.0]))
        K = antisimetrica(eje)
        return np.eye(3) + 2.0 * (K @ K)
    K = antisimetrica(v / s)
    th = math.atan2(s, c)
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def angulo(a, b):
    """Grados entre dos direcciones."""
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(_unit(a), _unit(b)))))))


def imu_ejes_cmu(v):
    """Un vector de la IMU del L1 en los ejes 'body' de CMU (x, -y, -z y 15.1 grados), SIN sesgos ni
    proyecciones (lo mismo que hacen transform_everything.py y calibrate_imu.cpp antes de restar)."""
    c, s = math.cos(THETA_IMU), math.sin(THETA_IMU)
    x, y, z = float(v[0]), -float(v[1]), -float(v[2])
    return np.array([c * x - s * z, y, s * x + c * z])


def rot_de_proyecciones(z2x, z2y):
    """La rotacion que equivale a las 'proyecciones' de CMU: el eje del giro medido al calibrar (en los
    ejes de CMU es (-z2x, -z2y, 1)) tiene que ser la vertical del cuerpo."""
    return rot_entre([-z2x, -z2y, 1.0], [0.0, 0.0, 1.0])


def arriba_de_rpy(roll, pitch):
    """La vertical (hacia arriba) vista desde el cuerpo con ese roll/pitch (convencion ROS: x adelante,
    y izquierda, z arriba; pitch > 0 = nariz abajo). No depende del rumbo."""
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    return np.array([-sp, sr * cp, cr * cp])


def arriba_de_quat_wxyz(q):
    """La vertical vista desde el cuerpo, con la orientacion del cuerpo (w, x, y, z; el orden de Unitree)."""
    w, x, y, z = (float(v) for v in q)
    return matriz_de_quat((x, y, z, w))[2, :].copy()


def roll_pitch_de_arriba(u):
    """(roll, pitch) en grados a partir de la vertical vista desde el cuerpo (inversa de arriba_de_rpy)."""
    u = _unit(u)
    return math.degrees(math.atan2(u[1], u[2])), math.degrees(math.asin(max(-1.0, min(1.0, -u[0]))))


def transformar_imu_nivelado(giro, acel, cal):
    """(giro, acel) de /utlidar/imu -> marco 'body', con la ROTACION calibrada de la IMU del L1:
         giro = R (ejes_cmu(giro) - sesgo_giro)      acel = R (ejes_cmu(acel) - sesgo_acel)
    Corrige los TRES ejes (las proyecciones de CMU solo arreglaban el rumbo girando en el piso: un roll o
    pitch, como en una escalera, se metia como giro falso)."""
    R = cal["rot_imu"]
    g = R @ (imu_ejes_cmu(giro) - np.array([cal["ang_bias_x"], cal["ang_bias_y"], cal["ang_bias_z"]]))
    a = R @ (imu_ejes_cmu(acel) - np.array([cal["acc_bias_imu_x"], cal["acc_bias_imu_y"], cal["acc_bias_imu_z"]]))
    return g, a


def _matriz(v):
    """Lista de 9 numeros (fila por fila) -> rotacion 3x3, o None si no es una rotacion valida."""
    try:
        R = np.asarray([float(x) for x in v], np.float64).reshape(3, 3)
    except (TypeError, ValueError):
        return None
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-3) or abs(np.linalg.det(R) - 1.0) > 1e-3:
        return None
    return R


def _rz(grados):
    a = math.radians(grados)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# 31/10: la IMU del L1 esta GIRADA ~122 grados alrededor de su z respecto de la nube del L1 (no 180 como supone CMU).
# Medido TRES veces por separado y coinciden en 1-3 grados:
#   23/10 (v1): contra la odometria del lidar: lidar->imu = Rz(122), residuo 0.7/1.6 grados (proyecto: go2_calibracion_L1)
#   28/10: contra la IMU del CUERPO en crudo_2 (~/.go2_v2/imu_rot.yaml, 57 grados en los ejes de CMU): 1.2 grados de
#          diferencia con la de arriba
#   31/10: en vivo, con el tiempo alineado (go2_patas, imu_l1_vs_cuerpo: 56.2 grados, eje z, correlacion 0.98): 3.1
# (el 30/10 se concluyo que "era un error de tiempos": no; la medicion con el tiempo alineado da lo mismo.)
# Esta es la rotacion por defecto (ejes de CMU -> 'body') si no hay una medida en imu_rot.yaml.
_CMU = np.array([[math.cos(THETA_IMU), 0.0, math.sin(THETA_IMU)],
                 [0.0, -1.0, 0.0],
                 [math.sin(THETA_IMU), 0.0, -math.cos(THETA_IMU)]])        # = imu_ejes_cmu como matriz
ROT_IMU_L1 = R_NUBE @ _rz(-122.0) @ _CMU.T


def completar_calibracion(d, leido=None):
    """Agrega a la calibracion las claves de la nivelacion: rot_imu (rotacion de la IMU del L1),
    acc_bias_imu_* (sesgo del acelerometro, coherente con rot_imu) y rot_cuerpo (IMU del cuerpo del Go2
    -> marco 'body' del L1). Si el yaml es viejo (solo claves de CMU) se deducen de las de CMU."""
    leido = leido or {}
    R = _matriz(leido["rot_imu"]) if "rot_imu" in leido else None
    d["rot_imu_medida"] = R is not None
    if R is None:
        # 31/10: la rotacion medida (ver ROT_IMU_L1), no la de las 'proyecciones' de CMU (que solo arreglaban el rumbo:
        # cabeceo y rolido quedaban mezclados 56 grados)
        R = ROT_IMU_L1.copy()
    d["rot_imu"] = R
    if all(("acc_bias_imu_" + e) in leido for e in "xyz"):
        for e in "xyz":
            d["acc_bias_imu_" + e] = float(leido["acc_bias_imu_" + e])
    else:
        # CMU guarda (media quieto - [0,0,g]) en sus ejes: con la rotacion, el sesgo coherente es
        # media - g R^T z (el perro quieto y derecho al calibrar)
        media = np.array([d["acc_bias_x"], d["acc_bias_y"], d["acc_bias_z"] + G])
        b = media - G * (R.T @ np.array([0.0, 0.0, 1.0]))
        for e, v in zip("xyz", b):
            d["acc_bias_imu_" + e] = float(v)
    Rc = _matriz(leido["rot_cuerpo"]) if "rot_cuerpo" in leido else None
    d["rot_cuerpo_medida"] = Rc is not None
    d["rot_cuerpo"] = np.eye(3) if Rc is None else Rc
    return d


def leer_calibracion(ruta, ruta_rot=None):
    """El yaml de la calibracion (~/Desktop/imu_calib_data.yaml: 'go2v2 calibrar'). Si falta: valores de
    CMU. Devuelve (dict, cargada). El dict trae las claves de CMU (floats) y las de la nivelacion.
    ruta_rot: la rotacion de la IMU del L1 MEDIDA contra la IMU del cuerpo (~/.go2_v2/imu_rot.yaml, la
    escribe go2_sensores; ver calib_giro.py). Si esta, manda sobre la que se deduce de las proyecciones."""
    d = dict(CALIB_DEFECTO)
    leido = {}
    ok = False
    try:
        import yaml
        with open(ruta) as f:
            leido = yaml.safe_load(f) or {}
        if not isinstance(leido, dict):
            raise ValueError("no es un diccionario")
        for k in CALIB_DEFECTO:
            if k in leido:
                d[k] = float(leido[k])
        ok = True
    except Exception:          # sin archivo, roto, ilegible: valores de CMU
        leido = {}
    if ruta_rot:
        from . import calib_giro
        R = calib_giro.leer(ruta_rot)
        if R is not None:
            leido["rot_imu"] = R.reshape(-1).tolist()
    return completar_calibracion(d, leido), ok


def transformar_nube_bytes(datos, n, paso, offsets, caja_x_max=CAJA_X[1], filtro=None, off_t=None):
    """La nube cruda (bytes de un PointCloud2, n puntos de 'paso' bytes; x, y, z float32 en
    'offsets') -> (bytes de la nube en 'body' SIN los puntos del perro, puntos que quedan[, corrimiento]).
    Los demas campos (intensity, ring, time) van tal cual: Point-LIO los usa.
    31/10: filtro(p) -> (mascara, corrimiento del sello en s) sobre los puntos que NO son del perro (go2_sensores: la
    hora de cada punto y los reflejos del piso, limpieza.py). Con filtro devuelve 3 valores; al 'time' (float32 en
    off_t) se le resta el corrimiento. filtro puede leer obj._sin_perro (mascara sobre la nube cruda) si es un metodo."""
    crudo = np.frombuffer(datos, dtype=np.uint8, count=n * paso).reshape(n, paso).copy()
    xyz = np.empty((n, 3), np.float64)
    for i, o in enumerate(offsets):
        xyz[:, i] = np.ascontiguousarray(crudo[:, o:o + 4]).view(np.float32)[:, 0]
    p, ok = transformar_xyz(xyz, caja_x_max)
    ok &= np.all(np.isfinite(p), axis=1)
    p32 = np.ascontiguousarray(p.astype(np.float32))
    for i, o in enumerate(offsets):
        crudo[:, o:o + 4] = np.ascontiguousarray(p32[:, i]).view(np.uint8).reshape(n, 4)
    if filtro is None:
        crudo = crudo[ok]
        return crudo.tobytes(), int(ok.sum())
    duenio = getattr(filtro, "__self__", None)
    if duenio is not None:
        duenio._sin_perro = ok
    m, corr = filtro(p[ok])
    idx = np.flatnonzero(ok)[m]
    crudo = crudo[idx]
    if corr > 0.0 and off_t is not None and len(crudo):
        tt = np.ascontiguousarray(crudo[:, off_t:off_t + 4]).view(np.float32)[:, 0] - np.float32(corr)
        crudo[:, off_t:off_t + 4] = np.ascontiguousarray(tt.astype(np.float32)).view(np.uint8).reshape(-1, 4)
    return crudo.tobytes(), int(len(idx)), float(corr)


# ============================================================================ 31/10: LIMPIEZA antes del SLAM
# (va aca y no en un modulo nuevo: un .py nuevo puede no verse sin 'go2v2 instalar'; limpieza.py lo re-exporta)
# Limpieza de la nube del L1 ANTES del SLAM (sin ROS: se prueba sola, pruebas/prueba_limpieza.py). La usa go2_sensores.
#
# 31/10. Dos cosas que llegaban crudas a FAST-LIO (y de ahi al terreno, la grilla de rutas y el mapa):
#
# 1) TIEMPO DE CADA PUNTO. El L1 manda en cada punto su hora dentro del barrido ('time', s desde el sello). Un barrido
#    normal dura ~0.06-0.07 s, pero al arrancar o despues de un corte llega UNA nube con puntos de varios segundos
#    (grabacion crudo_1: 0 a 6.6 s). FAST-LIO toma el ultimo punto como el fin del barrido: integra la IMU todos esos
#    segundos y "des-tuerce" la nube con eso -> la pose salta. Aca: de un barrido demasiado largo quedan solo los puntos
#    de los ultimos 'largo' s (el sello se corre a donde empiezan); puntos con hora negativa o rara fuera.
#
# 2) REFLEJOS DEL PISO (porcelanato, encerado). El rayo rebota en el piso, pega en una pared o un mueble y vuelve por el
#    mismo camino: el L1 mide la distancia total y el punto aparece DEBAJO del piso (la imagen espejo). 'go2v2
#    calibrar-lidar' midio ~100 de esos puntos por nube en la casa (de ~700 utiles). Para FAST-LIO son un "cuarto
#    fantasma" debajo del piso que se mueve raro (el piso no es un espejo perfecto): ensucian el mapa y el encaje. Aca:
#    un punto mas de 'margen' (crece con la distancia) por debajo del piso, a mas de 'desde' m (1.2, horizontal) del L1,
#    es reflejo y se saca. Mas cerca se deja: ahi el L1 ve el piso de verdad y una escalera que baja o un hueco se tienen
#    que ver (desde 36 cm de alto, con el borde a 0.3 m, los escalones 1-3 caen dentro de 1.15 m; mas lejos el borde los
#    tapa igual: ver terreno.py, 'sombra'; el terreno separa reflejo / bajada de cerca). El piso se mide en cada nube
#    (los puntos cerca del perro, alrededor de la altura esperada) y la vertical sale de la IMU del CUERPO del Go2
#    (roll/pitch): caminando el perro cabecea +-2-3 grados y a 3 m eso son 10-15 cm. Inclinado mas de 'incl_max' (una
#    escalera) no se filtra nada.


PISO_NOMINAL = -0.41       # m: el piso en el marco 'body' de go2_sensores con el perro de pie (L1 a ~0.36 m del piso)


def ventana_tiempo(tt, largo=0.11, max_barrido=0.15):
    """tt: hora de cada punto (s desde el sello). Devuelve (mascara de puntos que quedan, corrimiento del sello en s).
    Barrido normal (<= max_barrido): todo lo que tenga hora valida, corrimiento 0. Barrido demasiado largo: solo los
    ultimos 'largo' s, y el sello se corre al comienzo de esa ventana (las horas que quedan hay que restarles el
    corrimiento)."""
    tt = np.asarray(tt, np.float64)
    ok = np.isfinite(tt) & (tt >= -1e-4) & (tt < 30.0)
    if not ok.any():
        return ok, 0.0
    tmax = float(tt[ok].max())
    if tmax <= max_barrido:
        return ok, 0.0
    corr = tmax - largo
    return ok & (tt >= corr), corr


def _arriba_rp(roll, pitch):
    """La vertical vista desde el cuerpo (convencion de Unitree/ROS, pitch > 0 = nariz abajo)."""
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    return np.array([-sp, sr * cp, cr * cp])


class Reflejos(object):
    """Saca los puntos debajo del piso (reflejos) lejos del perro. estado: piso medido, puntos sacados."""

    def __init__(self, desde=1.2, margen=0.06, margen_k=0.015, incl_max=12.0, anillo=(0.4, 1.6), banda=0.15,
                 min_piso=15):
        self.desde = float(desde)
        self.margen = float(margen)
        self.margen_k = float(margen_k)
        self.incl_max = math.radians(float(incl_max))
        self.anillo = anillo
        self.banda = float(banda)
        self.min_piso = int(min_piso)
        self.piso = PISO_NOMINAL
        self.n_sacados = 0
        self.n_nubes = 0
        self.n_sin_filtro = 0

    def mascara(self, p, rpy):
        """p: (n, 3) en 'body' (sin el perro). rpy: (roll, pitch, yaw) del cuerpo o None. Devuelve la mascara de los
        puntos que QUEDAN (True) y actualiza el piso."""
        n = len(p)
        quedan = np.ones(n, bool)
        self.n_nubes += 1
        if n == 0 or rpy is None or abs(rpy[0]) > self.incl_max or abs(rpy[1]) > self.incl_max:
            self.n_sin_filtro += 1
            return quedan
        u = _arriba_rp(rpy[0], rpy[1])
        h = p @ u                                        # altura en el marco nivelado (el origen es el L1)
        horiz = p - np.outer(h, u)
        rh = np.hypot(np.hypot(horiz[:, 0], horiz[:, 1]), horiz[:, 2])
        # el piso: puntos del anillo cercano, alrededor del piso esperado
        cand = (rh > self.anillo[0]) & (rh < self.anillo[1]) & (np.abs(h - self.piso) < self.banda)
        if int(cand.sum()) >= self.min_piso:
            hp = float(np.median(h[cand]))
            if abs(hp - PISO_NOMINAL) < 0.2:
                self.piso += 0.5 * (hp - self.piso)
        lim = self.piso - (self.margen + self.margen_k * rh)
        refl = (rh > self.desde) & (h < lim)
        k = int(refl.sum())
        self.n_sacados += k
        quedan &= ~refl
        return quedan

    def estado(self):
        e = {"piso": round(self.piso, 3), "sacados_por_nube": round(self.n_sacados / max(1, self.n_nubes), 1),
             "sin_filtro": self.n_sin_filtro}
        self.n_sacados = self.n_nubes = self.n_sin_filtro = 0
        return e
