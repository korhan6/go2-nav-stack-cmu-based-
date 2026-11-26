"""La matematica de los sensores del Go2. No usa ROS (se prueba con pruebas/prueba_transformacion.py).

Es la misma cuenta que transform_everything.py de CMU, pero con numpy: una nube del L1 tarda un milisegundo
en vez de pasar punto por punto en Python.

Marcos:
  L1: el lidar va boca abajo, inclinado unos 15 grados hacia el suelo.
  body: el L1 enderezado (z para arriba), 4.7 cm mas abajo. Es el que usa el SLAM.
"""
import math

import numpy as np

PITCH_L1 = 2.87820258505555555556         # el giro del L1 respecto del cuerpo, en rad (URDF de Unitree)
CAM_OFFSET = 0.046825                       # la altura del L1 sobre 'body', en m
THETA_IMU = 15.1 / 180.0 * 3.1415926        # la inclinacion de la IMU del L1 (como en CMU)

# la caja del propio perro en 'body' (patas y lomo que ve el L1): esos puntos se borran
CAJA_X = (-0.7, -0.1)
CAJA_Y = (-0.3, 0.3)
CAJA_Z = (-0.6 - CAM_OFFSET, 0.0 - CAM_OFFSET)

CALIB_DEFECTO = {
    "acc_bias_x": 0.0, "acc_bias_y": 0.0, "acc_bias_z": 0.0,
    "ang_bias_x": 0.0, "ang_bias_y": 0.0, "ang_bias_z": 0.0,
    "ang_z2x_proj": 0.15, "ang_z2y_proj": -0.28,
}


def quat_desde_euler(roll, pitch, yaw):
    """Igual que quaternion_from_euler de tf_transformations. Devuelve (x, y, z, w)."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy)


def quat_por(a, b):
    """Multiplica dos cuaterniones (x, y, z, w), igual que quaternion_multiply."""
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


Q_NUBE = quat_desde_euler(0.0, PITCH_L1, 0.0)            # de la nube del L1 a body
Q_IMU = quat_desde_euler(0.0, PITCH_L1, 3.14159265358)   # de la IMU del L1 a body
R_NUBE = matriz_de_quat(Q_NUBE)

# la calibracion del L1 ('go2v2 calibrar-lidar'): una rotacion chica despues de la nominal y el error del rango.
# go2_sensores la fija al arrancar
R_CORR = np.eye(3)
SESGO_RANGO = 0.0
R_TOTAL = R_NUBE.copy()
# el L1 mide corto de cerca (12 cm de menos a 0.4 m, 1 cm a 0.73 m). Esta tabla dice cuanto sumarle segun el rango;
# la mide 'go2v2 calibrar-ancho' (tecla L)
TABLA_RANGO = None


# 10/11 noche: RANGO LINEAL del L1, medido con cinta a VARIAS distancias ('calibrar_rango.py'): real = a * medido + b.
# Con la grabacion go2_20261110_182340: el SLAM se movia 1.8 veces lo que dicen las patas (los giros iguales) y el piso salia
# 40 cm debajo del L1 (de verdad ~27): el L1 de este perro mide LARGO de lejos. Debajo del primer punto medido (r0) se
# corrige en proporcion (no se extrapola hacia cero). None = sin correccion
RANGO_LINEAL = None        # (a, b, r0)


def fijar_rango_lineal(a=None, b=0.0, r0=0.5):
    global RANGO_LINEAL
    RANGO_LINEAL = None if a is None else (float(a), float(b), max(float(r0), 0.05))


def corregir_rango(r):
    """El rango real segun RANGO_LINEAL (array)."""
    if RANGO_LINEAL is None:
        return r
    a, b, r0 = RANGO_LINEAL
    lejos = a * r + b
    cerca = r * (a * r0 + b) / r0
    return np.where(r >= r0, lejos, cerca)


def fijar_tabla_rango(tabla):
    """tabla es una lista de (rango medido, correccion) en metros. Vacia o None = sin tabla."""
    global TABLA_RANGO
    if not tabla:
        TABLA_RANGO = None
        return
    ordenada = sorted((float(r), float(c)) for r, c in tabla)
    TABLA_RANGO = (np.array([r for r, _ in ordenada]), np.array([c for _, c in ordenada]))


def fijar_calibracion(R_corr, sesgo=0.0):
    """Fija el montaje corregido del L1 y cuanto restarle al rango."""
    global R_CORR, SESGO_RANGO, R_TOTAL
    R_CORR = np.asarray(R_corr, np.float64).reshape(3, 3)
    SESGO_RANGO = float(sesgo)
    R_TOTAL = R_CORR @ R_NUBE


def transformar_xyz(xyz, caja_x_max=CAJA_X[1]):
    """Pasa los puntos del marco del L1 a 'body'. Devuelve (puntos, cuales NO son del perro).
    caja_x_max: hasta donde llega la caja del perro adelante del L1."""
    p = np.asarray(xyz, np.float64)
    if RANGO_LINEAL is not None:
        rango = np.linalg.norm(p, axis=1)
        p = p * (np.maximum(corregir_rango(rango), 0.0) / np.maximum(rango, 1e-6))[:, None]
    elif SESGO_RANGO != 0.0:
        rango = np.linalg.norm(p, axis=1)
        p = p * (np.maximum(rango - SESGO_RANGO, 0.0) / np.maximum(rango, 1e-6))[:, None]
    if TABLA_RANGO is not None and RANGO_LINEAL is None:
        rango = np.linalg.norm(p, axis=1)
        sumar = np.interp(rango, TABLA_RANGO[0], TABLA_RANGO[1])
        p = p * (np.maximum(rango + sumar, 0.0) / np.maximum(rango, 1e-6))[:, None]
    p = p @ R_TOTAL.T
    p[:, 2] -= CAM_OFFSET
    en_caja = ((p[:, 0] > CAJA_X[0]) & (p[:, 0] < caja_x_max)
               & (p[:, 1] > CAJA_Y[0]) & (p[:, 1] < CAJA_Y[1])
               & (p[:, 2] > CAJA_Z[0]) & (p[:, 2] < CAJA_Z[1]))
    return p, ~en_caja


def transformar_imu(giro, acel, calib):
    """La IMU del L1 a 'body' como lo hace CMU (con sus proyecciones). Devuelve (giro, acel) ya corregidos."""
    c, s = math.cos(THETA_IMU), math.sin(THETA_IMU)
    x, y, z = giro[0], -giro[1], -giro[2]
    gx = c * x - s * z
    gy = y
    gz = s * x + c * z
    gx -= calib["ang_bias_x"]
    gy -= calib["ang_bias_y"]
    gz -= calib["ang_bias_z"]
    gx += calib["ang_z2x_proj"] * gz
    gy += calib["ang_z2y_proj"] * gz
    ax, ay, az = acel[0], -acel[1], -acel[2]
    ax2 = c * ax - s * az
    ay2 = ay
    az2 = s * ax + c * az
    return ((gx, gy, gz),
            (ax2 - calib["acc_bias_x"], ay2 - calib["acc_bias_y"], az2 - calib["acc_bias_z"]))


def orientacion_imu(q):
    """La orientacion de la IMU (x, y, z, w) llevada a 'body', como CMU."""
    return quat_por(Q_IMU, q)


# Nivelacion
# CMU le pasaba al SLAM la IMU sin gravedad, y el mapa se inclinaba de a poco. Aca la IMU del L1 va al cuerpo con una
# rotacion de verdad y el SLAM recibe la gravedad (la vertical de la IMU del cuerpo): el mapa queda derecho.
G = 9.81


def _unit(v):
    v = np.asarray(v, np.float64)
    largo = float(np.linalg.norm(v))
    return v / largo if largo > 1e-12 else v


def antisimetrica(w):
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def rot_entre(a, b):
    """La rotacion mas chica que lleva la direccion a hacia la b (sin girar alrededor de b)."""
    a, b = _unit(a), _unit(b)
    eje = np.cross(a, b)
    seno = float(np.linalg.norm(eje))
    coseno = float(np.dot(a, b))
    if seno < 1e-12:
        if coseno > 0:
            return np.eye(3)
        otro = _unit(np.cross(a, [1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.cross(a, [0.0, 1.0, 0.0]))
        K = antisimetrica(otro)
        return np.eye(3) + 2.0 * (K @ K)
    K = antisimetrica(eje / seno)
    angulo_rad = math.atan2(seno, coseno)
    return np.eye(3) + math.sin(angulo_rad) * K + (1.0 - math.cos(angulo_rad)) * (K @ K)


def angulo(a, b):
    """Grados entre dos direcciones."""
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(_unit(a), _unit(b)))))))


def imu_ejes_cmu(v):
    """Un vector de la IMU del L1 en los ejes de CMU (x, -y, -z y 15.1 grados), sin sesgos ni proyecciones."""
    c, s = math.cos(THETA_IMU), math.sin(THETA_IMU)
    x, y, z = float(v[0]), -float(v[1]), -float(v[2])
    return np.array([c * x - s * z, y, s * x + c * z])


def rot_de_proyecciones(z2x, z2y):
    """La rotacion que equivale a las proyecciones de CMU."""
    return rot_entre([-z2x, -z2y, 1.0], [0.0, 0.0, 1.0])


def arriba_de_rpy(roll, pitch):
    """La vertical vista desde el cuerpo con ese rolido y cabeceo (pitch positivo = nariz abajo)."""
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    return np.array([-sp, sr * cp, cr * cp])


def arriba_de_quat_wxyz(q):
    """La vertical vista desde el cuerpo, con el cuaternion en el orden de Unitree (w, x, y, z)."""
    w, x, y, z = (float(v) for v in q)
    return matriz_de_quat((x, y, z, w))[2, :].copy()


def roll_pitch_de_arriba(u):
    """Al reves de arriba_de_rpy: (rolido, cabeceo) en grados."""
    u = _unit(u)
    return math.degrees(math.atan2(u[1], u[2])), math.degrees(math.asin(max(-1.0, min(1.0, -u[0]))))


def transformar_imu_nivelado(giro, acel, cal):
    """La IMU del L1 a 'body' con la rotacion calibrada y sin sesgos. Corrige los tres ejes
    (las proyecciones de CMU solo arreglaban el rumbo)."""
    R = cal["rot_imu"]
    giro_body = R @ (imu_ejes_cmu(giro) - np.array([cal["ang_bias_x"], cal["ang_bias_y"], cal["ang_bias_z"]]))
    acel_body = R @ (imu_ejes_cmu(acel) - np.array([cal["acc_bias_imu_x"], cal["acc_bias_imu_y"], cal["acc_bias_imu_z"]]))
    return giro_body, acel_body


def _matriz(v):
    """De 9 numeros a una rotacion 3x3, o None si no es una rotacion."""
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


# la IMU del L1 esta girada unos 122 grados alrededor de su z respecto de la nube (CMU supone 180).
# Se midio tres veces por separado y coincide en 1 a 3 grados. Es la que se usa si no hay imu_rot.yaml
_CMU = np.array([[math.cos(THETA_IMU), 0.0, math.sin(THETA_IMU)],
                 [0.0, -1.0, 0.0],
                 [math.sin(THETA_IMU), 0.0, -math.cos(THETA_IMU)]])        # imu_ejes_cmu como matriz
ROT_IMU_L1 = R_NUBE @ _rz(-122.0) @ _CMU.T


def completar_calibracion(d, leido=None):
    """Le agrega a la calibracion lo de la nivelacion: rot_imu, el sesgo del acelerometro (acc_bias_imu_*)
    y rot_cuerpo. Si el yaml es viejo, lo saca de los valores de CMU."""
    leido = leido or {}
    R = _matriz(leido["rot_imu"]) if "rot_imu" in leido else None
    d["rot_imu_medida"] = R is not None
    if R is None:
        R = ROT_IMU_L1.copy()
    d["rot_imu"] = R
    if all(("acc_bias_imu_" + eje) in leido for eje in "xyz"):
        for eje in "xyz":
            d["acc_bias_imu_" + eje] = float(leido["acc_bias_imu_" + eje])
    else:
        # CMU guarda (promedio quieto menos g) en sus ejes; con la rotacion, el sesgo es el promedio menos g girada
        promedio = np.array([d["acc_bias_x"], d["acc_bias_y"], d["acc_bias_z"] + G])
        sesgo = promedio - G * (R.T @ np.array([0.0, 0.0, 1.0]))
        for eje, valor in zip("xyz", sesgo):
            d["acc_bias_imu_" + eje] = float(valor)
    R_cuerpo = _matriz(leido["rot_cuerpo"]) if "rot_cuerpo" in leido else None
    d["rot_cuerpo_medida"] = R_cuerpo is not None
    d["rot_cuerpo"] = np.eye(3) if R_cuerpo is None else R_cuerpo
    return d


def leer_calibracion(ruta, ruta_rot=None):
    """Lee la calibracion de 'go2v2 calibrar'. Si falta, usa los valores de CMU. Devuelve (calibracion, se_cargo).
    ruta_rot: la rotacion de la IMU del L1 medida (imu_rot.yaml); si esta, manda."""
    calib = dict(CALIB_DEFECTO)
    leido = {}
    se_cargo = False
    try:
        import yaml
        with open(ruta) as f:
            leido = yaml.safe_load(f) or {}
        if not isinstance(leido, dict):
            raise ValueError("no es un diccionario")
        for k in CALIB_DEFECTO:
            if k in leido:
                calib[k] = float(leido[k])
        se_cargo = True
    except Exception:  # sin archivo o roto: valores de CMU
        leido = {}
    if ruta_rot:
        from . import calib_giro
        R = calib_giro.leer(ruta_rot)
        if R is not None:
            leido["rot_imu"] = R.reshape(-1).tolist()
    return completar_calibracion(calib, leido), se_cargo


def transformar_nube_bytes(datos, n, paso, offsets, caja_x_max=CAJA_X[1], filtro=None, off_t=None):
    """Encargada de pasar la nube cruda a 'body' y sacar los puntos del perro, trabajando directo sobre los bytes.
    Los otros campos (intensity, ring, time) quedan como estan.
    Sin filtro devuelve (bytes, cuantos quedan). Con filtro (la limpieza de go2_sensores) devuelve ademas cuanto se
    corrio la hora, y a la hora de cada punto se le resta eso."""
    crudo = np.frombuffer(datos, dtype=np.uint8, count=n * paso).reshape(n, paso).copy()
    xyz = np.empty((n, 3), np.float64)
    for i, ofs in enumerate(offsets):
        xyz[:, i] = np.ascontiguousarray(crudo[:, ofs:ofs + 4]).view(np.float32)[:, 0]
    p, no_es_perro = transformar_xyz(xyz, caja_x_max)
    no_es_perro &= np.all(np.isfinite(p), axis=1)
    p32 = np.ascontiguousarray(p.astype(np.float32))
    for i, ofs in enumerate(offsets):
        crudo[:, ofs:ofs + 4] = np.ascontiguousarray(p32[:, i]).view(np.uint8).reshape(n, 4)
    if filtro is None:
        crudo = crudo[no_es_perro]
        return crudo.tobytes(), int(no_es_perro.sum())
    # si el filtro es un metodo, su dueno puede ver cuales no eran del perro
    duenio = getattr(filtro, "__self__", None)
    if duenio is not None:
        duenio._sin_perro = no_es_perro
    quedan, corrimiento = filtro(p[no_es_perro])
    indices = np.flatnonzero(no_es_perro)[quedan]
    crudo = crudo[indices]
    if corrimiento > 0.0 and off_t is not None and len(crudo):
        horas = np.ascontiguousarray(crudo[:, off_t:off_t + 4]).view(np.float32)[:, 0] - np.float32(corrimiento)
        crudo[:, off_t:off_t + 4] = np.ascontiguousarray(horas.astype(np.float32)).view(np.uint8).reshape(-1, 4)
    return crudo.tobytes(), int(len(indices)), float(corrimiento)


# Limpieza de la nube antes del SLAM (esta aca y no en otro archivo para que se instale si o si; limpieza.py la
# reexporta). Hace dos cosas:
#   La hora de cada punto: un barrido dura unos 0.07 s, pero a veces llega una nube con puntos de varios segundos
#   y el SLAM salta. De un barrido demasiado largo quedan solo los ultimos puntos.
#   Los reflejos del piso: en el porcelanato el rayo rebota y el punto aparece debajo del piso. Lejos del perro
#   (mas de 1.2 m) lo que esta debajo del piso se saca. Cerca se deja, para ver escaleras que bajan o huecos.

PISO_NOMINAL = -0.41       # donde esta el piso en 'body' con el perro de pie


def ventana_tiempo(tt, largo=0.11, max_barrido=0.15):
    """tt es la hora de cada punto. Devuelve (cuales quedan, cuanto correr la hora de la nube).
    Si el barrido es normal quedan todos; si es demasiado largo quedan solo los ultimos 'largo' segundos."""
    tt = np.asarray(tt, np.float64)
    validos = np.isfinite(tt) & (tt >= -1e-4) & (tt < 30.0)
    if not validos.any():
        return validos, 0.0
    ultima = float(tt[validos].max())
    if ultima <= max_barrido:
        return validos, 0.0
    corrimiento = ultima - largo
    return validos & (tt >= corrimiento), corrimiento


def _arriba_rp(roll, pitch):
    """La vertical vista desde el cuerpo (pitch positivo = nariz abajo)."""
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    return np.array([-sp, sr * cp, cr * cp])


class Reflejos(object):
    """Encargado de sacar los reflejos: puntos debajo del piso lejos del perro. Tambien va midiendo el piso."""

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
        """p son los puntos en 'body' sin el perro; rpy la postura del cuerpo (o None).
        Devuelve cuales quedan. Inclinado mas de incl_max (una escalera) no saca nada."""
        n = len(p)
        quedan = np.ones(n, bool)
        self.n_nubes += 1
        if n == 0 or rpy is None or abs(rpy[0]) > self.incl_max or abs(rpy[1]) > self.incl_max:
            self.n_sin_filtro += 1
            return quedan
        arriba = _arriba_rp(rpy[0], rpy[1])
        altura = p @ arriba                              # altura nivelada, desde el L1
        horizontal = p - np.outer(altura, arriba)
        distancia = np.hypot(np.hypot(horizontal[:, 0], horizontal[:, 1]), horizontal[:, 2])
        # el piso: los puntos cerca del perro, alrededor de donde deberia estar
        del_piso = (distancia > self.anillo[0]) & (distancia < self.anillo[1]) & (np.abs(altura - self.piso) < self.banda)
        if int(del_piso.sum()) >= self.min_piso:
            piso_medido = float(np.median(altura[del_piso]))
            if abs(piso_medido - PISO_NOMINAL) < 0.2:
                self.piso += 0.5 * (piso_medido - self.piso)
        limite = self.piso - (self.margen + self.margen_k * distancia)
        reflejo = (distancia > self.desde) & (altura < limite)
        self.n_sacados += int(reflejo.sum())
        quedan &= ~reflejo
        return quedan

    def estado(self):
        info = {"piso": round(self.piso, 3), "sacados_por_nube": round(self.n_sacados / max(1, self.n_nubes), 1),
                "sin_filtro": self.n_sin_filtro}
        self.n_sacados = self.n_nubes = self.n_sin_filtro = 0
        return info
