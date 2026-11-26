"""01/11 tarde: codigos ARUCO con la camara de la cara del Go2 (sin ROS: se prueba solo, pruebas/prueba_aruco.py).

  PUESTOS (go2_aruco): ID 0 = DOCKING (al final se acuesta), ID 1 = ESCALERA (al final se sienta). Se acerca mirando el
  codigo (Servo), gira 180 (giro_hacia) y retrocede hasta dejar la cola cerca del codigo (Retroceso).
  (La marcha de escaleras de Unitree no existe en el firmware 1.1.x: la subida de escaleras esta dentro de FreeWalk.)
  Diccionario DICT_4X4_50, codigos de 15 cm (los PDF de 'aruco_0-3_15cm_carta.pdf').

La camara: la de la cara del Go2 (servicio 'videohub' de Unitree, una foto JPEG por pedido). Intrinsecas calibradas de
go2_ros2_sdk (1280x720 y 1920x1080, con distorsion); 'go2v2 calibrar-camara D' las corrige con un codigo a D m.
Marcos: OpenCV da el codigo en la camara (x derecha, y abajo, z adelante); aca todo pasa al marco del L1
(/state_estimation: x adelante, y izquierda, z arriba). La camara esta 3.8 cm delante y 9 cm arriba del L1 (URDF).
"""
import math

import numpy as np

ID_BASE, ID_ESCALERA = 0, 1
LADO_M = 0.15                      # m: lado del cuadro negro impreso
DICCIONARIO = "DICT_4X4_50"
# camara de la cara del Go2 (go2_ros2_sdk, calibrada): ancho -> (fx, fy, cx, cy, distorsion k1 k2 p1 p2 k3)
INTRINSECAS = {1280: (864.39938, 863.73849, 639.19798, 373.28118, (-0.35463, 0.102054, -0.001614, -0.001249, 0.0)),
               1920: (1310.77826, 1320.25059, 1018.71143, 637.37672, (-0.415971, 0.158898, -0.015395, -0.008031, 0.0))}
# la camara respecto del L1 (URDF del Go2: front_camera (0.327, 0, 0.043) y el L1 (0.289, 0, -0.047) desde el cuerpo)
CAM = dict(dx=0.038, dy=0.0, dz=0.090, cabeceo=0.0)      # m, m, m, rad (+ = mira hacia abajo)
# optico (x der, y abajo, z adelante) -> L1 (x adelante, y izq, z arriba)
_OPT = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def intrinsecas(ancho, alto, cal=None):
    """-> K (3x3), D (5,) para una imagen de ancho x alto. cal (dict de 'go2v2 calibrar-camara') manda si es de ese
    ancho; si no, la de la tabla mas parecida escalada."""
    if cal and int(cal.get("ancho", 0)) == int(ancho):
        fx, fy, cx, cy, d = cal["fx"], cal["fy"], cal["cx"], cal["cy"], cal["dist"]
    else:
        base = min(INTRINSECAS, key=lambda w: abs(w - ancho))
        fx, fy, cx, cy, d = INTRINSECAS[base]
        s = float(ancho) / base
        sy = float(alto) / (base * 9.0 / 16.0)
        fx, cx, fy, cy = fx * s, cx * s, fy * sy, cy * sy
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]), np.asarray(d, np.float64)


def rot_cam(cabeceo=None):
    """Rotacion optico -> marco del L1, con la camara mirando 'cabeceo' rad hacia abajo."""
    p = CAM["cabeceo"] if cabeceo is None else cabeceo
    c, s = math.cos(p), math.sin(p)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]) @ _OPT


class Detector(object):
    """Detecta los codigos y su pose (OpenCV 4.5 de Ubuntu 22.04 o >= 4.7: las dos APIs de aruco)."""

    def __init__(self, diccionario=DICCIONARIO, lado=LADO_M):
        import cv2
        if not hasattr(cv2, "aruco"):
            raise ImportError("OpenCV %s sin el modulo aruco (pip3 install opencv-contrib-python-headless)"
                              % cv2.__version__)
        self.cv2 = cv2
        A = cv2.aruco
        d = getattr(A, diccionario)
        self.dic = A.getPredefinedDictionary(d) if hasattr(A, "getPredefinedDictionary") else A.Dictionary_get(d)
        try:
            self.par = A.DetectorParameters()
        except (AttributeError, TypeError, cv2.error):
            self.par = A.DetectorParameters_create()
        try:
            self.par.cornerRefinementMethod = A.CORNER_REFINE_SUBPIX
        except AttributeError:
            pass
        self.det = A.ArucoDetector(self.dic, self.par) if hasattr(A, "ArucoDetector") else None
        self.lado = float(lado)
        h = self.lado / 2.0
        # orden de las esquinas de aruco: arriba-izq, arriba-der, abajo-der, abajo-izq -> z del codigo sale hacia la camara
        self.obj = np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]], np.float64)

    def detectar(self, gris):
        """Imagen en grises -> [(id, esquinas (4, 2))]."""
        if self.det is not None:
            esq, ids, _ = self.det.detectMarkers(gris)
        else:
            esq, ids, _ = self.cv2.aruco.detectMarkers(gris, self.dic, parameters=self.par)
        if ids is None:
            return []
        return [(int(i), np.asarray(c, np.float64).reshape(4, 2)) for i, c in zip(np.asarray(ids).ravel(), esq)]

    def pose(self, esquinas, K, D):
        """-> (R (3x3), t (3,)) del codigo en el marco optico de la camara, o None."""
        cv2 = self.cv2
        flag = getattr(cv2, "SOLVEPNP_IPPE_SQUARE", cv2.SOLVEPNP_ITERATIVE)
        ok, rvec, tvec = cv2.solvePnP(self.obj, np.asarray(esquinas, np.float64).reshape(4, 1, 2), K, D, flags=flag)
        if not ok:
            return None
        R, _ = cv2.Rodrigues(rvec)
        return R, np.asarray(tvec, np.float64).ravel()


def en_l1(R_c, t_c, cam=None):
    """Pose del codigo (optico) -> (centro (3,), normal horizontal (2,) que sale del codigo hacia el perro), marco del L1."""
    cam = cam or CAM
    Rs = rot_cam(cam.get("cabeceo", 0.0))
    p = np.array([cam["dx"], cam["dy"], cam["dz"]]) + Rs @ np.asarray(t_c, np.float64)
    n = (Rs @ np.asarray(R_c, np.float64))[:, 2]
    nh = n[:2]
    L = float(np.hypot(nh[0], nh[1]))
    return p, (nh / L if L > 1e-6 else np.array([-1.0, 0.0]))


def a_mapa(p_l1, n_l1, pos, R_mapa):
    """Del marco del L1 al mapa con la pose del SLAM (pos (3,), R (3x3) del L1)."""
    p = np.asarray(pos, np.float64) + R_mapa @ np.asarray(p_l1, np.float64)
    n = R_mapa[:2, :2] @ np.asarray(n_l1, np.float64)
    L = float(np.hypot(n[0], n[1]))
    return p, n / max(L, 1e-9)


def de_mapa(p_mapa, n_mapa, pos, yaw):
    """Del mapa al marco del L1 (solo el plano: x, y y el rumbo) -> (p (2,), n (2,))."""
    c, s = math.cos(yaw), math.sin(yaw)
    d = np.asarray(p_mapa[:2], np.float64) - np.asarray(pos[:2], np.float64)
    Rt = np.array([[c, s], [-s, c]])
    return Rt @ d, Rt @ np.asarray(n_mapa[:2], np.float64)


def quat_a_R(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Servo(object):
    """El tramo final del docking: la CAMARA a 'dist' m delante del codigo, sobre su normal, mirandolo de frente.
    paso(p, n) con el codigo en el marco del L1 (p (2,), n (2,) hacia el perro) -> (vx, vy, wz, listo). Velocidades del
    CUERPO (las de Move). Girar mueve la camara de costado (esta 'brazo' m delante del centro): se descuenta del vy.
    Si el codigo se va al borde de la imagen (> 'rumbo_max'), no gira hacia el lado que lo sacaria."""

    def __init__(self, dist=0.40, v_max=0.15, vy_max=0.12, w_max=0.40, k=0.9, k_w=1.2, tol=0.04,
                 tol_giro=math.radians(5.0), brazo=0.338, rumbo_max=math.radians(25.0), v_min=0.05, cam=None):
        self.dist, self.v_max, self.vy_max, self.w_max = dist, v_max, vy_max, w_max
        self.k, self.k_w, self.tol, self.tol_giro, self.brazo = k, k_w, tol, tol_giro, brazo
        self.rumbo_max, self.v_min = rumbo_max, v_min
        self.cam = cam or CAM

    def errores(self, p, n):
        """-> (error de la camara (2,) en el marco del L1, error de rumbo (rad, + = girar a la izquierda))."""
        obj = np.asarray(p[:2], np.float64) + self.dist * np.asarray(n, np.float64)
        e = obj - np.array([self.cam["dx"], self.cam["dy"]])
        return e, math.atan2(-n[1], -n[0])

    def paso(self, p, n):
        e, eg = self.errores(p, n)
        wz = max(-self.w_max, min(self.w_max, self.k_w * eg))
        rumbo = math.atan2(p[1] - self.cam["dy"], p[0] - self.cam["dx"])
        if rumbo > self.rumbo_max:
            wz = max(wz, 0.0)            # el codigo a la izquierda: girar a la derecha lo sacaria de la imagen
        elif rumbo < -self.rumbo_max:
            wz = min(wz, 0.0)
        vx = self.k * e[0]
        vy = self.k * e[1] - wz * self.brazo
        # avance y costado juntos (la direccion no cambia al recortar)
        f = min(1.0, self.v_max / max(abs(vx), 1e-9), self.vy_max / max(abs(vy), 1e-9))
        vx, vy = vx * f, vy * f
        listo = float(np.hypot(e[0], e[1])) < self.tol and abs(eg) < self.tol_giro
        if listo:
            return 0.0, 0.0, 0.0, True
        v = math.hypot(vx, vy)
        if float(np.hypot(e[0], e[1])) >= self.tol and 1e-6 < v < self.v_min:
            vx, vy = vx * self.v_min / v, vy * self.v_min / v       # mas despacio el Go2 pisa en el sitio
        if abs(eg) < self.tol_giro:
            wz = 0.0
        return vx, vy, wz, False


def envolver(a):
    return math.atan2(math.sin(a), math.cos(a))


class Retroceso(object):
    """01/11 tarde (2): despues de girar (la cola hacia el codigo), RETROCEDE hasta que el centro del cuerpo queda a
    'dist_centro' m del codigo sobre su normal, derecho. Ya no lo ve (la camara mira para el otro lado): usa donde quedo
    el codigo en el mapa (mediana de las vistas de cerca) y la pose del SLAM. paso(M, n, centro, yaw) -> (vx, vy, wz,
    listo); M, n, centro en el mapa (2D), n = normal del codigo (hacia el perro)."""

    def __init__(self, dist_centro=0.60, v_max=0.12, vy_max=0.08, w_max=0.3, k=1.0, k_w=1.2, tol=0.03,
                 tol_giro=math.radians(4.0), v_min=0.05):
        self.dist_centro, self.v_max, self.vy_max, self.w_max = dist_centro, v_max, vy_max, w_max
        self.k, self.k_w, self.tol, self.tol_giro, self.v_min = k, k_w, tol, tol_giro, v_min

    def errores(self, M, n, centro, yaw):
        obj = np.asarray(M[:2], np.float64) + self.dist_centro * np.asarray(n[:2], np.float64)
        d = obj - np.asarray(centro[:2], np.float64)
        c, s = math.cos(yaw), math.sin(yaw)
        e = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])        # en el marco del cuerpo
        return e, envolver(math.atan2(n[1], n[0]) - yaw)                  # mirar para el lado de la normal

    def paso(self, M, n, centro, yaw):
        e, eg = self.errores(M, n, centro, yaw)
        if float(np.hypot(e[0], e[1])) < self.tol and abs(eg) < self.tol_giro:
            return 0.0, 0.0, 0.0, True
        vx, vy = self.k * e[0], self.k * e[1]
        f = min(1.0, self.v_max / max(abs(vx), 1e-9), self.vy_max / max(abs(vy), 1e-9))
        vx, vy = vx * f, vy * f
        v = math.hypot(vx, vy)
        if float(np.hypot(e[0], e[1])) >= self.tol and 1e-6 < v < self.v_min:
            vx, vy = vx * self.v_min / v, vy * self.v_min / v
        wz = 0.0 if abs(eg) < self.tol_giro else max(-self.w_max, min(self.w_max, self.k_w * eg))
        return vx, vy, wz, False


def giro_hacia(yaw_obj, yaw, w_max=0.6, k=1.2, w_min=0.25, tol=math.radians(4.0)):
    """Girar en el sitio hacia yaw_obj -> (wz, listo)."""
    e = envolver(yaw_obj - yaw)
    if abs(e) < tol:
        return 0.0, True
    w = max(-w_max, min(w_max, k * e))
    if abs(w) < w_min:
        w = math.copysign(w_min, e)
    return w, False


class Promedio(object):
    """Donde esta un codigo en el mapa: mediana de las ultimas vistas (una vista sola de lejos puede tener 10 cm)."""

    def __init__(self, n=15):
        self.n = n
        self.p, self.nn, self.t = [], [], []

    def agregar(self, t, p, n):
        self.p.append(np.asarray(p, np.float64))
        self.nn.append(np.asarray(n, np.float64))
        self.t.append(float(t))
        if len(self.p) > self.n:
            self.p.pop(0), self.nn.pop(0), self.t.pop(0)

    def valor(self):
        if not self.p:
            return None
        p = np.median(np.array(self.p), axis=0)
        n = np.median(np.array(self.nn), axis=0)
        L = float(np.hypot(n[0], n[1]))
        return p, n / max(L, 1e-9), self.t[-1]

    def borrar(self):
        self.p, self.nn, self.t = [], [], []
