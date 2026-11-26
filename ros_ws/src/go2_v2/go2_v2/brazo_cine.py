"""19/11 go2_brazo: cinematica del myCobot 280 M5 (sin ROS, numpy).

La cadena es la del URDF oficial de Elephant Robotics (mycobot_280_m5.urdf), la misma que usa
~/mycobot_quest_ros2/kinematics.py: aca va escrita como tabla para no depender del archivo. Los angulos
de pymycobot (get_angles / send_angles, grados) son los de las articulaciones del URDF, en orden.

Marcos:
  'brazo'  = base del myCobot (g_base): z arriba, x hacia donde mira la articulacion 1 en cero.
  'brida'  = joint6_flange (la punta). En la pose cero su eje z apunta a +x del brazo.
  'camara' = la webcam en la punta: marco OPTICO (z hacia adelante, x a la derecha de la imagen, y abajo).
             Por defecto el eje optico es el z de la brida (T_BRIDA_CAM); 'go2v2 brazo calibrar' mide el
             giro de la imagen alrededor del eje optico y la escala (fx) y los guarda.
  'base_link' del perro: el brazo va montado en el lomo con montaje_xyz / montaje_yaw.
"""
import math

import numpy as np

# (xyz, rpy, revoluta?) de cada articulacion del URDF, desde g_base hasta la brida
_CADENA = [
    ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), False),          # g_base_to_joint1 (fija)
    ((0.0, 0.0, 0.13156), (0.0, 0.0, 0.0), True),       # joint2_to_joint1   = J1 (giro de la base)
    ((0.0, 0.0, 0.0), (0.0, 1.5708, -1.5708), True),    # joint3_to_joint2   = J2 (hombro)
    ((-0.1104, 0.0, 0.0), (0.0, 0.0, 0.0), True),       # joint4_to_joint3   = J3 (codo)
    ((-0.096, 0.0, 0.06462), (0.0, 0.0, -1.5708), True),  # joint5_to_joint4 = J4 (muneca 1)
    ((0.0, -0.07318, 0.0), (1.5708, -1.5708, 0.0), True),  # joint6_to_joint5 = J5 (muneca 2)
    ((0.0, 0.0456, 0.0), (-1.5708, 0.0, 0.0), True),    # joint6output_to_joint6 = J6 (brida)
]
# limites de pymycobot (grados) con 2 grados de margen
Q_MIN = np.array([-166.0, -133.0, -148.0, -143.0, -153.0, -178.0])
Q_MAX = np.array([166.0, 133.0, 148.0, 143.0, 158.0, 178.0])
NOMBRES = ["joint2_to_joint1", "joint3_to_joint2", "joint4_to_joint3", "joint5_to_joint4",
           "joint6_to_joint5", "joint6output_to_joint6"]

# POSES (grados). 'plegado': compacto sobre el lomo (camara mirando adelante, bajo: no mueve el centro de masa).
# 'cuello': erguido como una cabeza, la camara adelante a ~30 cm de alto
POSES = {
    "plegado": [0.0, -90.0, -125.0, -115.0, 0.0, 0.0],   # todo a < 14 cm del lomo, camara adelante
    "cero": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "cuello": [0.0, -60.0, 0.0, 55.0, 0.0, 0.0],          # camara a ~30 cm, 23 cm adelante, mirando al frente
}


def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def T_de(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def inv_T(T):
    R, p = T[:3, :3], T[:3, 3]
    return T_de(R.T, -R.T @ p)


_ORIGENES = [T_de(rpy(*r), x) for x, r, _ in _CADENA]
_REV = [rev for _, _, rev in _CADENA]


def fk_todo(q_deg):
    """-> (T_brida 4x4, puntos 3D de cada articulacion (7,3)) en el marco 'brazo'."""
    q = np.radians(np.asarray(q_deg, float))
    T = np.eye(4)
    pts = [T[:3, 3].copy()]
    k = 0
    for O, rev in zip(_ORIGENES, _REV):
        T = T @ O
        if rev:
            T = T @ T_de(rot_z(q[k]), np.zeros(3))
            k += 1
        pts.append(T[:3, 3].copy())
    return T, np.array(pts)


def fk(q_deg):
    return fk_todo(q_deg)[0]


class Camara(object):
    """Modelo pinhole de la webcam y donde va en la brida."""

    def __init__(self, ancho=640, alto=480, hfov_deg=68.0, roll_deg=0.0, fx_escala=1.0,
                 offset=(0.0, 0.0, 0.025), girar_imagen=0):
        self.w, self.h = int(ancho), int(alto)
        self.fx = fx_escala * (self.w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        self.fy = self.fx
        self.cx, self.cy = self.w / 2.0, self.h / 2.0
        self.roll = math.radians(roll_deg)
        self.offset = np.asarray(offset, float)
        self.girar_imagen = int(girar_imagen)     # 0/90/180/270 (como esta pegada la camara)
        self._armar()

    def _armar(self):
        # optico: eje z = el z de la brida. El giro alrededor del eje se fija con la pose 'cuello' (camara mirando
        # adelante): ahi la imagen queda derecha (x de la imagen = derecha del perro, y = abajo). 'roll' / 'girar_imagen'
        # lo corrigen si la camara esta pegada girada ('go2v2 brazo calibrar' lo mide)
        R_bf = fk(POSES["cuello"])[:3, :3]
        R_cuello = np.column_stack([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
        R = R_bf.T @ R_cuello
        # el eje z de R tiene que ser el z de la brida (la camara mira por la brida): se proyecta por las dudas
        R = R @ rot_z(self.roll + math.radians(self.girar_imagen))
        self.T_brida_cam = T_de(R, self.offset)

    def poner_roll(self, roll_deg):
        self.roll = math.radians(roll_deg)
        self._armar()

    @property
    def K(self):
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    def pose(self, q_deg):
        """T 'brazo' <- 'camara' (optico)."""
        return fk(q_deg) @ self.T_brida_cam

    def proyectar(self, T_cam, p):
        """Punto(s) 3D en 'brazo' -> pixel (u, v) y profundidad. p: (3,) o (n,3)."""
        P = np.atleast_2d(np.asarray(p, float))
        Tc = inv_T(T_cam)
        pc = (Tc[:3, :3] @ P.T).T + Tc[:3, 3]
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.fx * pc[:, 0] / z + self.cx
            v = self.fy * pc[:, 1] / z + self.cy
        return u, v, z

    def rayo(self, T_cam, u, v):
        """Pixel -> (origen, direccion unitaria) en 'brazo'."""
        d = np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0])
        d = T_cam[:3, :3] @ (d / np.linalg.norm(d))
        return T_cam[:3, 3].copy(), d


class Montaje(object):
    """Donde va el brazo en el lomo del perro: T base_link <- brazo."""

    def __init__(self, xyz=(-0.05, 0.0, 0.06), yaw_deg=0.0):
        self.T = T_de(rot_z(math.radians(yaw_deg)), np.asarray(xyz, float))
        self.T_inv = inv_T(self.T)

    def a_brazo(self, T_mapa_base, p_mapa):
        """Punto del mapa -> marco del brazo (T_mapa_base: pose 4x4 de base_link en el mapa)."""
        T = self.T_inv @ inv_T(T_mapa_base)
        return T[:3, :3] @ np.asarray(p_mapa, float) + T[:3, 3]

    def a_mapa(self, T_mapa_base, p_brazo):
        T = T_mapa_base @ self.T
        return T[:3, :3] @ np.asarray(p_brazo, float) + T[:3, 3]


class Mirar(object):
    """IK de 'mirar a un punto': el eje optico apunta al punto, la imagen derecha (sin rolido), la camara cerca de
    donde se pide y TODO el brazo por encima del lomo (z_min) y lejos de los limites. Levenberg-Marquardt numerico
    en grados (6 articulaciones: ~1-3 ms)."""

    def __init__(self, camara, z_min=0.04, x_min=-0.12, w_dir=1.0, w_roll=0.15, w_pos=1.2, w_suave=2e-5,
                 w_reposo=4e-6, reposo=None):
        self.cam = camara
        self.z_min, self.x_min = z_min, x_min
        self.w_dir, self.w_roll, self.w_pos = w_dir, w_roll, w_pos
        self.w_suave, self.w_reposo = w_suave, w_reposo
        self.reposo = np.asarray(POSES["cuello"] if reposo is None else reposo, float)
        self._pesos_reposo = np.array([0.0, 1.0, 1.0, 1.0, 12.0, 6.0])

    def residuo(self, q, p, c_pref, q0):
        T_bf, pts = fk_todo(q)
        Tc = T_bf @ self.cam.T_brida_cam
        c, z, x = Tc[:3, 3], Tc[:3, 2], Tc[:3, 0]
        d = p - c
        n = np.linalg.norm(d)
        d = d / n if n > 1e-6 else z
        r = [self.w_dir * (z - d) * 3.0,                               # el eje optico hacia el punto
             [self.w_roll * float(x[2])],                              # imagen derecha
             ]
        if c_pref is not None:
            r.append(self.w_pos * (c - c_pref))
        # seguridad: articulaciones 2..7 por encima del lomo y no detras del brazo (patas traseras / cola)
        zz = pts[2:, 2]
        r.append(4.0 * np.minimum(0.0, zz - self.z_min))
        r.append(2.0 * np.minimum(0.0, pts[2:, 0] - self.x_min))
        r.append(4.0 * np.minimum(0.0, c[2] - (self.z_min + 0.03)))
        r.append(math.sqrt(self.w_suave) * (q - q0))
        # el giro lo hace la BASE (J1) y la muneca J5/J6 queda derecha: sin esto J1 y J5 se reparten el giro y
        # el brazo 'salta' de una solucion a otra siguiendo a alguien (medido: 32 grados de un ciclo al siguiente)
        r.append(math.sqrt(self.w_reposo) * self._pesos_reposo * (q - self.reposo))
        return np.concatenate([np.atleast_1d(np.asarray(v, float)) for v in r])

    def resolver(self, p, q0, c_pref=None, iters=25, w_pos=None):
        """p: punto a mirar (marco 'brazo'); q0: angulos actuales (grados); c_pref: donde quiero la camara o None.
        Prueba desde los angulos actuales y desde el 'cuello' girado hacia el punto (si el punto quedo atras o muy al
        costado, el LM solo no lo encuentra) y se queda con el mejor. -> (q grados, error de apuntado grados)."""
        p = np.asarray(p, float)
        q0 = np.clip(np.asarray(q0, float), Q_MIN, Q_MAX)
        w_guardado = self.w_pos
        if w_pos is not None:
            self.w_pos = w_pos           # asomarse: la camara TIENE que ir a donde se pide (la base del paralaje)
        try:
            return self._resolver(p, q0, c_pref, iters)
        finally:
            self.w_pos = w_guardado

    def _resolver(self, p, q0, c_pref, iters):
        mejor = None
        semillas = [q0]
        pan = math.degrees(math.atan2(p[1] + 0.065, p[0]))       # el brazo tiene 6.5 cm de corrimiento lateral
        if abs(pan) < 166.0:
            s2 = self.reposo.copy()
            s2[0] = pan
            semillas.append(s2)
            s3 = q0.copy()
            s3[0] = pan
            semillas.append(s3)
        for s0 in semillas:
            q, c = self._lm(p, np.clip(s0, Q_MIN, Q_MAX), c_pref, q0, iters)
            if mejor is None or c < mejor[1]:
                mejor = (q, c)
            if self.error_apuntado(q, p) < 2.0 and s0 is q0:
                break
        return mejor[0], self.error_apuntado(mejor[0], p)

    def _lm(self, p, q, c_pref, q0, iters):
        r = self.residuo(q, p, c_pref, q0)
        costo, lam = r @ r, 1e-2
        h = 0.05
        for _ in range(iters):
            J = np.empty((len(r), 6))
            for i in range(6):
                dq = np.zeros(6)
                dq[i] = h
                J[:, i] = (self.residuo(q + dq, p, c_pref, q0) - r) / h
            H, g = J.T @ J, J.T @ r
            mejoro = False
            for _ in range(6):
                q_n = np.clip(q - np.linalg.solve(H + lam * (np.diag(np.diag(H)) + 1e-6 * np.eye(6)), g),
                              Q_MIN, Q_MAX)
                r_n = self.residuo(q_n, p, c_pref, q0)
                c_n = r_n @ r_n
                if c_n < costo:
                    paso = costo - c_n
                    q, r, costo, mejoro = q_n, r_n, c_n, True
                    lam = max(lam / 3.0, 1e-6)
                    break
                lam *= 4.0
            if not mejoro or paso < 1e-9:
                break
        return q, costo

    def error_apuntado(self, q, p):
        Tc = self.cam.pose(q)
        d = np.asarray(p, float) - Tc[:3, 3]
        d /= max(np.linalg.norm(d), 1e-9)
        return math.degrees(math.acos(max(-1.0, min(1.0, float(Tc[:3, 2] @ d)))))


def seguro(q_deg, z_min=0.04, x_min=-0.12):
    """True si todo el brazo queda por encima del lomo y no se mete hacia atras."""
    _, pts = fk_todo(q_deg)
    return bool(np.all(pts[2:, 2] >= z_min - 1e-3) and np.all(pts[2:, 0] >= x_min - 1e-3))
