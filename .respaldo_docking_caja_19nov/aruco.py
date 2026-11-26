"""01/11 tarde: codigos ARUCO con la camara de la cara del Go2 (sin ROS: se prueba solo, pruebas/prueba_aruco.py).

  PUESTOS (go2_aruco): ID 0 = DOCKING (al final se acuesta), ID 1 = ESCALERA (al final se sienta). Se pone delante del
  codigo, lo mira quieto, gira 180 y retrocede hasta dejar la cola cerca del codigo (todo con Ajuste: por tandas, a
  velocidades que el Go2 SI camina).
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


def envolver(a):
    return math.atan2(math.sin(a), math.cos(a))


class Ajuste(object):
    """01/11 tarde (4): llevar el CENTRO del cuerpo a un punto y un rumbo con el Go2, que NO anda despacio: por debajo de
    ~0.2 m/s pisa en el sitio sin avanzar (guardian_logica: v_min_caminar) y por debajo de ~0.25 rad/s casi no gira. El
    servo de antes (Servo / Retroceso) mandaba 5-15 cm/s para los ultimos cm y pedia 4 cm / 5 grados: el perro se quedaba
    pisando delante del codigo para siempre ("veo el codigo: me acerco" y nada mas, en el perro de verdad).
    Por TANDAS: 1) GIRA si el rumbo esta fuera de 'tol_giro', a una velocidad que si gira (>= w_min) y corta un poco antes
    (lo que sigue girando mientras frena); 2) CAMINA si el punto esta fuera de 'tol', a una que si camina (>= v_min), y
    corta antes igual; 3) QUIETO 'asentar' s y mide otra vez. Si no quedo, otra tanda. Un error chico (menos de lo que
    recorre mientras frena) se corrige con un EMPUJON de 'empujon' s a v_min: si no lo movio, el siguiente dura mas; si
    se paso, menos (aprende cuanto arranca este perro en este piso). Despues de 'tandas' acepta si quedo en tol_final.
    paso(t, e, eg) -> (vx, vy, wz, estado). e = (adelante, izquierda) m que le faltan al centro EN EL MARCO DEL CUERPO;
    eg = rad que le falta girar (+ = izquierda). Velocidades del CUERPO (las de Move). estado: 'gira', 'camina',
    'quieto' (asentando), 'listo' (dentro de tol), 'aceptado' (dentro de tol_final al acabar las tandas) o 'no'."""

    def __init__(self, tol=0.03, tol_giro=math.radians(3.0), tol_final=0.06, tol_giro_final=math.radians(6.0),
                 v_min=0.22, v_max=0.30, w_min=0.30, w_max=0.60, k=1.0, k_w=1.2, anticipo=0.20, anticipo_giro=0.20,
                 asentar=0.6, pausa=0.3, empujon=0.30, empujon_giro=0.25, tandas=8, solo_giro=False, asentar_max=2.5,
                 giro_caminando=0.0):
        self.tol, self.tol_giro, self.tol_final, self.tol_giro_final = tol, tol_giro, tol_final, tol_giro_final
        # 01/11 noche: 'asentar_max' = cuanto espera como mucho a que deje de moverse (antes fijo 2.5 s);
        # 'giro_caminando' (rad) = con menos error de rumbo que esto y algo de distancia, CAMINA Y GIRA a la vez (antes
        # giraba en el sitio, paraba, asentaba y recien caminaba: dos tandas). Caminando el Go2 sigue cualquier giro chico.
        self.asentar_max, self.giro_caminando = asentar_max, giro_caminando
        self.v_min, self.v_max, self.w_min, self.w_max, self.k, self.k_w = v_min, v_max, w_min, w_max, k, k_w
        self.anticipo, self.anticipo_giro, self.asentar, self.pausa = anticipo, anticipo_giro, asentar, pausa
        self.empujon, self.empujon_giro, self.tandas, self.solo_giro = empujon, empujon_giro, tandas, solo_giro
        # aprendido (sigue entre puestos: mismo perro, mismo piso): escala de los empujones y del 'anticipo'
        self.k_emp, self.k_emp_g, self.k_ant, self.k_ant_g = 1.0, 1.0, 1.0, 1.0
        self.reiniciar()

    def reiniciar(self):
        self.modo, self.t_modo, self.tanda, self.fin = None, None, 0, None
        self.e0, self.g0, self.chico, self.modo_previo, self.hq = None, None, False, None, []

    def _empezar(self, modo, t, e, eg):
        self.modo, self.t_modo = modo, t
        self.e0, self.g0 = np.array(e, np.float64), float(eg)
        if modo == "gira":
            self.chico = abs(eg) <= self.w_min * self.anticipo_giro * self.k_ant_g + self.tol_giro
        elif modo == "camina":
            self.chico = float(np.hypot(e[0], e[1])) <= self.v_min * self.anticipo * self.k_ant + self.tol

    def _aprender(self, e, eg):
        """Al terminar un tramo (quieto): cuanto se movio contra lo que hacia falta. Empujon (error chico): si casi no se
        movio, el proximo dura mas; si se paso, menos. Tramo largo: si se paso (siguio de largo al frenar), corta antes
        la proxima vez; si quedo corto, corta mas tarde. Asi se ajusta solo al perro y al piso."""
        if self.e0 is None:
            return
        if self.modo_previo == "gira":
            hizo, falta = abs(self.g0) - self._resto_giro(eg), abs(self.g0)
            emp, ant, tol = "k_emp_g", "k_ant_g", self.tol_giro
        else:
            d0 = float(np.hypot(self.e0[0], self.e0[1]))
            if d0 < 1e-6:
                return
            hizo, falta = float(np.dot(self.e0 - e, self.e0 / d0)), d0
            emp, ant, tol = "k_emp", "k_ant", self.tol
        if self.chico:
            r = hizo / falta if falta > 1e-9 else 1.0
            if r < 0.35:
                setattr(self, emp, min(4.0, getattr(self, emp) * 1.6))      # casi no se movio: empujar mas
            elif r > 1.6:
                setattr(self, emp, max(0.4, getattr(self, emp) * 0.7))      # se paso: empujar menos
        else:
            sobra = hizo - falta                                           # > 0: se paso
            if sobra > tol:
                setattr(self, ant, min(3.0, getattr(self, ant) * 1.3))
            elif sobra < -2.0 * tol:
                setattr(self, ant, max(0.5, getattr(self, ant) * 0.8))

    def _resto_giro(self, eg):
        """Lo que falta girar para el lado con que empezo el tramo (< 0 = se paso). Con ~180 grados el signo del error
        salta con el ruido: eso no es pasarse."""
        lado = math.copysign(1.0, self.g0)
        return lado * eg if abs(eg) < 0.5 * math.pi or eg * lado > 0 else 2.0 * math.pi - abs(eg)

    def paso(self, t, e, eg):
        e = np.zeros(2) if self.solo_giro else np.asarray(e, np.float64)[:2]
        eg = float(eg)
        d = float(np.hypot(e[0], e[1]))
        if self.fin is not None:
            return 0.0, 0.0, 0.0, self.fin
        if self.modo is None:                                        # evaluar (al empezar y despues de asentar)
            if d <= self.tol and abs(eg) <= self.tol_giro:
                self.fin = "listo"
                return 0.0, 0.0, 0.0, self.fin
            if self.tanda >= self.tandas:
                self.fin = "aceptado" if d <= self.tol_final and abs(eg) <= self.tol_giro_final else "no"
                return 0.0, 0.0, 0.0, self.fin
            self.tanda += 1
            # caminar girando solo en un tramo LARGO (en un empujon corto casi no gira: quedaba el rumbo sin corregir)
            largo = d > self.v_min * self.anticipo * self.k_ant + self.tol
            gira = abs(eg) > self.tol_giro and not (largo and abs(eg) <= self.giro_caminando)
            self._empezar("gira" if gira else "camina", t, e, eg)
        el = t - self.t_modo
        if self.modo == "gira":
            w = max(self.w_min, min(self.w_max, self.k_w * abs(eg)))
            # gira siempre para el lado con que empezo (con 180 el signo del error salta con el ruido) y 'se paso' es
            # cruzar el rumbo cerca, no el salto de +-180
            lado = math.copysign(1.0, self.g0)
            falta = self._resto_giro(eg)
            pasado = falta <= 0.0
            if self.chico:
                cortar = pasado or el >= self.empujon_giro * self.k_emp_g
            else:
                cortar = (pasado or falta <= w * self.anticipo_giro * self.k_ant_g
                          or el > 2.0 * abs(self.g0) / self.w_min + 1.0)
            if not cortar:
                return 0.0, 0.0, lado * max(self.w_min, min(self.w_max, self.k_w * falta)), "gira"
            self.modo_previo, self.modo, self.t_modo = "gira", "pausa", t
            return 0.0, 0.0, 0.0, "quieto"
        if self.modo == "pausa":                                     # despues de girar: que frene antes de caminar
            if el < self.pausa:
                return 0.0, 0.0, 0.0, "quieto"
            if d > self.tol:
                self._aprender(e, eg)
                self._empezar("camina", t, e, eg)
                el = 0.0
            else:
                self.modo, self.t_modo, self.hq = "quieto", t - self.pausa, []     # ya asento la pausa
                return 0.0, 0.0, 0.0, "quieto"
        if self.modo == "camina":
            d0 = float(np.hypot(self.e0[0], self.e0[1]))
            r = float(np.dot(e, self.e0 / max(d0, 1e-9)))            # lo que falta en la direccion de la tanda
            v = max(self.v_min, min(self.v_max, self.k * d))
            pasado = r <= 0.0
            if self.chico:
                cortar = pasado or el >= self.empujon * self.k_emp
            else:
                cortar = pasado or r <= v * self.anticipo * self.k_ant or el > 2.0 * d0 / self.v_min + 1.0
            if not cortar and d > 1e-6:
                wz = 0.0
                if self.giro_caminando > 0.0 and abs(eg) > 0.5 * self.tol_giro:
                    wz = max(-self.w_max, min(self.w_max, self.k_w * eg))
                return v * e[0] / d, v * e[1] / d, wz, "camina"
            self.modo_previo, self.modo, self.t_modo, self.hq = "camina", "quieto", t, []
            return 0.0, 0.0, 0.0, "quieto"
        # quieto: que termine de frenar (el error deja de cambiar 0.3 s; un perro lento sigue andando ~1 s) y medir otra vez
        self.hq = [h for h in self.hq if t - h[0] <= 0.3] + [(t, e.copy(), eg)]
        h0 = self.hq[0]
        firme = (t - h0[0] >= 0.25 and float(np.hypot(*(e - h0[1]))) < 0.008
                 and abs(envolver(eg - h0[2])) < math.radians(0.8))
        if el < self.asentar or (not firme and el < self.asentar_max):
            return 0.0, 0.0, 0.0, "quieto"
        self._aprender(e, eg)
        self.modo = None
        return self.paso(t, e, eg)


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


def pared(xyz, M, n, z_min=-1e9, z_max=1e9, ancho=0.45, hondo=0.20, min_puntos=60, min_largo=0.35, max_rms=0.025,
          max_grados=12.0):
    """01/11 tarde (4): la PARED donde esta pegado el codigo, con el lidar. La camara mide bien DONDE esta el codigo a lo
    largo de la pared, pero hacia donde mira (la normal) le sale con +-3-5 grados de una foto a otra: eso, a 60 cm, deja
    al perro 5 cm corrido y torcido. Los puntos del L1 sobre la pared (cientos, en 0.9 m de ancho) dan la normal con
    menos de 1 grado y la distancia exacta.
    xyz (N, 3) en el mapa (/registered_scan); M (2,) y n (2,) de la camara; z_min/z_max: sin el piso.
    -> (n (2,), M (2,) sobre la pared, info) o (None, None, motivo) si no hay una pared derecha ahi (un mueble, una puerta
    entreabierta, poca nube): entonces se usa la de la camara."""
    xyz = np.asarray(xyz, np.float64).reshape(-1, 3)
    M = np.asarray(M, np.float64)[:2]
    n = np.asarray(n, np.float64)[:2] / max(float(np.hypot(n[0], n[1])), 1e-9)
    tg = np.array([-n[1], n[0]])
    if len(xyz) == 0:
        return None, None, "sin nube del lidar"
    d = xyz[:, :2] - M
    sel = (np.abs(d @ tg) < ancho) & (np.abs(d @ n) < hondo) & (xyz[:, 2] > z_min) & (xyz[:, 2] < z_max)
    P = xyz[sel, :2]
    if len(P) < min_puntos:
        return None, None, "pocos puntos de pared (%d)" % len(P)
    nn = n
    for _ in range(3):                                   # recta por los puntos, sacando lo que sobresale (un zocalo...)
        c = P.mean(axis=0)
        w, V = np.linalg.eigh(np.cov((P - c).T))
        nn = V[:, 0] if float(V[:, 0] @ n) >= 0 else -V[:, 0]
        r = (P - c) @ nn
        mad = float(np.median(np.abs(r - np.median(r))))
        keep = np.abs(r) < max(0.03, 3.0 * 1.4826 * mad)
        if keep.all() or keep.sum() < min_puntos:
            break
        P = P[keep]
    c = P.mean(axis=0)
    r = (P - c) @ nn
    rms = float(np.sqrt(np.mean(r * r)))
    t = (P - c) @ np.array([-nn[1], nn[0]])
    largo = float(t.max() - t.min())
    ang = math.degrees(math.acos(max(-1.0, min(1.0, float(nn @ n)))))
    if len(P) < min_puntos or largo < min_largo:
        return None, None, "pared muy chica (%d puntos, %.2f m)" % (len(P), largo)
    if rms > max_rms:
        return None, None, "no es una pared derecha (%.1f cm de desparejo)" % (100 * rms)
    if ang > max_grados:
        return None, None, "la pared del lidar y el codigo no coinciden (%.0f grados)" % ang
    M2 = M - float((M - c) @ nn) * nn                    # el codigo sobre la pared
    return nn, M2, {"puntos": int(len(P)), "largo": largo, "rms": rms, "grados": ang,
                    "corrido": float((M - c) @ nn)}
