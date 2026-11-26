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
# 19/11 DOCKING EN CAJA: el codigo 0 va en el fondo de la caja y es de 10 cm (no 15): asi entra ENTERO en la foto hasta
# que la camara queda a ~25 cm (con 15 cm se cortaba a ~40 cm). PDF: 'aruco_docking_caja_10cm_carta.pdf'
LADO_DOCKING_CAJA = 0.10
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

    def pose(self, esquinas, K, D, lado=None):
        """-> (R (3x3), t (3,)) del codigo en el marco optico de la camara, o None. lado (m): el de ESE codigo (19/11:
        el del docking en caja es de 10 cm y el de la escalera de 15)."""
        cv2 = self.cv2
        flag = getattr(cv2, "SOLVEPNP_IPPE_SQUARE", cv2.SOLVEPNP_ITERATIVE)
        obj = self.obj if lado is None else self.obj * (float(lado) / self.lado)
        ok, rvec, tvec = cv2.solvePnP(obj, np.asarray(esquinas, np.float64).reshape(4, 1, 2), K, D, flags=flag)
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


def _recta(P, guia, min_puntos, iters=3):
    """Recta robusta por puntos 2D (sacando lo que sobresale) -> (centro, direccion unitaria con el sentido de 'guia',
    rms, puntos que quedaron)."""
    d = guia
    for _ in range(iters):
        c = P.mean(axis=0)
        w, V = np.linalg.eigh(np.cov((P - c).T))
        d = V[:, 1] if float(V[:, 1] @ guia) >= 0 else -V[:, 1]
        nn = np.array([-d[1], d[0]])
        r = (P - c) @ nn
        mad = float(np.median(np.abs(r - np.median(r))))
        keep = np.abs(r) < max(0.02, 3.0 * 1.4826 * mad)
        if keep.all() or keep.sum() < min_puntos:
            break
        P = P[keep]
    c = P.mean(axis=0)
    r = (P - c) @ np.array([-d[1], d[0]])
    return c, d, float(np.sqrt(np.mean(r * r))), P


def caja(xyz, M, n, z_min=-1e9, z_max=1e9, fondo_max=1.4, ancho_max=0.40, centro_libre=0.10, min_puntos=25,
         min_largo=0.20, max_rms=0.02, max_grados=8.0, ancho_min=0.30, ancho_tope=0.70, u_perro=None):
    """19/11 DOCKING EN CAJA: las paredes de los COSTADOS de la caja, con el lidar. Con ellas el EJE de la caja (por donde
    tiene que entrar el centro del perro) sale con menos de 1 cm y 1 grado: la camara sola da el centro del codigo bien
    pero hacia donde mira con +-3 grados (a 1 m: 5 cm al fondo de la caja), y si el codigo quedo pegado corrido del medio,
    el perro entraria corrido.
    xyz (N, 3) en el mapa; M (2,) el codigo sobre la pared del fondo; n (2,) normal del fondo hacia afuera (hacia el perro).
    -> dict(p = punto del eje sobre la pared del fondo, n = direccion del eje hacia afuera, ancho = adentro entre las
    paredes, fondo = hasta donde llegan las paredes (la boca), corrido = cuanto esta el codigo del medio, grados = cuanto
    difiere del fondo, puntos) o None y el motivo (sin paredes de costado: se usa el codigo y el fondo)."""
    xyz = np.asarray(xyz, np.float64).reshape(-1, 3)
    M = np.asarray(M, np.float64)[:2]
    n = np.asarray(n, np.float64)[:2] / max(float(np.hypot(n[0], n[1])), 1e-9)
    tg = np.array([-n[1], n[0]])
    if len(xyz) == 0:
        return None, "sin nube del lidar"
    d = xyz[:, :2] - M
    u, v = d @ n, d @ tg
    # 25/11: u_perro = donde esta la NARIZ del perro (u). Lo que esta a menos de 25 cm delante de la nariz no es la caja:
    # el L1 ve un fantasma pegado al perro (11-16 cm a su izquierda, 13-20 cm delante de la nariz) que caia justo en la
    # franja de la pared izquierda y la hacia 'despareja'. El perro se para >= 12 cm afuera de la boca
    if u_perro is not None:
        fondo_max = min(fondo_max, float(u_perro) - 0.25)
    sel = (u > 0.04) & (u < fondo_max) & (np.abs(v) < ancho_max) & (xyz[:, 2] > z_min) & (xyz[:, 2] < z_max)
    lados = {}
    for lado in (1.0, -1.0):
        k = sel & (v * lado > centro_libre)
        if k.sum() < min_puntos:
            return None, "pocos puntos en la pared %s de la caja (%d)" % ("izquierda" if lado > 0 else "derecha",
                                                                         int(k.sum()))
        P = np.stack([u[k], v[k]], axis=1)                 # en el marco (u = hacia afuera, v = a la izquierda)
        # la pared del costado es la tira MAS CERCANA al centro de ese lado (detras puede haber otra cosa)
        cerca = np.percentile(np.abs(P[:, 1]), 20)
        P = P[np.abs(np.abs(P[:, 1]) - cerca) < 0.06]
        if len(P) < min_puntos:
            return None, "la pared %s de la caja no es clara" % ("izquierda" if lado > 0 else "derecha")
        c, dd, rms, P = _recta(P, np.array([1.0, 0.0]), min_puntos)
        largo = float(P[:, 0].max() - P[:, 0].min())
        ang = math.degrees(math.atan2(dd[1], dd[0]))
        if largo < min_largo:
            return None, "pared %s de la caja muy corta (%.2f m)" % ("izquierda" if lado > 0 else "derecha", largo)
        if rms > max_rms:
            return None, "pared %s de la caja despareja (%.1f cm)" % ("izquierda" if lado > 0 else "derecha", 100 * rms)
        if abs(ang) > max_grados:
            return None, "pared %s de la caja torcida %.0f grados respecto del fondo" % (
                "izquierda" if lado > 0 else "derecha", ang)
        lados[lado] = (c, dd, rms, float(P[:, 0].max()), len(P))
    (cI, dI, _, fI, nI), (cD, dD, _, fD, nD) = lados[1.0], lados[-1.0]
    eje = dI + dD
    eje = eje / max(float(np.hypot(eje[0], eje[1])), 1e-9)
    if math.degrees(math.acos(max(-1.0, min(1.0, float(dI @ dD))))) > 4.0:
        return None, "las paredes de los costados no son paralelas (%.1f grados)" % math.degrees(
            math.acos(max(-1.0, min(1.0, float(dI @ dD)))))
    nrm = np.array([-eje[1], eje[0]])
    vI, vD = float(cI @ nrm), float(cD @ nrm)               # distancia de cada pared a la recta del eje por el codigo
    ancho = vI - vD
    if not (ancho_min <= ancho <= ancho_tope):
        return None, "ancho entre paredes raro (%.2f m)" % ancho
    vc = 0.5 * (vI + vD)                                     # el medio de la caja (en el marco u, v)
    # el eje en el mapa: pasa por el medio, con la direccion de las paredes; su punto sobre el fondo (u = 0)
    dir_mapa = eje[0] * n + eje[1] * tg
    nrm_mapa = np.array([-dir_mapa[1], dir_mapa[0]])
    medio = M + vc * nrm_mapa
    p0 = medio - float((medio - M) @ dir_mapa) * dir_mapa     # sobre la linea del fondo que pasa por el codigo
    return {"p": p0, "n": dir_mapa, "ancho": float(ancho), "fondo": float(min(fI, fD)), "corrido": float(-vc),
            "grados": float(math.degrees(math.atan2(eje[1], eje[0]))), "puntos": int(nI + nD)}, "ok"


def objetivo_caja(eje_p, eje_n, u):
    """El punto del eje a 'u' m de la pared del fondo y el rumbo para mirar al fondo: (punto (2,), rumbo)."""
    eje_n = np.asarray(eje_n, np.float64)
    return np.asarray(eje_p, np.float64) + u * eje_n, math.atan2(-eje_n[1], -eje_n[0])


class Entrada(object):
    """19/11 DOCKING EN CAJA: ENTRAR (o salir para atras) DERECHO POR EL EJE. Con Ajuste (por tandas, apuntando a un punto
    a 80 cm) entraba torcido 4 grados y rozaba la pared: casi no corregia de costado caminando. Aca, caminando a v (una
    que el Go2 SI camina), corrige a la vez el costado con vy y el rumbo con wz: el cuerpo va PARALELO a las paredes (la
    nariz y la cola centradas). Corta 'anticipo' antes (lo que sigue andando al frenar), asienta y, si quedo corto, da
    empujones; aprende cuanto se pasa este perro en este piso (k_ant, k_emp).
    paso(t, e_lon, e_lat, e_yaw) -> (vx, vy, wz, estado). e_lon = lo que falta a lo largo del eje (> 0 = falta); e_lat =
    m a la izquierda del cuerpo hasta el eje; e_yaw = rad que le falta girar. estado: 'camina', 'quieto', 'listo', 'no'."""

    def __init__(self, v=0.28, k_lat=2.5, vy_max=0.14, k_w=2.5, w_max=0.45, ki_lat=1.5, ki_w=1.5, anticipo=0.30,
                 tol_lon=0.04, asentar=0.5, asentar_max=1.5, empujon=0.30, empujones=3, atras=False):
        self.v, self.k_lat, self.vy_max, self.k_w, self.w_max = v, k_lat, vy_max, k_w, w_max
        # integral: el Go2 caminando se va SIEMPRE un poco para el mismo lado y de rumbo (las patas no son iguales);
        # solo con la proporcional eso queda como un corrido fijo (3 cm con 3 cm/s de deriva)
        self.ki_lat, self.ki_w = ki_lat, ki_w
        self.i_lat, self.i_w, self.t_corr = 0.0, 0.0, None
        self.anticipo, self.tol_lon, self.asentar, self.asentar_max = anticipo, tol_lon, asentar, asentar_max
        self.empujon, self.empujones, self.sentido = empujon, empujones, -1.0 if atras else 1.0
        self.k_ant, self.k_emp = 1.0, 1.0
        self.reiniciar()

    def reiniciar(self):
        self.modo, self.t_modo, self.n_emp, self.fin, self.hq, self.e0 = "camina", None, 0, None, [], None
        self.i_lat, self.i_w, self.t_corr = 0.0, 0.0, None

    def _corr(self, e_lat, e_yaw, t=None):
        if t is not None:
            dt = 0.0 if self.t_corr is None else min(0.2, max(0.0, t - self.t_corr))
            self.t_corr = t
            self.i_lat = max(-0.10, min(0.10, self.i_lat + self.ki_lat * e_lat * dt))
            self.i_w = max(-0.15, min(0.15, self.i_w + self.ki_w * e_yaw * dt))
        vy = max(-self.vy_max, min(self.vy_max, self.k_lat * e_lat + self.i_lat))
        wz = max(-self.w_max, min(self.w_max, self.k_w * e_yaw + self.i_w))
        return vy, wz

    def paso(self, t, e_lon, e_lat, e_yaw):
        if self.fin is not None:
            return 0.0, 0.0, 0.0, self.fin
        if self.t_modo is None:
            self.t_modo, self.e0 = t, e_lon
            if e_lon <= self.tol_lon:
                self.fin = "listo"
                return 0.0, 0.0, 0.0, self.fin
        el = t - self.t_modo
        if self.modo in ("camina", "empujon"):
            corta = (e_lon <= self.v * self.anticipo * self.k_ant) if self.modo == "camina" else \
                (el >= self.empujon * self.k_emp or e_lon <= 0.0)
            if not corta and el < 60.0:
                vy, wz = self._corr(e_lat, e_yaw, t)
                return self.sentido * self.v, vy, wz, "camina"
            self.modo_previo, self.modo, self.t_modo, self.hq = self.modo, "quieto", t, []
            return 0.0, 0.0, 0.0, "quieto"
        # quieto: que termine de frenar y medir
        self.hq = [h for h in self.hq if t - h[0] <= 0.3] + [(t, e_lon)]
        firme = t - self.hq[0][0] >= 0.25 and abs(e_lon - self.hq[0][1]) < 0.008
        if el < self.asentar or (not firme and el < self.asentar_max):
            return 0.0, 0.0, 0.0, "quieto"
        # aprender: tramo largo -> cuanto se paso / quedo corto; empujon -> si se movio
        if self.modo_previo == "camina":
            if e_lon < -self.tol_lon:
                self.k_ant = min(3.0, self.k_ant * 1.3)
            elif e_lon > 2.0 * self.tol_lon:
                self.k_ant = max(0.5, self.k_ant * 0.8)
        elif self.e0 is not None:
            hizo = self.e0 - e_lon
            if hizo < 0.35 * self.e0:
                self.k_emp = min(4.0, self.k_emp * 1.6)
            elif e_lon < -self.tol_lon:
                self.k_emp = max(0.4, self.k_emp * 0.7)
        if e_lon <= self.tol_lon:
            self.fin = "listo"
            return 0.0, 0.0, 0.0, self.fin
        if self.n_emp >= self.empujones:
            self.fin = "no"
            return 0.0, 0.0, 0.0, self.fin
        self.n_emp += 1
        self.modo, self.t_modo, self.e0 = "empujon", t, e_lon
        self.t_corr = t
        vy, wz = self._corr(e_lat, e_yaw)
        return self.sentido * self.v, vy, wz, "camina"


def fondo_caja(xyz, M, n, z_min=-1e9, z_max=1e9, ancho=0.15, busca=0.8, min_puntos=30):
    """19/11: el FONDO de la caja con el lidar, para confirmar la distancia que da la camara: en la franja del medio
    (|costado| < ancho), a la altura del codigo (z_min..z_max) y 'busca' m para adelante y para atras de donde la camara
    pone el codigo, la superficie que mas coincide con la camara. -> (M sobre el fondo (2,), info) o (None, motivo)."""
    xyz = np.asarray(xyz, np.float64).reshape(-1, 3)
    M = np.asarray(M, np.float64)[:2]
    n = np.asarray(n, np.float64)[:2] / max(float(np.hypot(n[0], n[1])), 1e-9)
    tg = np.array([-n[1], n[0]])
    if len(xyz) == 0:
        return None, "sin nube del lidar"
    d = xyz[:, :2] - M
    u, v = d @ n, d @ tg
    k = (np.abs(v) < ancho) & (np.abs(u) < busca) & (xyz[:, 2] > z_min) & (xyz[:, 2] < z_max)
    if k.sum() < min_puntos:
        return None, "pocos puntos en el medio de la caja (%d)" % int(k.sum())
    uu, vv = u[k], v[k]
    bordes = np.arange(-busca, busca + 0.02, 0.02)
    h, _ = np.histogram(uu, bordes)

    def atraviesa(i):
        """Una superficie de verdad (el fondo, el travesano) cruza la franja del medio de lado a lado; una pared de
        costado que entra en diagonal (normal de la camara unos grados torcida) deja una tira angosta."""
        u0 = 0.5 * (bordes[i] + bordes[i + 1])
        m = np.abs(uu - u0) < 0.03
        return m.sum() >= 8 and float(np.percentile(vv[m], 95) - np.percentile(vv[m], 5)) >= 0.7 * 2 * ancho * 0.75
    picos = [i for i in range(len(h)) if h[i] >= max(8, min_puntos // 3) and h[i] >= h[max(0, i - 1)] and
             h[i] >= h[min(len(h) - 1, i + 1)] and atraviesa(i)]
    if not picos:
        return None, "no hay una superficie clara que cruce el medio de la caja a la altura del codigo"
    # 19/11 noche: la que COINCIDE con la camara (u mas cerca de 0), no la mas cercana al perro: en una caja de marco
    # abierto la tabla baja de la boca quedaba 78 cm delante del fondo y abortaba. La franja de alto (z_min/z_max) la
    # pone el nodo alrededor del CODIGO; con un codigo impreso de otro tamaño igual queda lejos de 0 y no entra
    i = min(picos, key=lambda j: abs(0.5 * (bordes[j] + bordes[j + 1])))
    u0 = 0.5 * (bordes[i] + bordes[i + 1])
    cerca = uu[np.abs(uu - u0) < 0.04]
    if len(cerca) < min_puntos:
        return None, "el fondo tiene pocos puntos (%d)" % len(cerca)
    um = float(np.median(cerca))
    return M + um * n, {"puntos": int(len(cerca)), "corrido": -um,
                        "rms": float(np.sqrt(np.mean((cerca - um) ** 2)))}
