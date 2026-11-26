"""01/11 tarde: ARUCO (aruco.py, aruco_nodo.py) + marcha de escaleras y docking en go2_guardian. Sin ROS ni perro (~1 min):
la camara de la cara del Go2 SIMULADA (intrinsecas y distorsion de go2_ros2_sdk, 1280x720) dibujando el codigo de verdad.

  1. pose    detecta el codigo y mide distancia / rumbo / hacia donde mira, de 0.4 a 2.5 m y hasta 35 grados
  2. ajuste  el tramo final por tandas (aruco.Ajuste) con 32 perros que NO caminan despacio (como el Go2: por debajo de
             ~0.2 m/s pisa en el sitio), con retardo, inercia, escala y giro corrido: llega a <= 6 cm / 6 grados
     dock    go2_aruco ENTERO + la logica del guardian + camara simulada + esos perros: se pone delante del codigo, lo
             mira, gira 180 y retrocede hasta dejar la cola a 25 cm, desde 4 lugares; y si el perro no se mueve, el log
             dice por que
  3. guardian sentarse (Sit) / levantarse de sentado (RiseSit); el puesto pasa por el guardian (freno de cercania) y las
             palancas lo cortan; CUADRADO ya no cambia la marcha (no existe en el firmware 1.1.x)
  4. nodo    go2_aruco entero con el ROS de mentira: foto JPEG del videohub -> /go2/camara y los codigos; 'go2v2 ir docking'
             / PS / CUADRADO arman el puesto; el control lo cancela; al final se sienta (escalera) o se acuesta (docking)

    python3 pruebas/prueba_aruco.py          (todo)
    python3 pruebas/prueba_aruco.py dock     (pose | ajuste | dock | guardian | nodo)
"""
import math
import os
import sys

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "..", "ros_ws", "src", "go2_v2"))
sys.path.insert(0, AQUI)
import cv2  # noqa: E402

from go2_v2 import aruco as AR  # noqa: E402

FALLAS = []
L1_X, L1_Z = 0.30, 0.32            # el L1 respecto del centro del cuerpo (sensorOffsetX) y del piso


def chequear(ok, texto):
    print(("ok   " if ok else "MAL  ") + texto)
    if not ok:
        FALLAS.append(texto)


# ------------------------------------------------------------------------------------------------ camara simulada
class Camara(object):
    """Dibuja un codigo aruco (textura de verdad) visto por la camara del Go2 con su distorsion."""

    def __init__(self, ancho=1280, alto=720):
        self.w, self.h = ancho, alto
        self.K, self.D = AR.intrinsecas(ancho, alto)
        u, v = np.meshgrid(np.arange(ancho, dtype=np.float64), np.arange(alto, dtype=np.float64))
        pts = np.stack([u.ravel(), v.ravel()], 1).reshape(-1, 1, 2)
        n = cv2.undistortPoints(pts, self.K, self.D).reshape(-1, 2)        # rayo de cada pixel (sin distorsion)
        self.rayos = np.c_[n, np.ones(len(n))]
        dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.tex = {}
        for i in range(4):
            gen = cv2.aruco.generateImageMarker if hasattr(cv2.aruco, "generateImageMarker") else cv2.aruco.drawMarker
            m = gen(dic, i, 600)
            self.tex[i] = cv2.copyMakeBorder(m, 160, 160, 160, 160, cv2.BORDER_CONSTANT, value=255)

    def foto(self, i, R_cm, t_cm, lado=AR.LADO_M, rng=None):
        """R_cm, t_cm: el codigo en el marco optico. -> imagen en grises (uint8)."""
        nrm = R_cm[:, 2]
        den = self.rayos @ nrm
        lam = (nrm @ t_cm) / np.where(np.abs(den) < 1e-9, 1e-9, den)
        X = self.rayos * lam[:, None]
        q = (X - t_cm) @ R_cm                       # en el marco del codigo
        tex = self.tex[i]
        S, B = 600, 160
        col = (q[:, 0] / lado + 0.5) * S + B
        fil = (0.5 - q[:, 1] / lado) * S + B
        ok = (lam > 0) & (col >= 0) & (col < tex.shape[1] - 1) & (fil >= 0) & (fil < tex.shape[0] - 1)
        img = np.full(len(lam), 110.0)
        img[ok] = tex[fil[ok].astype(int), col[ok].astype(int)]
        img = img.reshape(self.h, self.w)
        img = cv2.GaussianBlur(img, (3, 3), 0.8)
        if rng is not None:
            img = img + rng.normal(0, 4.0, img.shape)
        return np.clip(img, 0, 255).astype(np.uint8)


def pose_en_camara(X, Y, YAW, M, R_wm, cam=AR.CAM):
    """El perro (centro del cuerpo X, Y, YAW) mira un codigo en M (mundo) con ejes R_wm -> (R_cm, t_cm), y la pose del L1."""
    c, s = math.cos(YAW), math.sin(YAW)
    R_wb = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    l1 = np.array([X + L1_X * c, Y + L1_X * s, L1_Z])
    C = l1 + R_wb @ np.array([cam["dx"], cam["dy"], cam["dz"]])
    R_wc = R_wb @ AR.rot_cam(cam["cabeceo"])
    return R_wc.T @ R_wm, R_wc.T @ (np.asarray(M) - C), l1, R_wb, C


# el codigo en una pared x = W, mirando hacia -x, centro a 40 cm del piso: ejes del codigo en el mundo
W = 3.0
R_PARED = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])   # columnas: x der, y arriba, z hacia el perro
M_PARED = np.array([W, 0.0, 0.40])


# ------------------------------------------------------------------------------------------------ 1. pose
def prueba_pose():
    print("== la camara ve el codigo: distancia, rumbo y hacia donde mira")
    cam = Camara()
    det = AR.Detector()
    rng = np.random.default_rng(1)
    peor_d, peor_a, peor_n, todos = 0.0, 0.0, 0.0, True
    for dist, lat, yaw_deg in ((0.4, 0.0, 0.0), (0.6, 0.1, 10.0), (1.0, -0.3, -15.0), (1.5, 0.4, 20.0), (2.0, 0.0, 30.0),
                               (2.5, -0.5, -10.0), (1.2, 0.0, 35.0)):
        # el perro: la camara a 'dist' de la pared, corrida 'lat', girado 'yaw' (el codigo queda en la imagen)
        YAW = math.radians(yaw_deg)
        X = W - dist - (L1_X + AR.CAM["dx"]) * math.cos(YAW)
        Y = lat - (L1_X + AR.CAM["dx"]) * math.sin(YAW)
        R_cm, t_cm, l1, R_wb, C = pose_en_camara(X, Y, YAW, M_PARED, R_PARED)
        img = cam.foto(0, R_cm, t_cm, rng=rng)
        vistos = det.detectar(img)
        if not vistos or vistos[0][0] != 0:
            todos = False
            chequear(False, "a %.1f m, %.1f de costado, %.0f grados: no lo veo" % (dist, lat, yaw_deg))
            continue
        R, t = det.pose(vistos[0][1], cam.K, cam.D)
        p, n = AR.en_l1(R, t)
        pm, nm = AR.a_mapa(p, n, l1, R_wb)
        err_p = float(np.linalg.norm(pm[:2] - M_PARED[:2]))
        d_real = float(np.linalg.norm(M_PARED - C))
        err_n = math.degrees(math.acos(max(-1.0, min(1.0, float(nm @ np.array([-1.0, 0.0]))))))
        peor_d, peor_a, peor_n = max(peor_d, err_p / d_real), max(peor_a, err_p), max(peor_n, err_n)
    chequear(todos and peor_d < 0.03 and peor_n < 6.0,
             "7 vistas de 0.4 a 2.5 m y hasta 35 grados: error de posicion <= %.1f %% de la distancia (%.1f cm), de la "
             "normal <= %.1f grados" % (100 * peor_d, 100 * peor_a, peor_n))
    # la tabla de intrinsecas: otra resolucion se escala
    K, _ = AR.intrinsecas(640, 360)
    chequear(abs(K[0, 0] - 864.39938 / 2) < 1e-6 and abs(K[1, 2] - 373.28118 / 2) < 1e-6, "640x360: intrinsecas escaladas")


# ------------------------------------------------------------------------------------------------ 2. puesto
HUELLA = ((-0.35, 0.38, 0.175),)    # el cuerpo como caja (cola 35 cm, nariz 38 cm, medio ancho 17.5 cm)
SUAVE = dict(acc_lin=0.8, dec_lin=1.5, acc_lat=0.6, dec_lat=1.2, acc_giro=2.0, dec_giro=3.0, tau_giro=0.15)
# 01/11 tarde (4): el perro de mentira de antes seguia CUALQUIER velocidad (5 cm/s tambien): por eso el docking pasaba la
# prueba y en el perro de verdad se quedaba quieto delante del codigo. Estos no caminan por debajo de 'banda_v'.
PERRO_BUENO = dict(banda_v=0.12, banda_w=0.15, retardo=0.12, tau=0.15, esc_v=1.0, esc_w=1.0, centro_giro=0.0)
PERRO_DURO = dict(banda_v=0.20, banda_w=0.28, retardo=0.25, tau=0.30, esc_v=1.2, esc_w=0.85, centro_giro=0.08)
# 01/11 noche: el Go2 de verdad camina y gira ~la MITAD de lo que se le manda (girar_solo: Move z 0.5 -> 0.26 rad/s; docking:
# vx -0.25 -> 11 cm/s) y con 0.21 m/s pisa en el sitio
PERRO_REAL = dict(banda_v=0.20, banda_w=0.25, retardo=0.25, tau=0.35, esc_v=0.48, esc_w=0.52, centro_giro=0.05)


class Perro(object):
    """Go2 de mentira: por debajo de banda_v (m/s) / banda_w (rad/s) pisa en el sitio SIN moverse (como el de verdad por
    debajo de ~0.2 m/s), con retardo, inercia, escala (anda mas / menos de lo que se le pide) y girando alrededor de un
    punto 'centro_giro' m delante del centro del cuerpo. X, Y, YAW = el centro del cuerpo."""

    def __init__(self, X, Y, YAW, retardo=0.15, tau=0.2, banda_v=0.15, banda_w=0.2, esc_v=1.0, esc_w=1.0,
                 centro_giro=0.0):
        self.X, self.Y, self.YAW = X, Y, YAW
        self.retardo, self.tau, self.bv, self.bw = retardo, tau, banda_v, banda_w
        self.ev, self.ew, self.cg = esc_v, esc_w, centro_giro
        self.cola, self.ult, self.vel = [], np.zeros(3), np.zeros(3)

    def paso(self, t, dt, cmd):
        self.cola.append((t, np.array(cmd, np.float64)))
        while self.cola and self.cola[0][0] <= t - self.retardo:
            self.ult = self.cola.pop(0)[1]
        c, obj = self.ult, np.zeros(3)
        if math.hypot(c[0], c[1]) >= self.bv:
            obj[:2] = self.ev * c[:2]
        if abs(c[2]) >= self.bw:
            obj[2] = self.ew * c[2]
        self.vel += (obj - self.vel) * min(1.0, dt / self.tau)
        vx, vy, w = self.vel
        vy = vy + w * self.cg
        co, s = math.cos(self.YAW), math.sin(self.YAW)
        self.X += (co * vx - s * vy) * dt
        self.Y += (s * vx + co * vy) * dt
        self.YAW += w * dt


def dist_pared(X, Y, YAW):
    """Distancia del cuerpo (caja) a la pared x = W (< 0 = choque)."""
    c, s = math.cos(YAW), math.sin(YAW)
    xs = [X + c * u - s * v for u in (HUELLA[0][0], HUELLA[0][1]) for v in (-HUELLA[0][2], HUELLA[0][2])]
    return W - max(xs)


def prueba_ajuste():
    print("== Ajuste (el tramo final por tandas) con perros que NO caminan despacio: 6 casos x 32 perros")
    import itertools
    from go2_v2 import guardian_logica as GL
    rng = np.random.default_rng(5)
    casos = [("girar 180 y 25 cm atras", (-0.25, 0.0, math.pi)), ("4 cm adelante", (0.04, 0.0, 0.0)),
             ("6 cm de costado", (0.0, 0.06, 0.0)), ("10 cm costado y 8 grados", (0.03, -0.10, math.radians(8))),
             ("40 cm en diagonal y 30 grados", (0.30, 0.25, math.radians(30))), ("5 grados", (0.0, 0.0, math.radians(5)))]
    perros = [dict(banda_v=bv, banda_w=bw, retardo=r, tau=ta, esc_v=ev, esc_w=ew, centro_giro=cg)
              for bv, bw, r, ta, ev, ew, cg in itertools.product((0.12, 0.20), (0.15, 0.28), (0.1, 0.25), (0.3,),
                                                                 (0.8, 1.2), (0.85, 1.15), (0.08,))]
    malos, tiempos, errs, gs = [], [], [], []
    for nombre, obj in casos:
        for pp in perros:
            perro = Perro(0.0, 0.0, 0.0, **pp)
            aj = AR.Ajuste()
            g = GL.Guardian(freewalk=False, suavizado=SUAVE)
            mov, cmd, est, hist, dt = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), None, [], 0.01
            for it in range(4000):
                t = it * dt
                hist.append((perro.X, perro.Y, perro.YAW))
                if it % 5 == 0:                                   # control 20 Hz, pose de hace 50 ms con ruido
                    X, Y, YAW = hist[max(0, len(hist) - 6)]
                    X, Y, YAW = X + rng.normal(0, 0.004), Y + rng.normal(0, 0.004), YAW + rng.normal(0, 0.005)
                    d = np.array([obj[0] - X, obj[1] - Y])
                    c, s = math.cos(YAW), math.sin(YAW)
                    vx, vy, wz, est = aj.paso(t, (c * d[0] + s * d[1], -s * d[0] + c * d[1]), AR.envolver(obj[2] - YAW))
                    cmd = (vx, vy, wz)
                    if est in ("listo", "aceptado", "no"):
                        break
                if it % 2 == 0:                                   # el guardian a 50 Hz (suavizado incluido)
                    g.terreno(t)
                    g.pose(t, perro.X + 0.3 * math.cos(perro.YAW), perro.Y + 0.3 * math.sin(perro.YAW), perro.YAW)
                    g.orden(t, 0.0, 0.0, 0.0, edad_odom=0.0)
                    g.orden_acople(t, *cmd)
                    for api, par in g.paso(t):
                        if api == GL.API_MOVE:
                            mov = (par["x"], par["y"], par["z"])
                        elif api == GL.API_STOPMOVE:
                            mov = (0.0, 0.0, 0.0)
                perro.paso(t, dt, mov)
            err = math.hypot(obj[0] - perro.X, obj[1] - perro.Y)
            eg = math.degrees(abs(AR.envolver(obj[2] - perro.YAW)))
            tiempos.append(t)
            errs.append(err)
            gs.append(eg)
            if est not in ("listo", "aceptado") or err > 0.06 or eg > 6.0:
                malos.append("%s %s: %s %.1f cm %.1f grados" % (nombre, pp, est, 100 * err, eg))
    chequear(not malos, "%d de %d llegan (<= 6 cm / 6 grados): error tipico %.1f cm / %.1f grados, peor %.1f cm / %.1f "
             "grados; %.1f s tipico, %.1f s el peor%s" % (
                 len(errs) - len(malos), len(errs), 100 * np.median(errs), np.median(gs), 100 * max(errs), max(gs),
                 np.median(tiempos), max(tiempos), "" if not malos else ": " + "; ".join(malos[:3])))
    # el perro que NO camina con nada de lo que se le manda: no se queda para siempre
    aj, perro = AR.Ajuste(), Perro(0.0, 0.0, 0.0, banda_v=0.5, banda_w=1.0)
    est, t = None, 0.0
    while t < 60.0 and est not in ("listo", "aceptado", "no"):
        _, _, _, est = aj.paso(t, (0.10 - perro.X, 0.0), 0.0)
        t += 0.05
    chequear(est == "no" and t < 40.0, "si el perro no se mueve con nada: termina ('%s' en %.0f s, %d tandas)" % (
        est, t, aj.tanda))


def nodo_falso():
    """go2_aruco entero con el ROS de mentira -> (nodo, modulo del ROS falso)."""
    import tempfile
    sys.argv = ["x"]
    import prueba_nodos_sin_ros as F
    for t in ("CompressedImage", "Image"):
        setattr(sys.modules["sensor_msgs.msg"], t, F.tipo(t))
    sys.modules["std_srvs.srv"].Trigger.Request = F.Msg
    cap = {}

    def spin(n):
        cap["n"] = n
        raise KeyboardInterrupt()
    sys.modules["rclpy"].spin = spin
    from go2_v2 import aruco_nodo as AN
    d = tempfile.mkdtemp()
    AN.RUTA_CAL = os.path.join(d, "camara.yaml")
    AN.RUTA_PUNTOS = os.path.join(d, "puntos.yaml")
    AN.main_nodo()
    return cap["n"], F


def nube_l1(X, Y, YAW, rng, zocalo=True, pared=True):
    """Un barrido del L1 en el mapa (/registered_scan): la pared x = W delante (con un zocalo de 1.5 cm hasta 8 cm de alto),
    el piso, ruido de 1.5 cm; solo lo que esta a 0.3-3 m del L1 y delante de el (+-80 grados)."""
    c, s = math.cos(YAW), math.sin(YAW)
    l1 = np.array([X + L1_X * c, Y + L1_X * s, L1_Z])
    k = 900
    pts = []
    if pared:
        pw = np.c_[np.full(k, W), rng.uniform(-1.5, 1.5, k), rng.uniform(0.0, 1.4, k)]
        if zocalo:
            pw[pw[:, 2] < 0.08, 0] -= 0.015
        pts.append(pw)
    pts.append(np.c_[rng.uniform(l1[0] - 0.5, W, k), rng.uniform(-1.5, 1.5, k), np.zeros(k)])
    P = np.vstack(pts)
    d = P[:, :2] - l1[:2]
    r = np.hypot(d[:, 0], d[:, 1])
    ang = np.abs(np.arctan2(d[:, 1], d[:, 0]) - YAW)
    ang = np.minimum(ang, 2 * math.pi - ang)
    P = P[(r > 0.3) & (r < 3.0) & (ang < math.radians(80))]
    P = P + rng.normal(0, 0.015, P.shape)
    return P.astype(np.float32)


def nube_msg(F, P):
    m = F.Msg()
    m.width, m.height, m.point_step = len(P), 1, 12
    m.fields = [F.Msg(name=c, offset=4 * k) for k, c in enumerate("xyz")]
    m.data = P.tobytes()
    return m


def puesto(X, Y, YAW, rng, perro_pp, T=100.0, con_pared=True, tope=None):
    """go2_aruco ENTERO (ROS de mentira) desde que ve el codigo: la camara simulada (8 Hz, 640x360, JPEG del videohub), la
    pose del SLAM (50 Hz, con ruido), el lazo (20 Hz) -> /go2/cmd_acople -> la logica del guardian de verdad (50 Hz:
    suavizado y freno de cercania con la pared) -> el Go2 de mentira (Perro)."""
    import json
    from go2_v2 import guardian_logica as GL
    cam = puesto.cam if hasattr(puesto, "cam") else Camara(640, 360)
    puesto.cam = cam
    n, F = nodo_falso()
    reloj = [0.0]
    n.ahora = lambda: reloj[0]
    g = GL.Guardian(freewalk=False, suavizado=SUAVE,
                    freno=dict(largo=0.70, ancho=0.36, margen=0.12, margen_v=0.6, margen_acople=0.06))
    perro = Perro(X, Y, YAW, **perro_pp)
    pared_xy = np.c_[np.full(41, W), np.linspace(-1.0, 1.0, 41)]
    cmd_pub = n.pubs["/go2/cmd_acople"].salida
    od = F.Msg()
    mov, n_cmd, min_pared, dt = (0.0, 0.0, 0.0), 0, 9.0, 0.01

    def odom():
        c, s = math.cos(perro.YAW), math.sin(perro.YAW)
        yaw = perro.YAW + rng.normal(0, 0.003)
        od.pose.pose.position.x = perro.X + L1_X * c + rng.normal(0, 0.003)
        od.pose.pose.position.y = perro.Y + L1_X * s + rng.normal(0, 0.003)
        od.pose.pose.position.z = L1_Z
        od.pose.pose.orientation.x = od.pose.pose.orientation.y = 0.0
        od.pose.pose.orientation.z, od.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        n.subs["/state_estimation"](od)

    def foto():
        R_cm, t_cm, *_ = pose_en_camara(perro.X, perro.Y, perro.YAW, M_PARED, R_PARED)
        _, jpg = cv2.imencode(".jpg", cam.foto(0, R_cm, t_cm, rng=rng), [cv2.IMWRITE_JPEG_QUALITY, 85])
        r = F.Msg()
        r.header.identity.api_id = 1001
        r.header.status.code = 0
        r.binary = np.frombuffer(jpg.tobytes(), np.uint8).astype(np.int8)
        n.subs["/api/videohub/response"](r)
    odom()
    foto()
    ok, msg = n.empezar("docking")
    if not ok or n.aco["fase"] != "acercar":
        return dict(listo=False, msg="no arranco: %s" % msg, t=0.0, cola=9, lat=9, yaw=999, pared=min_pared, n=n)
    for it in range(int(T / dt)):
        t = reloj[0] = it * dt
        if it % 2 == 0:
            odom()
        if it % 12 == 0:
            foto()
        if it % 10 == 0:
            n.subs["/registered_scan"](nube_msg(F, nube_l1(perro.X, perro.Y, perro.YAW, rng, pared=con_pared)))
        if it % 5 == 0:
            n.lazo()
            if n.aco is None:
                break
        if it % 50 == 0:
            n.subs["/go2/guardian_estado"](F.Msg(data=json.dumps({"docking": g.acople_activo(t), "freno": g.freno_activo,
                                                                   "parado_por": g.motivo_parada})))
        if it % 2 == 0:
            if len(cmd_pub) != n_cmd:
                n_cmd = len(cmd_pub)
                tw = cmd_pub[-1].twist
                g.orden_acople(t, tw.linear.x, tw.linear.y, tw.angular.z)
            c, s = math.cos(perro.YAW), math.sin(perro.YAW)
            rel = pared_xy - np.array([perro.X, perro.Y])
            g.obstaculos(t, np.c_[c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]])
            g.terreno(t)
            g.pose(t, perro.X + L1_X * c, perro.Y + L1_X * s, perro.YAW)
            g.orden(t, 0.0, 0.0, 0.0, edad_odom=0.0)
            for api, par in g.paso(t):
                if api == GL.API_MOVE:
                    mov = (par["x"], par["y"], par["z"])
                elif api == GL.API_STOPMOVE:
                    mov = (0.0, 0.0, 0.0)
        antes = (perro.X, perro.Y, perro.YAW)
        perro.paso(t, dt, mov)
        if tope is not None and dist_pared(perro.X, perro.Y, perro.YAW) < tope:     # algo atras que no se ve: no pasa
            perro.X, perro.Y, perro.YAW = antes
            perro.vel[:] = 0.0
        min_pared = min(min_pared, dist_pared(perro.X, perro.Y, perro.YAW))
    cola_real = W - (perro.X - 0.35 * math.cos(perro.YAW))   # la cola: detras del centro (mira para el otro lado)
    medido = [txt for _, txt in n.get_logger().lineas if "medido" in txt]
    return dict(t=reloj[0], cola=cola_real, lat=perro.Y, yaw=math.degrees(AR.envolver(perro.YAW - math.pi)),
                listo="LISTO" in n.aco_msg and bool(n.cli["acostar"].llamadas), msg=n.aco_msg, pared=min_pared, n=n,
                lidar=bool(medido) and "pared del lidar" in medido[-1])


def prueba_dock():
    print("== puesto (docking): go2_aruco + guardian + camara simulada + un Go2 que NO camina despacio")
    rng = np.random.default_rng(2)
    for perro_nombre, pp in (("perro normal", PERRO_BUENO), ("perro duro (no anda < 0.2 m/s, lento, gira corrido)",
                                                              PERRO_DURO),
                             ("perro real (anda la mitad de lo que se le manda)", PERRO_REAL)):
        for nombre, (dx, y, yaw) in (("de frente a 1.4 m", (1.4, 0.0, 0.0)),
                                     ("corrido 30 cm, girado 20", (1.4, 0.30, 20.0)),
                                     ("corrido -45 cm, girado 10 (lo ve de reojo)", (1.2, -0.45, 10.0)),
                                     ("a 0.48 m y torcido 15 (como el 01/11)", (0.48, 0.10, -15.0))):
            X = W - dx - (L1_X + AR.CAM["dx"]) * math.cos(math.radians(yaw))
            r = puesto(X, y, math.radians(yaw), rng, pp)
            chequear(r["listo"] and r["lidar"] and abs(r["cola"] - 0.25) < 0.035 and abs(r["lat"]) < 0.035
                     and abs(r["yaw"]) < 3.5 and r["pared"] > 0.10,
                     "%s, %-40s %s en %.0f s: cola a %.1f cm, corrido %.1f cm, %.1f grados (pared del lidar: %s); lo mas "
                     "cerca de la pared %.2f m%s" % (perro_nombre[:12], nombre, "LISTO" if r["listo"] else "NO termino",
                                                    r["t"], 100 * r["cola"], 100 * r["lat"], r["yaw"],
                                                    "si" if r["lidar"] else "NO", r["pared"],
                                                    "" if r["listo"] else " (%s)" % r["msg"]))
    # sin pared en la nube (el codigo en un mueble chico, o sin lidar): con la camara sola, mas o menos
    X = W - 1.2 - (L1_X + AR.CAM["dx"])
    r = puesto(X, 0.1, math.radians(8), rng, PERRO_BUENO, con_pared=False)
    chequear(r["listo"] and not r["lidar"] and abs(r["cola"] - 0.25) < 0.05 and abs(r["lat"]) < 0.08 and abs(r["yaw"]) < 7,
             "sin pared en la nube: con la camara sola, cola a %.1f cm, corrido %.1f cm, %.1f grados" % (
                 100 * r["cola"], 100 * r["lat"], r["yaw"]))
    # 01/11 noche: algo atras que no se ve (las patas tocan a 30 cm de la pared y el codigo dice 25): para, no empuja
    X = W - 1.2 - (L1_X + AR.CAM["dx"])
    r = puesto(X, 0.0, 0.0, rng, PERRO_REAL, tope=0.30)
    toco = [txt for _, txt in r["n"].get_logger().lineas if "toco algo atras" in txt]
    chequear(r["listo"] and r["t"] < 45.0 and r["pared"] >= 0.29,
             "con algo atras que no ve (tope a 30 cm): termina en %.0f s sin empujar%s ('%s')" % (
                 r["t"], " (lo detecto: toco algo)" if toco else "", r["msg"][:110]))
    # el perro que no camina a 0.22 m/s: el log dice por que (antes: 'me acerco' y nada mas)
    X = W - 1.2 - (L1_X + AR.CAM["dx"])
    r = puesto(X, 0.0, 0.0, rng, dict(PERRO_BUENO, banda_v=0.35, banda_w=0.35), T=12.0)
    avisos = [txt for nivel, txt in r["n"].get_logger().lineas if "NO se mueve" in txt]
    info = [txt for nivel, txt in r["n"].get_logger().lineas if nivel == "info" and "falta" in txt]
    chequear(avisos and "subir v_min_docking" in avisos[0] and info,
             "si el perro no camina con lo que se le manda, el log dice por que: '%s'" % (avisos[0] if avisos else "-"))


def llegada_exacta(nombre, punto, X, Y, YAW, perro_pp, rng, T=60.0):
    """01/11 noche: 'go2v2 ir NOMBRE' a un puesto (casa / docking sin ver el codigo): el planificador lo deja cerca (X, Y, YAW
    = el centro) y dice 'llego'; go2_aruco termina de llegar EXACTO con el SLAM -> guardian de verdad -> Go2 de mentira."""
    import json
    from go2_v2 import guardian_logica as GL
    from go2_v2 import aruco_nodo as AN
    n, F = nodo_falso()
    reloj = [0.0]
    n.ahora = lambda: reloj[0]
    with open(AN.RUTA_PUNTOS, "w") as f:
        f.write("%s: [%.4f, %.4f, %.5f]\n" % ((nombre,) + tuple(punto)))
    g = GL.Guardian(freewalk=False, suavizado=SUAVE,
                    freno=dict(largo=0.70, ancho=0.36, margen=0.12, margen_v=0.6, margen_acople=0.06))
    perro = Perro(X, Y, YAW, **perro_pp)
    od = F.Msg()

    def odom():
        c, s_ = math.cos(perro.YAW), math.sin(perro.YAW)
        yaw = perro.YAW + rng.normal(0, 0.003)
        od.pose.pose.position.x = perro.X + L1_X * c + rng.normal(0, 0.003)
        od.pose.pose.position.y = perro.Y + L1_X * s_ + rng.normal(0, 0.003)
        od.pose.pose.position.z = L1_Z
        od.pose.pose.orientation.x = od.pose.pose.orientation.y = 0.0
        od.pose.pose.orientation.z, od.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        n.subs["/state_estimation"](od)
    odom()
    meta = F.Msg()
    meta.point.x, meta.point.y = punto[0], punto[1]
    n.subs["/goal_point"](meta)
    if n.aco is None:
        return dict(ok=False, msg=n.aco_msg, t=0, d=9, g=99, fases=[])
    n.subs["/go2/llegada"](F.Msg(data=json.dumps({"d": 0.45, "llego": True})))
    cmd_pub = n.pubs["/go2/cmd_acople"].salida
    mov, n_cmd, dt, fases = (0.0, 0.0, 0.0), 0, 0.01, []
    lejos = np.array([[5.0, 5.0]])
    for it in range(int(T / dt)):
        t = reloj[0] = it * dt
        if it % 2 == 0:
            odom()
        if it % 5 == 0:
            n.lazo()
            if n.aco is None:
                break
            if not fases or fases[-1] != n.aco["fase"]:
                fases.append(n.aco["fase"])
            if nombre != "casa" and n.aco["fase"] == "buscar":
                break
        if it % 50 == 0:
            n.subs["/go2/guardian_estado"](F.Msg(data=json.dumps({"docking": g.acople_activo(t), "freno": g.freno_activo,
                                                                   "parado_por": g.motivo_parada})))
        if it % 2 == 0:
            if len(cmd_pub) != n_cmd:
                n_cmd = len(cmd_pub)
                tw = cmd_pub[-1].twist
                g.orden_acople(t, tw.linear.x, tw.linear.y, tw.angular.z)
            g.obstaculos(t, lejos)
            g.terreno(t)
            g.pose(t, perro.X + L1_X * math.cos(perro.YAW), perro.Y + L1_X * math.sin(perro.YAW), perro.YAW)
            g.orden(t, 0.0, 0.0, 0.0, edad_odom=0.0)
            for api, par in g.paso(t):
                if api == GL.API_MOVE:
                    mov = (par["x"], par["y"], par["z"])
                elif api == GL.API_STOPMOVE:
                    mov = (0.0, 0.0, 0.0)
        perro.paso(t, dt, mov)
    l1 = np.array([perro.X + L1_X * math.cos(perro.YAW), perro.Y + L1_X * math.sin(perro.YAW)])
    return dict(ok="LISTO" in n.aco_msg or (fases and fases[-1] == "buscar"), msg=n.aco_msg, t=reloj[0], fases=fases,
                d=float(np.hypot(*(l1 - np.array(punto[:2])))), g=math.degrees(abs(AR.envolver(perro.YAW - punto[2]))))


def prueba_llegada():
    print("== llegada EXACTA (docking y casa): el planificador lo deja a ~0.5 m y torcido, termina con el SLAM")
    rng = np.random.default_rng(8)
    for perro_nombre, pp in (("perro normal", PERRO_BUENO), ("perro real (la mitad)", PERRO_REAL)):
        for nombre in ("casa", "docking"):
            for (dx, dy, dg) in ((-0.45, 0.10, 30.0), (0.25, -0.35, -60.0), (0.10, 0.40, 150.0)):
                punto = (2.0, 1.0, math.radians(90.0))
                cx, cy = punto[0] - L1_X * math.cos(punto[2]), punto[1] - L1_X * math.sin(punto[2])
                r = llegada_exacta(nombre, punto, cx + dx, cy + dy, punto[2] + math.radians(dg), pp, rng)
                chequear(r["ok"] and r["d"] < 0.08 and r["g"] < 5.0,
                         "%-22s %-8s corrido (%+.2f, %+.2f) m y %+4.0f grados -> %s en %.0f s: a %.1f cm y %.1f grados (%s)"
                         % (perro_nombre, nombre, dx, dy, dg, "LISTO" if r["ok"] else "NO", r["t"], 100 * r["d"], r["g"],
                            " > ".join(r["fases"]) if r["ok"] else r["msg"]))


# ------------------------------------------------------------------------------------------------ 3. guardian
def prueba_guardian():
    print("== go2_guardian: sentarse / pararse, docking por el guardian (y la marcha por servicio)")
    from go2_v2 import guardian_logica as GL
    BOT = [0] * 13
    g = GL.Guardian(freewalk=True)

    def correr(t0, t1):
        out, t = [], t0
        while t <= t1:
            out += g.paso(t)
            t += 0.02
        return out
    b = list(BOT)
    b[GL.BOTON["cuadrado"]] = 1
    out = g.joystick(0.0, b) + correr(0.0, 0.5)
    chequear(g.marcha == "normal" and not out, "CUADRADO ya no cambia la marcha (lo usa go2_aruco: ir a la escalera)")
    g.joystick(0.6, list(BOT))
    out = g.sentar(1.0) + correr(1.0, 2.0)
    apis = [a for a, _ in out]
    chequear(g.sentado and GL.API_STOPMOVE in apis and GL.API_SIT in apis, "sentar: para y manda Sit (1009)")
    g.orden(2.1, 0.3, 0.0, 0.0)
    chequear(GL.API_MOVE not in [a for a, _ in g.paso(2.1)], "sentado no camina")
    g.levantar(3.0)
    out = correr(3.0, 7.0)
    apis = [a for a, _ in out]
    chequear(not g.sentado and GL.API_RISESIT in apis and GL.API_STANDUP not in apis and GL.API_FREEWALK in apis,
             "levantar desde sentado: RiseSit (1010), equilibrio y FreeWalk")
    out = g.poner_marcha(8.0, "escalera", "servicio") + correr(8.0, 8.5)
    chequear((1049, {"data": True}) in out, "'go2v2 marcha escalera' sigue mandando WalkStair (por si otro firmware la tiene)")
    # docking: la orden de go2_aruco reemplaza al planificador, pasa por el freno, y las palancas lo cortan
    g2 = GL.Guardian(freewalk=False, freno=dict(largo=0.70, ancho=0.36, margen=0.12, margen_v=0.6))
    for t in (0.0, 0.1):
        g2.terreno(t)
        g2.pose(t, 0.0, 0.0, 0.0)
    g2.orden(0.0, 0.0, 0.0, 0.0, edad_odom=0.0)
    g2.orden_acople(0.1, -0.10, 0.0, 0.0)
    out = g2.paso(0.1)
    mv = [p for a, p in out if a == GL.API_MOVE]
    chequear(g2.acople_activo(0.1) and mv and abs(mv[0]["x"] + 0.10) < 0.02, "puesto: Move (retrocediendo) con la orden de go2_aruco")
    g2.obstaculos(0.2, [(-0.40, 0.0)])                      # algo 5 cm detras de la cola
    g2.orden_acople(0.2, -0.22, 0.0, 0.0)
    g2.terreno(0.2)
    g2.pose(0.2, 0.0, 0.0, 0.0)
    out = g2.paso(0.2)
    mv = [p for a, p in out if a == GL.API_MOVE]
    chequear(not mv or abs(mv[0]["x"]) < 1e-6, "puesto: con algo pegado a la cola (5 cm) el freno no deja retroceder")
    # 01/11 tarde (4): con la pared a 15 cm de la cola SI retrocede (el freno de caminar, 25 cm a 0.22 m/s, lo paraba antes
    # de dejar la cola a 25 cm del codigo); caminando normal (planificador) el mismo obstaculo SI frena
    g3 = GL.Guardian(freewalk=False, freno=dict(largo=0.70, ancho=0.36, margen=0.12, margen_v=0.6, margen_acople=0.06))
    for t in (0.0, 0.1):
        g3.terreno(t)
        g3.pose(t, 0.0, 0.0, 0.0)
        g3.obstaculos(t, [(-0.50, 0.0)])
    g3.orden(0.1, 0.0, 0.0, 0.0, edad_odom=0.0)
    g3.orden_acople(0.1, -0.22, 0.0, 0.0)
    mv = [p for a, p in g3.paso(0.1) if a == GL.API_MOVE]
    g4 = GL.Guardian(freewalk=False, freno=dict(largo=0.70, ancho=0.36, margen=0.12, margen_v=0.6, margen_acople=0.06))
    for t in (0.0, 0.1):
        g4.terreno(t)
        g4.pose(t, 0.0, 0.0, 0.0)
        g4.obstaculos(t, [(-0.50, 0.0)])
    g4.orden(0.1, -0.22, 0.0, 0.0, edad_odom=0.0)
    mv4 = [p for a, p in g4.paso(0.1) if a == GL.API_MOVE]
    chequear(mv and mv[0]["x"] < -0.1 and (not mv4 or abs(mv4[0]["x"]) < 1e-6),
             "puesto: con la pared a 15 cm de la cola retrocede (docking: margen 6 cm); el planificador ahi frena")
    g2.palanca(0.3)
    g2.orden_acople(0.3, 0.12, 0.0, 0.0)
    chequear(not g2.acople_activo(0.3), "puesto: moviendo las palancas manda el control")


# ------------------------------------------------------------------------------------------------ 4. nodo
def prueba_nodo():
    print("== go2_aruco (ROS de mentira): videohub -> codigos, camara, puestos")
    import json
    n, F = nodo_falso()
    from go2_v2 import aruco_nodo as AN
    reloj = [1000.0]
    n.ahora = lambda: reloj[0]
    chequear("/api/videohub/request" in n.pubs and "/api/videohub/response" in n.subs and n.det is not None,
             "pide fotos al videohub del Go2 (y tiene aruco)")
    od = F.Msg()
    od.pose.pose.position.x, od.pose.pose.position.y, od.pose.pose.position.z = 1.0, 2.0, L1_Z
    od.pose.pose.orientation.x = od.pose.pose.orientation.y = od.pose.pose.orientation.z = 0.0
    od.pose.pose.orientation.w = 1.0
    n.subs["/state_estimation"](od)
    cam = Camara()
    rng = np.random.default_rng(3)

    def respuesta(i, dist, lat=0.0):
        X = W - dist - (L1_X + AR.CAM["dx"])
        R_cm, t_cm, *_ = pose_en_camara(X, lat, 0.0, M_PARED, R_PARED)
        ok, jpg = cv2.imencode(".jpg", cam.foto(i, R_cm, t_cm, rng=rng), [cv2.IMWRITE_JPEG_QUALITY, 85])
        r = F.Msg()
        r.header.identity.api_id = 1001
        r.header.status.code = 0
        r.binary = list(np.frombuffer(jpg.tobytes(), np.uint8).astype(np.int8))      # int8[] como en unitree_api
        return r
    n.pedir_foto()
    chequear(n.pubs["/api/videohub/request"].salida[-1].header.identity.api_id == 1001, "el pedido: api 1001 (GetImageSample)")
    # sin punto guardado ni codigo visto: dice que hacer
    ok, msg = n.empezar("docking")
    chequear(not ok and "guardar docking" in msg, "go2v2 dock sin puesto guardado: '%s'" % msg)
    # 'go2v2 guardar docking' (herramientas) -> puntos.yaml; 'go2v2 ir docking' manda la meta a ese punto -> se arma
    with open(AN.RUTA_PUNTOS, "w") as f:
        f.write("docking: [1.5, 2.0, 1.5708]\nescalera: [5.0, 1.0]\ncocina: [0.0, 0.0]\n")   # docking: mirando a 90
    meta = F.Msg()
    meta.point.x, meta.point.y = 1.5, 2.0
    n.subs["/goal_point"](meta)
    chequear(n.aco is not None and n.aco["puesto"] == "docking" and n.aco["fase"] == "ir", "go2v2 ir docking: %s" % n.aco_msg)
    # llega (go2_metas: llego, a ~0.5 m) sin ver el codigo: 01/11 noche: termina de llegar EXACTO al punto guardado y con
    # su rumbo (90 grados) con el SLAM, y recien ahi busca
    n.subs["/go2/llegada"](F.Msg(data=json.dumps({"d": 0.4, "llego": True})))
    n.aco["t_fase"] -= 3.0
    n.lazo()
    n.lazo()
    cm = n.pubs["/go2/cmd_acople"].salida
    chequear(n.aco["fase"] == "precisar" and abs(n.aco["obj"][1] - 1.5708) < 1e-3 and cm
             and (abs(cm[-1].twist.angular.z) > 0.2 or abs(cm[-1].twist.linear.x) > 0.1),
             "llego sin ver el codigo: %s (vx %.2f, gira %.2f rad/s)" % (
                 n.aco_msg, cm[-1].twist.linear.x if cm else 0, cm[-1].twist.angular.z if cm else 0))
    od.pose.pose.position.x, od.pose.pose.position.y = 1.5, 2.0
    od.pose.pose.orientation.z, od.pose.pose.orientation.w = math.sin(1.5708 / 2), math.cos(1.5708 / 2)
    n.subs["/state_estimation"](od)
    for _ in range(80):                                      # ya esta: frena, se asienta y busca
        reloj[0] += 0.05
        n.lazo()
        if n.aco["fase"] != "precisar":
            break
    chequear(n.aco["fase"] == "buscar", "en el punto exacto y no lo ve: %s" % n.aco_msg)
    od.pose.pose.position.x, od.pose.pose.position.y = 1.0, 2.0
    od.pose.pose.orientation.z, od.pose.pose.orientation.w = 0.0, 1.0
    n.subs["/state_estimation"](od)
    n.subs["/go2/llegada"](F.Msg(data=json.dumps({"d": None, "llego": False})))
    otra = F.Msg()
    otra.point.x, otra.point.y = 0.0, 0.0
    n.subs["/goal_point"](otra)
    chequear(n.aco is None, "otra meta lo corta")
    n.subs["/api/videohub/response"](respuesta(0, 1.2, 0.1))
    cams = n.pubs["/go2/camara"].salida
    chequear(cams and cams[-1].encoding == "bgr8" and len(cams[-1].data) == cams[-1].height * cams[-1].step,
             "/go2/camara: la foto con los codigos marcados (%dx%d) para 'go2v2 camara'" % (
                 cams[-1].width if cams else 0, cams[-1].height if cams else 0))
    n.publicar()
    est = json.loads(n.pubs["/go2/aruco"].salida[-1].data)
    ve = {v["id"]: v for v in est["ve"]}
    chequear(0 in ve and abs(ve[0]["d"] - 1.2) < 0.05 and est["camara"]["ok"] and est["puestos"]["docking"]["punto"] == [1.5, 2.0],
             "/go2/aruco: ve el 0 a %.2f m, puestos %s" % (ve.get(0, {}).get("d", -1), est["puestos"]))
    j = F.Msg()
    j.header.frame_id = "joy"
    j.axes = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    j.buttons = [0] * 13
    j.buttons[10] = 1
    n.cb_joy(j)
    chequear(n.aco is not None and n.aco["puesto"] == "docking" and n.aco["fase"] == "acercar", "boton PS: %s" % n.aco_msg)
    for _ in range(3):
        n.lazo()
    cm = n.pubs["/go2/cmd_acople"].salida
    chequear(cm and cm[-1].twist.linear.x > 0.05, "se acerca: /go2/cmd_acople vx %.2f" % (cm[-1].twist.linear.x if cm else 0))
    j2 = F.Msg()
    j2.header.frame_id = "joy"
    j2.axes = list(j.axes)
    j2.buttons = [0] * 13
    n.cb_joy(j2)
    j2.buttons[3] = 1                                       # CUADRADO: la escalera (corta el docking)
    n.cb_joy(j2)
    chequear(n.aco is not None and n.aco["puesto"] == "escalera" and n.aco["fase"] == "ir", "CUADRADO: %s" % n.aco_msg)
    mts = n.pubs["/goal_point"].salida
    chequear(mts and abs(mts[-1].point.x - 5.0) < 1e-6 and n.pubs["/joy"].salida, "va al punto 'escalera' (meta + modo autonomo)")
    j3 = F.Msg()
    j3.header.frame_id = "joy"
    j3.axes = [0.0, 0.8, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    j3.buttons = [0] * 13
    n.cb_joy(j3)
    chequear(n.aco is None, "el stick lo cancela")
    # el final: retrocedio hasta el punto -> se sienta (escalera)
    n.empezar("escalera")
    a = n.aco
    a["fase"], a["t_fase"] = "retroceder", n.ahora()
    yaw = 0.0
    centro = np.array([1.0 - 0.3, 2.0])
    a["n"] = np.array([1.0, 0.0])                           # el codigo DETRAS del perro, mirando hacia el (+x)
    a["M"] = centro - a["n"] * (n.cola_dist + n.cola_m)    # justo a la distancia: listo
    n.lazo()
    chequear(n.aco is None and n.cli["sentar"].llamadas and not n.cli["acostar"].llamadas and "LISTO" in n.aco_msg,
             "al final de la escalera se SIENTA: %s" % n.aco_msg)


if __name__ == "__main__":
    que = sys.argv[1:] or ["pose", "ajuste", "dock", "llegada", "guardian", "nodo"]
    for q in que:
        globals()["prueba_" + q]()
    if FALLAS:
        print("FALLAN %d:\n  %s" % (len(FALLAS), "\n  ".join(FALLAS)))
        sys.exit(1)
    print("OK aruco")
