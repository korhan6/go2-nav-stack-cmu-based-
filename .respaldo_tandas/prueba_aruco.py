"""01/11 tarde: ARUCO (aruco.py, aruco_nodo.py) + marcha de escaleras y docking en go2_guardian. Sin ROS ni perro (~1 min):
la camara de la cara del Go2 SIMULADA (intrinsecas y distorsion de go2_ros2_sdk, 1280x720) dibujando el codigo de verdad.

  1. pose    detecta el codigo y mide distancia / rumbo / hacia donde mira, de 0.4 a 2.5 m y hasta 35 grados
  2. dock    el puesto en lazo cerrado (camara 8 Hz, control 20 Hz, perro con retardo): se acerca mirando el codigo,
             gira 180 y retrocede hasta dejar la cola a 25 cm, derecho y centrado, desde 4 lugares de arranque
  3. guardian sentarse (Sit) / levantarse de sentado (RiseSit); el puesto pasa por el guardian (freno de cercania) y las
             palancas lo cortan; CUADRADO ya no cambia la marcha (no existe en el firmware 1.1.x)
  4. nodo    go2_aruco entero con el ROS de mentira: foto JPEG del videohub -> /go2/camara y los codigos; 'go2v2 ir docking'
             / PS / CUADRADO arman el puesto; el control lo cancela; al final se sienta (escalera) o se acuesta (docking)

    python3 pruebas/prueba_aruco.py          (todo)
    python3 pruebas/prueba_aruco.py dock     (pose | dock | guardian | nodo)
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


def dist_pared(X, Y, YAW):
    """Distancia del cuerpo (caja) a la pared x = W (< 0 = choque)."""
    c, s = math.cos(YAW), math.sin(YAW)
    xs = [X + c * u - s * v for u in (HUELLA[0][0], HUELLA[0][1]) for v in (-HUELLA[0][2], HUELLA[0][2])]
    return W - max(xs)


def puesto(X, Y, YAW, rng, T=60.0, dist_vista=0.60, cola_dist=0.25, cola_m=0.35):
    """Lo que hace go2_aruco desde que ve el codigo: acercar (mirandolo) -> girar 180 -> retroceder. Lazo cerrado con la
    camara simulada (8 Hz), control a 20 Hz y el perro con retardo e inercia."""
    cam = puesto.cam if hasattr(puesto, "cam") else Camara()
    puesto.cam = cam
    det = AR.Detector()
    servo = AR.Servo(dist=dist_vista, brazo=L1_X + AR.CAM["dx"])
    atras = AR.Retroceso(dist_centro=cola_dist + cola_m)
    dt = 0.02
    vel, cola, orden = np.zeros(3), [], np.zeros(3)
    visto, vistas, fase, desde, M, n = None, [], "acercar", None, None, None
    min_pared, t_fases = 9.0, {}
    for it in range(int(T / dt)):
        t = it * dt
        c, s = math.cos(YAW), math.sin(YAW)
        l1 = np.array([X + L1_X * c, Y + L1_X * s, L1_Z])
        if it % 6 == 0 and fase == "acercar":                              # camara ~8 Hz
            R_cm, t_cm, l1c, R_wb, C = pose_en_camara(X, Y, YAW, M_PARED, R_PARED)
            v = [e for e in det.detectar(cam.foto(0, R_cm, t_cm, rng=rng)) if e[0] == 0]
            if v:
                R, tt = det.pose(v[0][1], cam.K, cam.D)
                p, nn = AR.en_l1(R, tt)
                ruido = rng.normal(0, 0.005, 3)
                ruido[2] = 0.0
                visto = AR.a_mapa(p, nn, l1c + ruido, R_wb)
                vistas.append(visto)
        if it % 2 == 0:                                                     # control 20 Hz
            orden = np.zeros(3)
            if fase == "acercar" and visto is not None:
                pl, nl = AR.de_mapa(visto[0], visto[1], l1, YAW)
                vx, vy, wz, ok = servo.paso(pl, nl)
                orden = np.array([vx, vy, wz])
                desde = (desde or t) if ok else None
                if ok and t - desde > 0.6:
                    ult = vistas[-15:]
                    M = np.median([q[0][:2] for q in ult], axis=0)
                    n = np.median([q[1] for q in ult], axis=0)
                    n = n / np.linalg.norm(n)
                    fase, desde, t_fases["acercar"] = "girar", None, t
            elif fase == "girar":
                w, ok = AR.giro_hacia(math.atan2(n[1], n[0]), YAW)
                orden = np.array([0.0, 0.0, w])
                desde = (desde or t) if ok else None
                if ok and t - desde > 0.4:
                    fase, desde, t_fases["girar"] = "retroceder", None, t
            elif fase == "retroceder":
                centro = np.array([X, Y])
                vx, vy, wz, ok = atras.paso(M, n, centro, YAW)
                orden = np.array([vx, vy, wz])
                if ok:
                    t_fases["retroceder"] = t
                    break
        cola.append(orden.copy())
        o = cola.pop(0) if len(cola) > 3 else np.zeros(3)                   # 60 ms de retardo + 0.15 s de inercia
        vel += (o - vel) * (dt / 0.15)
        X += (c * vel[0] - s * vel[1]) * dt
        Y += (s * vel[0] + c * vel[1]) * dt
        YAW += vel[2] * dt
        min_pared = min(min_pared, dist_pared(X, Y, YAW))
    cola_real = W - (X - cola_m * math.cos(YAW))           # la cola: detras del centro (mira para el otro lado)
    yaw_fin = math.degrees(AR.envolver(YAW - math.pi))     # mirando hacia -x (la cola al codigo)
    return dict(t=t, fases=t_fases, cola=cola_real, lat=Y, yaw=yaw_fin, listo="retroceder" in t_fases, pared=min_pared)


def prueba_dock():
    print("== puesto (docking / escalera): se acerca mirando el codigo, gira 180 y retrocede (la cola al codigo)")
    rng = np.random.default_rng(2)
    for nombre, (dx, y, yaw) in (("de frente a 1.4 m", (1.4, 0.0, 0.0)), ("corrido 30 cm, girado 20", (1.4, 0.30, 20.0)),
                                 ("corrido -45 cm, girado 10 (lo ve de reojo)", (1.2, -0.45, 10.0)),
                                 ("cerca y torcido", (0.9, 0.12, 12.0))):
        X = W - dx - (L1_X + AR.CAM["dx"]) * math.cos(math.radians(yaw))
        r = puesto(X, y, math.radians(yaw), rng)
        chequear(r["listo"] and abs(r["cola"] - 0.25) < 0.04 and abs(r["lat"]) < 0.04 and abs(r["yaw"]) < 5.0
                 and r["pared"] > 0.15,
                 "%-42s %s en %.1f s: cola a %.1f cm del codigo, corrido %.1f cm, %.1f grados; lo mas cerca de la pared "
                 "%.2f m" % (nombre, "LISTO" if r["listo"] else "NO termino", r["t"], 100 * r["cola"], 100 * r["lat"],
                             r["yaw"], r["pared"]))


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
    g2.obstaculos(0.2, [(-0.45, 0.0)])                      # algo 10 cm detras de la cola
    g2.orden_acople(0.2, -0.10, 0.0, 0.0)
    g2.terreno(0.2)
    g2.pose(0.2, 0.0, 0.0, 0.0)
    out = g2.paso(0.2)
    mv = [p for a, p in out if a == GL.API_MOVE]
    chequear(not mv or abs(mv[0]["x"]) < 1e-6, "puesto: con algo pegado a la cola el freno no deja retroceder")
    g2.palanca(0.3)
    g2.orden_acople(0.3, 0.12, 0.0, 0.0)
    chequear(not g2.acople_activo(0.3), "puesto: moviendo las palancas manda el control")


# ------------------------------------------------------------------------------------------------ 4. nodo
def prueba_nodo():
    print("== go2_aruco (ROS de mentira): videohub -> codigos, camara, puestos")
    import json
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
    n = cap["n"]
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
    # llega (go2_metas: llego) sin ver el codigo: gira hasta mirar como cuando se guardo (90 grados) y recien ahi busca
    n.subs["/go2/llegada"](F.Msg(data=json.dumps({"d": 0.4, "llego": True})))
    n.aco["t_fase"] -= 3.0
    n.lazo()
    n.lazo()
    cm = n.pubs["/go2/cmd_acople"].salida
    chequear(n.aco["fase"] == "orientar" and abs(n.aco["rumbo_obj"] - 1.5708) < 1e-3 and cm and cm[-1].twist.angular.z > 0.2,
             "llego sin ver el codigo: %s (gira a %.2f rad/s)" % (n.aco_msg, cm[-1].twist.angular.z if cm else 0))
    od.pose.pose.orientation.z, od.pose.pose.orientation.w = math.sin(1.5708 / 2), math.cos(1.5708 / 2)
    n.subs["/state_estimation"](od)
    n.lazo()
    n.aco["listo_desde"] -= 2.0
    n.lazo()
    chequear(n.aco["fase"] == "buscar", "ya mira como lo guardaste y no lo ve: %s" % n.aco_msg)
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
    que = sys.argv[1:] or ["pose", "dock", "guardian", "nodo"]
    for q in que:
        globals()["prueba_" + q]()
    if FALLAS:
        print("FALLAN %d:\n  %s" % (len(FALLAS), "\n  ".join(FALLAS)))
        sys.exit(1)
    print("OK aruco")
