"""01/11 tarde: ARUCO (aruco.py, aruco_nodo.py) + marcha de escaleras y docking en go2_guardian. Sin ROS ni perro (~1 min):
la camara de la cara del Go2 SIMULADA (intrinsecas y distorsion de go2_ros2_sdk, 1280x720) dibujando el codigo de verdad.

  1. pose    detecta el codigo y mide distancia / rumbo / hacia donde mira, de 0.4 a 2.5 m y hasta 35 grados
  2. dock    el tramo final del docking en lazo cerrado (camara 8 Hz, control 20 Hz, perro con retardo): queda a 40 cm
             del codigo, derecho y centrado, desde 4 lugares de arranque
  3. guardian CUADRADO = marcha de escaleras (WalkStair 1049) <-> normal (FreeWalk 2045); al levantarse la vuelve a poner;
             el docking pasa por el guardian (freno de cercania) y las palancas lo cortan
  4. nodo    go2_aruco entero con el ROS de mentira: foto JPEG del videohub -> codigo 1 = marcha de escaleras, codigo 0 +
             'go2v2 dock' = se acerca; el control lo cancela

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


# ------------------------------------------------------------------------------------------------ 2. docking
def docking(X, Y, YAW, rng, T=30.0, dist=0.40):
    """Lazo cerrado del tramo final (lo mismo que hace go2_aruco en la fase 'acercar')."""
    cam = Camara() if not hasattr(docking, "cam") else docking.cam
    docking.cam = cam
    det = AR.Detector()
    servo = AR.Servo(dist=dist, brazo=L1_X + AR.CAM["dx"])
    dt = 0.02
    vel, cola, orden = np.zeros(3), [], np.zeros(3)
    visto, listo_desde, min_nariz = None, None, 9.0
    for it in range(int(T / dt)):
        t = it * dt
        c, s = math.cos(YAW), math.sin(YAW)
        if it % 6 == 0:                                                     # camara ~8 Hz
            R_cm, t_cm, l1, R_wb, C = pose_en_camara(X, Y, YAW, M_PARED, R_PARED)
            img = cam.foto(0, R_cm, t_cm, rng=rng)
            v = [e for e in det.detectar(img) if e[0] == 0]
            if v:
                R, tt = det.pose(v[0][1], cam.K, cam.D)
                p, n = AR.en_l1(R, tt)
                # la pose del SLAM con un poco de ruido
                ruido = rng.normal(0, 0.005, 3)
                ruido[2] = 0.0
                visto = AR.a_mapa(p, n, l1 + ruido, R_wb)
        if it % 2 == 0:                                                     # control 20 Hz
            l1 = np.array([X + L1_X * c, Y + L1_X * s, L1_Z])
            if visto is None:
                orden = np.zeros(3)
            else:
                pl, nl = AR.de_mapa(visto[0], visto[1], l1, YAW)
                vx, vy, wz, ok = servo.paso(pl, nl)
                orden = np.array([vx, vy, wz])
                if ok:
                    listo_desde = listo_desde if listo_desde is not None else t
                    if t - listo_desde > 0.8:
                        break
                else:
                    listo_desde = None
        cola.append(orden.copy())
        o = cola.pop(0) if len(cola) > 3 else np.zeros(3)                   # 60 ms de retardo + 0.15 s de inercia
        vel += (o - vel) * (dt / 0.15)
        X += (c * vel[0] - s * vel[1]) * dt
        Y += (s * vel[0] + c * vel[1]) * dt
        YAW += vel[2] * dt
        min_nariz = min(min_nariz, W - (X + 0.38 * math.cos(YAW)))
    camx = X + (L1_X + AR.CAM["dx"]) * math.cos(YAW)
    camy = Y + (L1_X + AR.CAM["dx"]) * math.sin(YAW)
    return dict(t=t, dist=W - camx, lat=camy, yaw=math.degrees(YAW), listo=listo_desde is not None, nariz=min_nariz)


def prueba_dock():
    print("== docking: el tramo final mirando el codigo")
    rng = np.random.default_rng(2)
    for nombre, (dx, y, yaw) in (("de frente a 1.2 m", (1.2, 0.0, 0.0)), ("corrido 30 cm, girado 20", (1.3, 0.30, 20.0)),
                                 ("corrido -45 cm, girado 10 (lo ve de reojo)", (1.0, -0.45, 10.0)),
                                 ("cerca y torcido", (0.75, 0.12, 12.0))):
        X = W - dx - (L1_X + AR.CAM["dx"]) * math.cos(math.radians(yaw))
        r = docking(X, y, math.radians(yaw), rng)
        chequear(r["listo"] and abs(r["dist"] - 0.40) < 0.045 and abs(r["lat"]) < 0.045 and abs(r["yaw"]) < 6.0
                 and r["nariz"] > 0.25,
                 "%-40s %s en %.1f s: camara a %.3f m del codigo, corrido %.1f cm, %.1f grados (nariz min a %.2f m)" % (
                     nombre, "LISTO" if r["listo"] else "NO termino", r["t"], r["dist"], 100 * r["lat"], r["yaw"],
                     r["nariz"]))


# ------------------------------------------------------------------------------------------------ 3. guardian
def prueba_guardian():
    print("== go2_guardian: marcha de escaleras y docking")
    from go2_v2 import guardian_logica as GL
    BOT = [0] * 13
    g = GL.Guardian(freewalk=True)

    def apretar(t, *nombres):
        b = list(BOT)
        for nm in nombres:
            b[GL.BOTON[nm]] = 1
        out = g.joystick(t, b)
        g.joystick(t + 0.01, list(BOT))
        return out

    def correr(t0, t1):
        out = []
        t = t0
        while t <= t1:
            out += g.paso(t)
            t += 0.02
        return out
    out = apretar(0.0, "cuadrado") + correr(0.0, 0.5)
    chequear(g.marcha == "escalera" and (GL.API_STOPMOVE, None) in out and (1049, {"data": True}) in out,
             "CUADRADO: para y manda WalkStair (1049, data true)")
    out = apretar(1.0, "cuadrado") + correr(1.0, 1.5)
    chequear(g.marcha == "normal" and (2045, {"data": True}) in out, "CUADRADO otra vez: FreeWalk (2045) = la normal")
    out = apretar(2.0, "share", "cuadrado")
    chequear(g.bloqueado and g.marcha == "normal", "SHARE + CUADRADO sigue siendo bloquear (no cambia la marcha)")
    g.desbloquear(2.1)
    g.acostar(3.0)
    correr(3.0, 3.6)
    out = g.poner_marcha(4.0, "escalera", "codigo 1") + correr(4.0, 4.5)
    chequear(g.marcha == "escalera" and (1049, {"data": True}) not in out, "acostado: se guarda (no manda nada)")
    g.levantar(5.0)
    out = correr(5.0, 9.0)
    apis = [a for a, _ in out]
    chequear(GL.API_STANDUP in apis and 1049 in apis and apis.index(1049) > apis.index(GL.API_FREEWALK),
             "al levantarse: StandUp ... FreeWalk y despues WalkStair otra vez")
    chequear(g.poner_marcha(10.0, "escalera") == [], "pedir la que ya tiene: nada")
    # docking: la orden de go2_aruco reemplaza al planificador, pasa por el freno, y las palancas lo cortan
    g2 = GL.Guardian(freewalk=False, freno=dict(largo=0.70, ancho=0.36, margen=0.12, margen_v=0.6))
    for t in (0.0, 0.1):
        g2.terreno(t)
        g2.pose(t, 0.0, 0.0, 0.0)
    g2.orden(0.0, 0.0, 0.0, 0.0, edad_odom=0.0)
    g2.orden_acople(0.1, 0.12, 0.03, 0.1)
    out = g2.paso(0.1)
    mv = [p for a, p in out if a == GL.API_MOVE]
    chequear(g2.acople_activo(0.1) and mv and abs(mv[0]["x"] - 0.12) < 0.02, "docking: Move con la orden de go2_aruco")
    g2.obstaculos(0.2, [(0.45, 0.0)])                       # algo 10 cm delante de la nariz
    g2.orden_acople(0.2, 0.12, 0.0, 0.0)
    g2.terreno(0.2)
    g2.pose(0.2, 0.0, 0.0, 0.0)
    out = g2.paso(0.2)
    mv = [p for a, p in out if a == GL.API_MOVE]
    chequear(not mv or abs(mv[0]["x"]) < 1e-6, "docking: con algo delante de la nariz el freno de cercania no deja avanzar")
    g2.palanca(0.3)
    g2.orden_acople(0.3, 0.12, 0.0, 0.0)
    chequear(not g2.acople_activo(0.3), "docking: moviendo las palancas manda el control")


# ------------------------------------------------------------------------------------------------ 4. nodo
def prueba_nodo():
    print("== go2_aruco (ROS de mentira): videohub -> codigos -> marcha / docking")
    sys.argv = ["x"]
    import prueba_nodos_sin_ros as F
    for t in ("CompressedImage", "Image"):
        setattr(sys.modules["sensor_msgs.msg"], t, F.tipo(t))
    cap = {}

    def spin(n):
        cap["n"] = n
        raise KeyboardInterrupt()
    sys.modules["rclpy"].spin = spin
    from go2_v2 import aruco_nodo as AN
    AN.RUTA_CAL = "/nonexistent/camara.yaml"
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
        # el perro en el origen mirando +x; el codigo a 'dist' m de la camara
        X = W - dist - (L1_X + AR.CAM["dx"])
        R_cm, t_cm, *_ = pose_en_camara(X, lat, 0.0, M_PARED, R_PARED)
        ok, jpg = cv2.imencode(".jpg", cam.foto(i, R_cm, t_cm, rng=rng), [cv2.IMWRITE_JPEG_QUALITY, 85])
        r = F.Msg()
        r.header.identity.api_id = 1001
        r.header.status.code = 0
        r.binary = list(np.frombuffer(jpg.tobytes(), np.uint8).astype(np.int8))      # int8[] como en unitree_api
        return r
    n.pedir_foto()
    chequear(n.pubs["/api/videohub/request"].salida and n.pubs["/api/videohub/request"].salida[-1].header.identity.api_id
             == 1001, "el pedido: api 1001 (GetImageSample)")
    n.subs["/api/videohub/response"](respuesta(1, 1.2))
    ms = n.pubs["/go2/marcha"].salida
    chequear(ms and ms[-1].data.startswith("escalera"), "codigo 1 a 1.2 m: pide la marcha de escaleras (%s)" % (
        ms[-1].data if ms else "nada"))
    n.subs["/api/videohub/response"](respuesta(1, 3.0))
    chequear(len(n.pubs["/go2/marcha"].salida) == len(ms), "codigo 1 a 3 m (lejos): nada")
    n.subs["/api/videohub/response"](respuesta(0, 1.0, 0.1))
    n.publicar()
    import json
    est = json.loads(n.pubs["/go2/aruco"].salida[-1].data)
    ve = {v["id"]: v for v in est["ve"]}
    chequear(0 in ve and abs(ve[0]["d"] - 1.0) < 0.05 and est["base"] is not None and est["camara"]["ok"],
             "/go2/aruco: ve el 0 a %.2f m (base en el mapa %s)" % (ve.get(0, {}).get("d", -1), est["base"]))
    res = n.srv_acoplar(None, F.Msg())
    chequear(res.success and n.aco is not None and n.aco["fase"] == "acercar", "go2v2 dock: %s" % res.message)
    for _ in range(3):
        n.lazo()
    cm = n.pubs["/go2/cmd_acople"].salida
    chequear(cm and cm[-1].twist.linear.x > 0.05, "se acerca: /go2/cmd_acople vx %.2f" % (cm[-1].twist.linear.x if cm else 0))
    j = F.Msg()
    j.header.frame_id = "joy"
    j.axes = [0.0, 0.8, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    j.buttons = [0] * 13
    n.cb_joy(j)
    chequear(n.aco is None and cm[-1].twist.linear.x == 0.0, "el stick del control lo cancela (y manda quieto)")
    j2 = F.Msg()
    j2.header.frame_id = "joy"
    j2.axes = [0.0] * 8
    j2.buttons = [0] * 13
    j2.buttons[10] = 1
    n.cb_joy(j2)
    chequear(n.aco is not None, "boton PS: empieza el docking")


if __name__ == "__main__":
    que = sys.argv[1:] or ["pose", "dock", "guardian", "nodo"]
    for q in que:
        globals()["prueba_" + q]()
    if FALLAS:
        print("FALLAN %d:\n  %s" % (len(FALLAS), "\n  ".join(FALLAS)))
        sys.exit(1)
    print("OK aruco")
