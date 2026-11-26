#!/usr/bin/env python3
"""19/11 go2_brazo: el myCobot 280 (M5, USB) con la webcam en la punta, montado en el lomo del Go2. Es el UNICO que mueve
el brazo y lee esa camara. La logica esta en brazo_logica.py / brazo_vision.py / brazo_cine.py (probadas sin ROS:
pruebas/prueba_brazo.py). Corre como script desde el launch (brazo:=true): no hace falta 'go2v2 instalar' para los
cambios de codigo; SI para pymycobot / YOLO la primera vez (Dockerfile).

CONTROL PS4:   R3 (apretar el stick derecho) = SEGUIR PERSONA (otra vez: vuelve a vigia)
               L3 (apretar el stick izquierdo) = PLEGAR / desplegar (vigia)
TERMINAL:      go2v2 brazo persona | objeto [clase] | vigia | plegar | asomarse | saludo | calibrar | estado | camara

Entradas:  /joy, /go2/brazo/orden (String), /go2/escalera (bajadas / caidas / subidas que ve el terreno),
           /go2/escalera_estado (maniobra de escalera = plegar), /go2/guardian_estado (acostado = plegar),
           TF map -> base_link (o /state_estimation), /terrain_map_go2 (obstaculos cerca), /way_point
Salidas:   /go2/brazo/estado (JSON, 2 Hz), /go2/brazo/veo (JSON: que es lo que el perro tenia en duda),
           /go2/brazo/bajada (JSON: veredicto de asomarse), /go2/brazo/camara (+ /compressed: la imagen con los
           recuadros), /go2/brazo/marcadores (el brazo, hacia donde mira y los veredictos en RViz),
           /go2/brazo/joint_states
"""
import collections
import glob
import json
import math
import os
import sys
import threading
import time

import numpy as np

try:
    from . import brazo_cine as BC
    from . import brazo_io as IO
    from . import brazo_logica as BL
    from . import brazo_vision as BV
except ImportError:  # corrido como script desde el launch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import brazo_cine as BC          # noqa: E402
    import brazo_io as IO            # noqa: E402
    import brazo_logica as BL        # noqa: E402
    import brazo_vision as BV        # noqa: E402

RUTA_CAL = os.path.expanduser("~/.go2_v2/brazo.yaml")
BOTON_L3, BOTON_R3 = 11, 12
EXCLUIR_CAM = ("integrated", "hp ", "wide vision", "truevision", "internal", "ir camera")


def leer_cal():
    try:
        import yaml
        with open(RUTA_CAL) as f:
            return yaml.safe_load(f) or {}
    except Exception:  # noqa: BLE001
        return {}


def guardar_cal(d):
    try:
        import yaml
        os.makedirs(os.path.dirname(RUTA_CAL), exist_ok=True)
        with open(RUTA_CAL, "w") as f:
            yaml.safe_dump(d, f, default_flow_style=False)
        return True
    except Exception:  # noqa: BLE001
        return False


def camaras():
    """[(dispositivo, nombre)] de /dev/video*."""
    out = []
    for dev in sorted(glob.glob("/dev/video*"), key=lambda s: int("".join(c for c in s if c.isdigit()) or 0)):
        n = os.path.basename(dev)
        try:
            with open("/sys/class/video4linux/%s/name" % n) as f:
                nombre = f.read().strip()
        except OSError:
            nombre = "?"
        out.append((dev, nombre))
    return out


def elegir_camara(param):
    """'auto': la primera que no sea la de la laptop (por el nombre); si no, la de numero mas alto."""
    if str(param) not in ("auto", ""):
        return int(param) if str(param).isdigit() else str(param)
    cams = camaras()
    buenas = [d for d, n in cams if not any(x in n.lower() for x in EXCLUIR_CAM)]
    if buenas:
        return buenas[0]
    return cams[-1][0] if cams else 0


def _angulos_ok(q):
    return isinstance(q, (list, tuple)) and len(q) == 6 and all(isinstance(v, (int, float)) for v in q) \
        and any(abs(v) > 1e-6 for v in q)


def probar_cobot(a, log, espera=8.0):
    """Al abrir el puerto el M5 (ESP32) se REINICIA (DTR/RTS) y tarda 2-3 s en arrancar: insistir hasta 'espera' s.
    Devuelve (angulos, diagnostico)."""
    t0 = time.monotonic()
    time.sleep(1.5)
    conectado, prendio = None, False
    while time.monotonic() - t0 < espera:
        try:
            q = a.get_angles()
        except Exception as e:  # noqa: BLE001
            q = "error %s" % e
        if _angulos_ok(q):
            return list(q), "ok"
        try:
            conectado = a.is_controller_connected()
        except Exception:  # noqa: BLE001
            pass
        if conectado == 1 and not prendio:      # el M5 contesta pero los servos no: puede que esten apagados
            try:
                a.power_on()
                log.warn("myCobot: el M5 contesta pero los servos no: mando power_on")
            except Exception:  # noqa: BLE001
                pass
            prendio = True
        time.sleep(0.4)
    if conectado == 1:
        return None, ("el M5 CONTESTA pero los servos NO dan angulos (%s): esta enchufada la fuente de 12 V del "
                      "brazo? se prenden las luces de las articulaciones?" % (q,))
    return None, ("el M5 NO contesta en %.0f s (%s): en su pantalla tiene que estar 'Transponder' -> 'USB UART'; "
                  "y que ningun otro programa tenga el puerto abierto (MyStudio, otro script)" % (espera, q))


def puertos_serie():
    return sorted(glob.glob("/dev/ttyUSB*")) + sorted(glob.glob("/dev/ttyACM*"))


def abrir_camara(cv2, dev, ancho, alto, fps, log):
    """V4L2 directo (con un path, OpenCV a veces prueba GStreamer y no abre), MJPG si se puede, y que llegue un cuadro."""
    num = int("".join(c for c in str(dev) if c.isdigit()) or 0)
    for fuente, back, mjpg in ((dev, cv2.CAP_V4L2, True), (num, cv2.CAP_V4L2, True), (num, cv2.CAP_V4L2, False),
                               (dev, cv2.CAP_ANY, False)):
        cap = cv2.VideoCapture(fuente, back)
        if not cap.isOpened():
            cap.release()
            continue
        if mjpg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, ancho)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, alto)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok = False
        for _ in range(20):
            ok, img = cap.read()
            if ok and img is not None:
                break
            time.sleep(0.05)
        if ok:
            log.info("camara del brazo: %s (%s) %dx%d%s" % (dev, dict(camaras()).get(str(dev), "?"), img.shape[1],
                                                             img.shape[0], " MJPG" if mjpg else ""))
            return cap
        cap.release()
    return None


def yaw_de_quat(o):
    return math.atan2(2.0 * (o.w * o.z + o.x * o.y), 1.0 - 2.0 * (o.y * o.y + o.z * o.z))


def T_de_quat(p, o):
    x, y, z, w = o.x, o.y, o.z, o.w
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return BC.T_de(R, [p.x, p.y, p.z])


def _clase():
    """La clase del nodo (aca adentro por los imports de ROS: las pruebas la sacan con un ROS de mentira)."""
    import rclpy
    from geometry_msgs.msg import Point, PointStamped
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage, Image, JointState, Joy, PointCloud2
    from std_msgs.msg import ColorRGBA, String
    from visualization_msgs.msg import Marker, MarkerArray
    try:
        import tf2_ros
    except ImportError:
        tf2_ros = None
    import cv2

    class NodoBrazo(Node):
        def __init__(self):
            super().__init__("go2_brazo")
            try:
                from rcl_interfaces.msg import ParameterDescriptor
                dinamico = ParameterDescriptor(dynamic_typing=True)   # 'camara:=0' llega como int, 'brazo_x:=0' tambien
            except ImportError:
                dinamico = None
            P = lambda k, v: self.declare_parameter(k, v, dinamico).value  # noqa: E731
            cal = leer_cal()
            self.conexion = str(P("conexion", "serial"))           # serial | socket | fake
            self.puerto = str(P("puerto", "auto"))           # auto = prueba /dev/ttyUSB* y /dev/ttyACM*
            self.baud = int(P("baud", 115200))
            self.host = str(P("host", "192.168.1.100"))
            self.cam_param = str(P("camara", "auto"))              # auto | 0 | /dev/video2 | falsa
            ancho, alto = int(P("ancho", 640)), int(P("alto", 480))
            self.fps = float(P("fps", 30.0))
            self.cam = BC.Camara(ancho, alto, float(P("hfov", 68.0)), roll_deg=float(cal.get("roll_deg", 0.0)),
                                 fx_escala=float(cal.get("fx_escala", 1.0)),
                                 girar_imagen=int(P("girar_imagen", 0)))
            mx = [float(P("montaje_x", cal.get("montaje_x", -0.05))), float(P("montaje_y", cal.get("montaje_y", 0.0))),
                  float(P("montaje_z", cal.get("montaje_z", 0.06)))]
            self.mont = BC.Montaje(mx, float(P("montaje_yaw", cal.get("montaje_yaw", 0.0))))
            self.br = BL.Brazo(self.cam, self.mont, v_plegar=float(P("v_plegar", 0.7)),
                               vel_max=int(P("vel_max", 70)), verificar_auto=bool(P("verificar_auto", True)),
                               quieto=bool(P("quieto", True)), auto_persona=bool(P("auto_persona", True)))
            self.n_persona = 0            # cuadros seguidos con una persona estando en vigia (para engancharse)
            self.publicar_img = bool(P("publicar_imagen", True))
            self.dudas_obst = bool(P("dudas_obstaculos", True))
            # 19/11: con el perro ACOSTADO se pliega (al pararse da un tiron). plegar_acostado:=false para probar el brazo
            # con el perro echado; OJO: no lo levantes con el brazo estirado
            self.plegar_acostado = bool(P("plegar_acostado", True))
            self.br.ordenar(0.0, str(P("modo_inicial", "vigia")))
            self.seg = BV.Seguidor3D("persona")
            self.lock = threading.RLock()
            self.hist_q = collections.deque(maxlen=90)   # (t, q) de cada frame: el detector va atrasado
            self.frame = None             # (t, img, q en ese momento)
            self.dets = (None, [], 0.0)
            self.det_img_q = None
            self.fps_med = 0.0
            self.perro = BL.Perro()
            self.pose_prev = None
            self.t_guardian = -1e9
            self.esc_activa = False
            self.dudas_esc = {}
            self.dudas_obs = []
            self.wp = None
            self.botones_prev = {}
            self.ultimo_veo = {}
            self.cal_paso = None
            self.fallas_arm = 0
            # el brazo
            arm, q0, err = None, None, ""
            if self.conexion == "fake":
                arm, q0 = IO.FakeCobot(BC.POSES["plegado"]), BC.POSES["plegado"]
            else:
                puertos = puertos_serie() if self.puerto == "auto" else [self.puerto]
                for pto in puertos:
                    try:
                        a = IO.connect(self.conexion, pto, self.baud, self.host, 9000)
                        q0, diag = probar_cobot(a, self.get_logger())
                        if q0 is not None:
                            arm, self.puerto = a, pto
                            break
                        err += "%s: %s; " % (pto, diag)
                    except Exception as e:  # noqa: BLE001
                        err += "%s: %s; " % (pto, e)
                if not puertos:
                    err = "no hay /dev/ttyUSB* ni /dev/ttyACM* (enchufalo ANTES de 'go2v2 lanzar')"
            if arm is None:
                self.get_logger().error("NO PUDE CONECTAR EL MYCOBOT: %s Sigo con el brazo SIMULADO. En el M5: "
                                        "'Transponder' -> 'USB UART'; puerto:=..." % err)
                arm, q0, self.conexion = IO.FakeCobot(BC.POSES["plegado"]), BC.POSES["plegado"], "fake"
            self.arm = IO.CobotWorker(arm, speed=50, rate_hz=15.0, state_hz=15.0, gripper_enabled=False,
                                      on_error=lambda m: self.get_logger().warn(m, throttle_duration_sec=5.0))
            self.get_logger().info("myCobot: %s %s (angulos al arrancar %s)" % (self.conexion, self.puerto, q0))
            # la camara
            self.cv2_mod = cv2
            self.cap = None
            dev = elegir_camara(self.cam_param) if self.cam_param != "falsa" else None
            if dev is not None:
                self.cap = abrir_camara(cv2, dev, ancho, alto, self.fps, self.get_logger())
                if self.cap is None and self.cam_param not in ("auto", ""):
                    # 19/11: la webcam cambia de numero si se reconecta (video2 -> video3): probar la que se llame bien
                    otra = elegir_camara("auto")
                    if otra != dev:
                        self.get_logger().warn("la camara %s no abre: pruebo %s (por el nombre)" % (dev, otra))
                        dev = otra
                        self.cap = abrir_camara(cv2, dev, ancho, alto, self.fps, self.get_logger())
                if self.cap is None:
                    self.get_logger().error("NO PUDE ABRIR LA CAMARA %s (camaras: %s). Sigo sin imagen. Otra app la "
                                            "tiene abierta? (cheese, el navegador...) o probar brazo_camara:=/dev/videoN"
                                            % (dev, camaras()))
            self.dev = dev
            self.det = BV.crear_detector(str(P("detector", "yolo")), log=lambda m: self.get_logger().warn(m))
            self.get_logger().info("detector: %s" % self.det.nombre)
            self._stop = False
            threading.Thread(target=self.lazo_camara, daemon=True).start()
            threading.Thread(target=self.lazo_detector, daemon=True).start()
            # ROS
            self.pub_est = self.create_publisher(String, "/go2/brazo/estado", 5)
            self.pub_veo = self.create_publisher(String, "/go2/brazo/veo", 5)
            self.pub_baj = self.create_publisher(String, "/go2/brazo/bajada", 5)
            self.pub_img = self.create_publisher(Image, "/go2/brazo/camara", 2)
            self.pub_imgc = self.create_publisher(CompressedImage, "/go2/brazo/camara/compressed", 2)
            self.pub_mk = self.create_publisher(MarkerArray, "/go2/brazo/marcadores", 2)
            self.pub_js = self.create_publisher(JointState, "/go2/brazo/joint_states", 5)
            self.create_subscription(Joy, "/joy", self.cb_joy, 10)
            self.create_subscription(String, "/go2/brazo/orden", self.cb_orden, 10)
            self.create_subscription(String, "/go2/escalera", self.cb_escalera, 5)
            self.create_subscription(String, "/go2/escalera_estado", self.cb_esc_estado, 5)
            self.create_subscription(String, "/go2/guardian_estado", self.cb_guardian, 5)
            self.create_subscription(Odometry, "/state_estimation", self.cb_odom, qos_profile_sensor_data)
            self.create_subscription(PointStamped, "/way_point", self.cb_wp, 5)
            if self.dudas_obst:
                self.create_subscription(PointCloud2, "/terrain_map_go2", self.cb_terreno, 2)
            self.tf_buf = None
            if tf2_ros is not None:
                self.tf_buf = tf2_ros.Buffer()
                self.tf_l = tf2_ros.TransformListener(self.tf_buf, self)
            self.Marker, self.MarkerArray, self.Point, self.ColorRGBA = Marker, MarkerArray, Point, ColorRGBA
            self.Image, self.CompressedImage, self.JointState, self.String = Image, CompressedImage, JointState, String
            self.cv2 = cv2
            self.create_timer(1.0 / 15.0, self.ciclo)
            self.create_timer(0.1, self.publicar_imagen)
            self.create_timer(0.5, self.publicar_estado)
            self.t_img = 0.0
            self.get_logger().info("go2_brazo listo: R3 = seguir persona, L3 = plegar / vigia. 'go2v2 brazo ...'")

        def ahora(self):
            return time.monotonic()

        # -------------------------------------------------------------------------------------- hilos
        def lazo_camara(self):
            n, t0 = 0, time.monotonic()
            rng = np.random.default_rng(0)
            while not self._stop:
                if self.cap is None:
                    img = (rng.random((self.cam.h, self.cam.w, 3)) * 40).astype(np.uint8)
                    time.sleep(1.0 / 10.0)
                    # sin camara: cada 5 s la vuelve a buscar (se enchufo despues / cambio de numero)
                    if self.cam_param != "falsa" and time.monotonic() - getattr(self, "t_busco_cam", 0.0) > 5.0:
                        self.t_busco_cam = time.monotonic()
                        dev = elegir_camara("auto")
                        if os.path.exists(str(dev)):
                            cap = abrir_camara(self.cv2_mod, dev, self.cam.w, self.cam.h, self.fps, self.get_logger())
                            if cap is not None:
                                self.cap, self.dev = cap, dev
                else:
                    ok, img = self.cap.read()
                    if not ok:
                        fallas = getattr(self, "fallas_cam", 0) + 1
                        self.fallas_cam = fallas
                        if fallas % 15 == 0:      # ~3 s sin imagen: se desenchufo / cambio de numero: reabrir
                            self.get_logger().warn("la camara del brazo no manda imagen: la busco de nuevo")
                            self.cap.release()
                            dev = elegir_camara("auto")
                            cap = abrir_camara(self.cv2_mod, dev, self.cam.w, self.cam.h, self.fps, self.get_logger())
                            if cap is not None:
                                self.cap, self.dev, self.fallas_cam = cap, dev, 0
                        time.sleep(0.2)
                        continue
                    self.fallas_cam = 0
                t = time.monotonic()
                q = self.arm.last_deg or list(self.br.q_obj)
                with self.lock:
                    self.frame = (t, img, np.array(q, float))
                    self.hist_q.append((t, self.frame[2]))
                n += 1
                if t - t0 > 2.0:
                    self.fps_med = n / (t - t0)
                    n, t0 = 0, t

        def lazo_detector(self):
            ult = None
            while not self._stop:
                with self.lock:
                    fr = self.frame
                if fr is None or fr[0] == ult:
                    time.sleep(0.01)
                    continue
                ult = fr[0]
                try:
                    t, dets, ms = self.det.detectar(fr[0], fr[1])
                except Exception as e:  # noqa: BLE001
                    self.get_logger().warn("detector: %s" % e, throttle_duration_sec=5.0)
                    time.sleep(0.2)
                    continue
                if t is not None and t != self.dets[0]:
                    qd = self._q_en(t)
                    with self.lock:
                        self.dets = (t, dets, ms)
                        self.det_img_q = qd
                time.sleep(0.005)

        def _q_en(self, t):
            """Los angulos del brazo cuando se tomo el frame t (el que el detector proceso, no el ultimo)."""
            with self.lock:
                if not self.hist_q:
                    return np.array(self.br.q_obj, float)
                return min(self.hist_q, key=lambda x: abs(x[0] - t))[1]

        # -------------------------------------------------------------------------------------- entradas
        def cb_joy(self, m):
            t = self.ahora()
            for b, modo in ((BOTON_R3, "persona"), (BOTON_L3, "plegado")):
                v = len(m.buttons) > b and bool(m.buttons[b])
                if v and not self.botones_prev.get(b, False):
                    self.br.alternar(t, modo)
                    if modo == "persona":
                        self.seg.reset()
                        self.seg.clase = "persona"
                    self.get_logger().warn("PS4 %s: brazo en %s" % ("R3" if b == BOTON_R3 else "L3",
                                                                     self.br.modo_pedido))
                self.botones_prev[b] = v

        def cb_orden(self, m):
            t = self.ahora()
            o = m.data.strip().lower()
            if o.startswith("calibrar"):
                self.cal_paso = {"fase": "ir", "t": t}
                self.get_logger().warn("calibrar la camara: el brazo se pone de cuello y gira la base 6 grados")
                return
            self.br.ordenar(t, o)
            if o.split()[:1] in (["persona"], ["objeto"], ["seguir"]):
                self.seg.reset()
                self.seg.clase = self.br.clase if self.br.modo_pedido == "objeto" else "persona"
                if self.seg.clase in ("*", ""):
                    self.seg.clase = None

        def cb_escalera(self, m):
            try:
                d = json.loads(m.data)
            except ValueError:
                return
            if not d.get("tipo") or "borde" not in d:
                return
            tipo = "caida" if d.get("caida") else d["tipo"]
            self.dudas_esc[tipo] = (self.ahora(), BL.Duda(tipo, [d["borde"][0], d["borde"][1], d.get("piso", 0.0)],
                                                          d.get("yaw", 0.0), d.get("ancho", 1.0), d.get("piso")))

        def cb_esc_estado(self, m):
            try:
                self.esc_activa = json.loads(m.data).get("estado", "libre") not in ("libre", None)
            except ValueError:
                pass

        def cb_guardian(self, m):
            try:
                d = json.loads(m.data)
            except ValueError:
                return
            self.perro.acostado = bool(d.get("acostado") or d.get("sentado")) and self.plegar_acostado
            self.t_guardian = self.ahora()

        def cb_wp(self, m):
            self.wp = (m.point.x, m.point.y)

        def cb_odom(self, m):
            """Si no hay TF, la pose del cuerpo sale de la del L1 (0.29 m adelante del centro, misma altura)."""
            t = self.ahora()
            T_l1 = T_de_quat(m.pose.pose.position, m.pose.pose.orientation)
            T = T_l1 @ BC.T_de(np.eye(3), [-0.2895, 0.0, 0.0])
            self._pose(t, T, desde_odom=True)

        def _pose(self, t, T, desde_odom=False):
            if desde_odom and self.tf_buf is not None and getattr(self, "_tf_ok", False):
                return
            if self.pose_prev is not None:
                t0, T0 = self.pose_prev
                dt = t - t0
                if 0.02 < dt < 1.0:
                    v = np.linalg.norm(T[:2, 3] - T0[:2, 3]) / dt
                    w = (math.atan2(T[1, 0], T[0, 0]) - math.atan2(T0[1, 0], T0[0, 0]))
                    w = (w + math.pi) % (2 * math.pi) - math.pi
                    self.perro.v = 0.7 * self.perro.v + 0.3 * v
                    self.perro.w = 0.7 * self.perro.w + 0.3 * w / dt
            self.pose_prev = (t, T)
            self.perro.T_mapa_base = T
            self.perro.pose_ok = True
            self.t_pose = t

        def _leer_tf(self, t):
            if self.tf_buf is None:
                return
            try:
                tr = self.tf_buf.lookup_transform("map", "base_link", self.rclpy.time.Time())
                q = tr.transform.rotation
                p = tr.transform.translation
                self._tf_ok = True
                self._pose(t, T_de_quat(p, q))
            except Exception:  # noqa: BLE001
                self._tf_ok = False

        def cb_terreno(self, m):
            """Obstaculos cerca (0.25-1.2 m de alto) a menos de 1.6 m adelante: la duda 'que es eso'."""
            t = self.ahora()
            if t - getattr(self, "t_obs", 0.0) < 0.5 or self.perro.T_mapa_base is None:
                return
            self.t_obs = t
            n = m.width * m.height
            if n == 0:
                self.dudas_obs = []
                return
            a = np.frombuffer(bytes(m.data), np.float32).reshape(n, m.point_step // 4)[:, :4]
            T = self.perro.T_mapa_base
            inv = BC.inv_T(T)
            pb = (inv[:3, :3] @ a[:, :3].T).T + inv[:3, 3]
            h = a[:, 3]
            k = (h > 0.25) & (h < 1.2) & (pb[:, 0] > 0.3) & (pb[:, 0] < 1.9) & (np.abs(pb[:, 1]) < 0.9)
            if k.sum() < 3:
                self.dudas_obs = []
                return
            i = int(np.argmin(np.hypot(pb[k, 0], pb[k, 1])))
            p = a[k][i, :3]
            self.dudas_obs = [BL.Duda("obstaculo", [p[0], p[1], p[2]], 0.0, 0.5, None, t)]

        # -------------------------------------------------------------------------------------- ciclo
        def ciclo(self):
            t = self.ahora()
            self._leer_tf(t)
            q = np.array(self.arm.last_deg or self.br.q_obj, float)
            p = self.perro
            p.escalera = self.esc_activa
            if t - getattr(self, "t_pose", -1e9) > 1.0:
                p.T_mapa_base = None
                p.v = p.w = 0.0
            if p.T_mapa_base is not None and self.wp is not None and p.v > 0.1:
                wb = self.mont.a_brazo(p.T_mapa_base, [self.wp[0], self.wp[1], 0.0])
                p.rumbo_brazo = math.atan2(wb[1], wb[0])
            else:
                p.rumbo_brazo = 0.0
            # dudas vigentes (las del terreno valen 3 s)
            dudas = [d for (tt, d) in self.dudas_esc.values() if t - tt < 3.0] + list(self.dudas_obs)
            self.br.poner_dudas(t, dudas)
            # el seguidor con la ultima deteccion
            with self.lock:
                td, dets, ms = self.dets
                qd = self.det_img_q
            if td is not None and td != getattr(self, "td_usada", None) and qd is not None:
                self.td_usada = td
                T_cam = self.cam.pose(qd)
                if self.br.modo_pedido == "vigia" and self.br.modo == "vigia" and self.br.auto_persona:
                    hay = [x for x in dets if x.clase in ("persona", "cara") and x.conf >= 0.5]
                    self.n_persona = self.n_persona + 1 if hay else 0
                    if self.n_persona >= 3:        # 3 cuadros seguidos: no se engancha a un falso positivo suelto
                        self.n_persona = 0
                        self.br.enganchar(t)
                        self.seg.reset()
                        self.seg.clase = "persona"
                        self.get_logger().info("brazo: veo una persona: me engancho")
                if self.br.modo_pedido in ("persona", "objeto"):
                    if not self.seg.activo:
                        self.seg.elegir(td, dets, T_cam, self.cam, self._img())
                    elif not self.seg.actualizar(td, dets, T_cam, self.cam, self._img()):
                        self.seg.avanzar(td)
                self._veo(t, dets, T_cam)
            if self.cal_paso is not None:
                r = self._calibrar(t, q)
            else:
                r = self.br.ciclo(t, q, p, self.seg if self.seg.activo else None)
            if r is not None:
                self.arm.set_target_deg(r[0], r[1])
            self.arm.set_led(self.br.led)
            # fotos para asomarse
            cual = self.br.quiere_foto()
            if cual:
                with self.lock:
                    fr = self.frame
                if fr is not None and fr[0] > t - 0.1:
                    self.br.dar_foto(cual, fr[1].copy(), self.cam.pose(fr[2]))
            c = self.br.para_calcular()
            if c is not None:
                ia, Ta, ib, Tb, borde, yaw, zp, ancho, duda = c
                res = BV.verificar_bajada(ia, Ta, ib, Tb, self.cam, borde, yaw, zp, ancho)
                self.br.resultado(t, res)
                out = {k: v for k, v in res.items() if k != "pts"}
                out.update(tipo=duda.tipo, donde=[round(float(duda.p[0]), 2), round(float(duda.p[1]), 2)])
                self.pub_baj.publish(self.String(data=json.dumps(out)))
                self.veredicto_mapa = (duda.p.copy(), res["veredicto"], t)
            for nivel, txt in self.br.eventos:
                if nivel == "warn":
                    self.get_logger().warn("brazo: " + txt)
                else:
                    self.get_logger().info("brazo: " + txt)
            self.br.eventos = []
            self.publicar_marcadores(q)

        def _img(self):
            with self.lock:
                return None if self.frame is None else self.frame[1]

        def _veo(self, t, dets, T_cam):
            """Vigia mirando una duda: que hay ahi (el recuadro que contiene el punto, o el mas cerca del centro)."""
            d = self.br.duda_actual
            if d is None or self.br.modo != "vigia" or self.perro.T_mapa_base is None:
                return
            if t - self.ultimo_veo.get(id(d), -1e9) < 1.0:
                return
            self.ultimo_veo[id(d)] = t
            pb = self.mont.a_brazo(self.perro.T_mapa_base, d.p)
            u, v, z = self.cam.proyectar(T_cam, pb)
            if z[0] <= 0:
                return
            cand = [x for x in dets if x.x1 - 20 <= u[0] <= x.x2 + 20 and x.y1 - 20 <= v[0] <= x.y2 + 20]
            if not cand:
                cand = sorted(dets, key=lambda x: math.hypot(x.centro[0] - u[0], x.centro[1] - v[0]))[:1]
                cand = [x for x in cand if math.hypot(x.centro[0] - u[0], x.centro[1] - v[0]) < 90]
            que = {"duda": d.tipo, "donde": [round(float(d.p[0]), 2), round(float(d.p[1]), 2)],
                   "dist": round(float(np.hypot(pb[0], pb[1])), 2)}
            if cand:
                x = max(cand, key=lambda x: x.conf)
                que.update(que=x.clase, conf=round(x.conf, 2))
                self.get_logger().info("brazo: el %s de adelante es: %s (%.0f %%)" % (d.tipo, x.clase, 100 * x.conf),
                                       throttle_duration_sec=3.0)
            else:
                que.update(que="nada que conozca", conf=0.0)
            self.ultimo_que = (d.p.copy(), que.get("que"), t)
            self.pub_veo.publish(self.String(data=json.dumps(que)))

        def _calibrar(self, t, q):
            """Mide como esta pegada la camara: gira la base 6 grados y ve para donde se corre la imagen."""
            c = self.cal_paso
            cv2 = self.cv2
            if c["fase"] == "ir":
                if np.abs(q - BC.POSES["cuello"]).max() < 1.5 and t - c["t"] > 1.0:
                    c.update(fase="foto0", t=t)
                return np.array(BC.POSES["cuello"]), 30
            if c["fase"] == "foto0" and t - c["t"] > 0.8:
                with self.lock:
                    fr = self.frame
                c.update(img0=cv2.cvtColor(fr[1], cv2.COLOR_BGR2GRAY).astype(np.float32), q0=fr[2], fase="girar", t=t)
            q1 = np.array(BC.POSES["cuello"])
            q1[0] += 6.0
            if c["fase"] == "girar":
                if np.abs(q - q1).max() < 0.8 and t - c["t"] > 1.0:
                    c.update(fase="foto1", t=t)
                return q1, 20
            if c["fase"] == "foto1" and t - c["t"] > 0.8:
                with self.lock:
                    fr = self.frame
                img1 = cv2.cvtColor(fr[1], cv2.COLOR_BGR2GRAY).astype(np.float32)
                (dx, dy), resp = cv2.phaseCorrelate(c["img0"], img1)
                # lo que diria el modelo: un punto lejos en el centro de la foto 0, donde cae en la 1
                T0, T1 = self.cam.pose(c["q0"]), self.cam.pose(fr[2])
                o, d = self.cam.rayo(T0, self.cam.cx, self.cam.cy)
                u, v, _ = self.cam.proyectar(T1, o + 3.0 * d)
                px, py = u[0] - self.cam.cx, v[0] - self.cam.cy
                ok = resp > 0.05 and math.hypot(dx, dy) > 5
                if ok:
                    roll = math.degrees(math.atan2(dy, dx) - math.atan2(py, px))
                    roll = (roll + 180.0) % 360.0 - 180.0
                    esc = math.hypot(dx, dy) / max(math.hypot(px, py), 1e-6)
                    cal = leer_cal()
                    roll_total = (cal.get("roll_deg", 0.0) + roll + 180.0) % 360.0 - 180.0
                    cal.update(roll_deg=round(roll_total, 1), fx_escala=round(cal.get("fx_escala", 1.0) * esc, 3))
                    guardar_cal(cal)
                    self.cam.poner_roll(roll_total)
                    self.cam.fx *= esc
                    self.cam.fy = self.cam.fx
                    self.get_logger().warn("CALIBRADO: la imagen se corrio (%.0f, %.0f) px y el modelo decia (%.0f, %.0f): "
                                           "camara girada %.1f grados, escala %.2f. Guardado en %s"
                                           % (dx, dy, px, py, roll_total, esc, RUTA_CAL))
                else:
                    self.get_logger().error("calibrar: la imagen no se corrio lo suficiente (%.1f, %.1f px, confianza "
                                            "%.2f): apunta la camara a algo con detalle (no una pared lisa)"
                                            % (dx, dy, resp))
                self.cal_paso = None
                return np.array(BC.POSES["cuello"]), 30
            return None

        # -------------------------------------------------------------------------------------- salidas
        def publicar_estado(self):
            t = self.ahora()
            s = self.seg
            d = {"modo": self.br.modo, "pedido": self.br.modo_pedido, "texto": self.br.texto, "riesgo": self.br.riesgo,
                 "conexion": self.conexion, "detector": self.det.nombre, "camara_fps": round(self.fps_med, 1),
                 "det_ms": round(self.dets[2], 1) if self.dets else None,
                 "angulos": [round(v, 1) for v in (self.arm.last_deg or [])],
                 "objetivo": None if not s.activo else {"clase": s.clase, "dist": round(float(np.linalg.norm(s.p)), 2),
                                                        "visto_hace_s": round(t - s.visto, 1)},
                 "perro": {"v": round(self.perro.v, 2), "pose": self.perro.T_mapa_base is not None,
                           "acostado": self.perro.acostado, "escalera": self.perro.escalera},
                 "dudas": [x.tipo for x in self.br.dudas],
                 "veredicto": None if self.br.veredicto is None else {
                     k: v for k, v in self.br.veredicto.items() if k != "pts"}}
            self.pub_est.publish(self.String(data=json.dumps(d)))
            js = self.JointState()
            js.header.stamp = self.get_clock().now().to_msg()
            js.name = BC.NOMBRES
            js.position = [math.radians(v) for v in (self.arm.last_deg or self.br.q_obj)]
            self.pub_js.publish(js)

        def publicar_imagen(self):
            if not self.publicar_img:
                return
            with self.lock:
                fr = self.frame
                td, dets, ms = self.dets
            if fr is None:
                return
            obj = self.seg.det if self.seg.activo and self.ahora() - self.seg.visto < 0.5 else None
            alerta = None
            if self.br.veredicto is not None and self.ahora() - getattr(self, "veredicto_mapa", (0, 0, -1e9))[2] < 8:
                alerta = "%s: %s" % (self.br.veredicto["veredicto"].upper(), self.br.veredicto["motivo"])
            img = BV.dibujar(fr[1], dets, obj, "%s | %s %.0f fps" % (self.br.texto, self.det.nombre.split()[0],
                                                                    self.fps_med),
                             "persona" if self.br.modo == "persona" else self.br.modo, alerta)
            st = self.get_clock().now().to_msg()
            m = self.Image()
            m.header.stamp, m.header.frame_id = st, "brazo_camara"
            m.height, m.width = img.shape[:2]
            m.encoding, m.step = "bgr8", img.shape[1] * 3
            m.data = img.tobytes()
            self.pub_img.publish(m)
            ok, buf = self.cv2.imencode(".jpg", img, [self.cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                c = self.CompressedImage()
                c.header = m.header
                c.format = "jpeg"
                c.data = buf.tobytes()
                self.pub_imgc.publish(c)

        def publicar_marcadores(self, q):
            Marker, P, C = self.Marker, self.Point, self.ColorRGBA
            st = self.get_clock().now().to_msg()
            ma = self.MarkerArray()
            lista = []
            T_bf, pts = BC.fk_todo(q)
            Tm = self.mont.T
            pb = (Tm[:3, :3] @ pts.T).T + Tm[:3, 3]

            def mk(i, tipo, frame="base_link"):
                m = Marker()
                m.header.stamp, m.header.frame_id = st, frame
                m.ns, m.id, m.type, m.action = "brazo", i, tipo, Marker.ADD
                m.pose.orientation.w = 1.0
                return m
            col = self.br.led
            m = mk(0, Marker.LINE_STRIP)
            m.scale.x = 0.03
            m.color = C(r=0.85, g=0.85, b=0.9, a=1.0)
            m.points = [P(x=float(x), y=float(y), z=float(z)) for x, y, z in pb]
            lista.append(m)
            m = mk(1, Marker.SPHERE_LIST)
            m.scale.x = m.scale.y = m.scale.z = 0.045
            m.color = C(r=col[0] / 255.0, g=col[1] / 255.0, b=col[2] / 255.0, a=1.0)
            m.points = [P(x=float(x), y=float(y), z=float(z)) for x, y, z in pb[1:]]
            lista.append(m)
            # lo que ve la camara (piramide) y hacia donde mira
            Tc = Tm @ self.cam.pose(q)
            o = Tc[:3, 3]
            esq = []
            for u, v in ((0, 0), (self.cam.w, 0), (self.cam.w, self.cam.h), (0, self.cam.h)):
                d = np.array([(u - self.cam.cx) / self.cam.fx, (v - self.cam.cy) / self.cam.fy, 1.0]) * 0.25
                esq.append(Tc[:3, :3] @ d + o)
            m = mk(2, Marker.LINE_LIST)
            m.scale.x = 0.008
            m.color = C(r=col[0] / 255.0, g=col[1] / 255.0, b=col[2] / 255.0, a=0.9)
            lin = []
            for i in range(4):
                lin += [o, esq[i], esq[i], esq[(i + 1) % 4]]
            m.points = [P(x=float(a[0]), y=float(a[1]), z=float(a[2])) for a in lin]
            lista.append(m)
            if self.br.mirar_p is not None:
                tgt = Tm[:3, :3] @ self.br.mirar_p + Tm[:3, 3]
                m = mk(3, Marker.ARROW)
                m.scale.x, m.scale.y, m.scale.z = 0.012, 0.03, 0.04
                m.color = C(r=1.0, g=1.0, b=1.0, a=0.6)
                m.points = [P(x=float(o[0]), y=float(o[1]), z=float(o[2])),
                            P(x=float(tgt[0]), y=float(tgt[1]), z=float(tgt[2]))]
                lista.append(m)
            m = mk(4, Marker.TEXT_VIEW_FACING)
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(pb[-1][0]), float(pb[-1][1]), \
                float(pb[-1][2]) + 0.15
            m.scale.z = 0.07
            m.color = C(r=1.0, g=1.0, b=1.0, a=1.0)
            m.text = self.br.texto
            lista.append(m)
            v = getattr(self, "veredicto_mapa", None)
            if v is not None and self.ahora() - v[2] < 30.0:
                m = mk(5, Marker.TEXT_VIEW_FACING, "map")
                m.pose.position.x, m.pose.position.y, m.pose.position.z = float(v[0][0]), float(v[0][1]), \
                    float(v[0][2]) + 0.4
                m.scale.z = 0.12
                rojo = v[1] == "real"
                m.color = C(r=1.0 if rojo else 0.2, g=0.2 if rojo else 1.0, b=0.3, a=1.0)
                m.text = {"real": "BAJADA REAL", "falsa": "falsa (reflejo)", "no_se": "no se (sin textura)"}[v[1]]
                lista.append(m)
            u = getattr(self, "ultimo_que", None)
            if u is not None and self.ahora() - u[2] < 5.0:
                m = mk(6, Marker.TEXT_VIEW_FACING, "map")
                m.pose.position.x, m.pose.position.y, m.pose.position.z = float(u[0][0]), float(u[0][1]), \
                    float(u[0][2]) + 0.6
                m.scale.z = 0.1
                m.color = C(r=0.4, g=0.8, b=1.0, a=1.0)
                m.text = "es: %s" % u[1]
                lista.append(m)
            ma.markers = lista
            self.pub_mk.publish(ma)

        def cerrar(self):
            """Al apagar: plegar despacio y esperar a que llegue (no dejarlo estirado sobre el perro)."""
            self.arm.set_target_deg(BC.POSES["plegado"], 30)
            t0 = time.monotonic()
            while time.monotonic() - t0 < 4.0:
                q = self.arm.last_deg
                if q is not None and np.abs(np.array(q) - BC.POSES["plegado"]).max() < 3.0:
                    break
                time.sleep(0.1)
            self._stop = True
            self.arm.close()
            self.det.cerrar()
            if self.cap is not None:
                self.cap.release()

    NodoBrazo.rclpy = rclpy
    return NodoBrazo


def main():
    NodoBrazo = _clase()
    rclpy = NodoBrazo.rclpy
    rclpy.init()
    n = NodoBrazo()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.cerrar()
        n.destroy_node()
        rclpy.try_shutdown()


def listar():
    for dev, nombre in camaras():
        print("%-14s %s" % (dev, nombre))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "camaras":
        listar()
        sys.exit(0)
    sys.exit(main())
