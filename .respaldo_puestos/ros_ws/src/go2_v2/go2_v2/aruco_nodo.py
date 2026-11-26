"""go2_aruco (01/11 tarde): codigos ARUCO con la camara de la cara del Go2 (la logica: aruco.py).

  ID 0 = BASE (docking). 'go2v2 dock' (servicio /go2/acoplar) o el boton PS del control:
         1. si no la ve y no sabe donde esta: gira en el sitio buscandola (una vuelta);
         2. si esta lejos (o no la ve pero ya la vio): va con la ruta (A*) a 1 m delante del codigo;
         3. el tramo final mirando el codigo (/go2/cmd_acople -> go2_guardian, con el freno de cercania): la camara a
            'base_dist' m del codigo, derecho, y se queda quieto ('acostar_en_base': ademas se echa).
         Las palancas del control, CIRCULO, 'go2v2 dock-cancelar' o el boton PS otra vez lo cancelan.
  ID 1 = ESCALERA: al verlo a menos de 'escalera_dist' m le pide al guardian la marcha de ESCALERAS (/go2/marcha).
         Vuelve a la normal con CUADRADO o 'go2v2 marcha normal' (o sola a los 'escalera_volver_s' s sin verlo, si > 0).

  Camara: 'fuente' = go2 (servicio videohub de Unitree por DDS: /api/videohub/request -> response con un JPEG) o un
  topico de imagen ('imagen_topico', sensor_msgs/CompressedImage o Image: una camara USB / RealSense).
  Publica /go2/aruco (JSON: lo que ve, la base, el docking). 'go2v2 aruco' lo muestra.
  'python3 aruco_nodo.py calibrar D' (go2v2 calibrar-camara D): con un codigo a D m de la camara corrige la escala.
"""
import json
import math
import os
import sys
import time

import numpy as np

try:
    from . import aruco as AR
except ImportError:                       # corrido como script (el launch: python3 .../aruco_nodo.py)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import aruco as AR                    # noqa: E402

API_VIDEO = 1001                          # videohub GetImageSample
RUTA_CAL = os.path.expanduser("~/.go2_v2/camara.yaml")


def leer_cal(ruta=RUTA_CAL):
    try:
        import yaml
        with open(ruta) as f:
            d = yaml.safe_load(f) or {}
        return {"ancho": int(d["ancho"]), "fx": float(d["fx"]), "fy": float(d["fy"]), "cx": float(d["cx"]),
                "cy": float(d["cy"]), "dist": [float(v) for v in d["dist"]]}
    except Exception:                     # noqa: BLE001  (sin archivo / roto: la tabla de aruco.py)
        return None


def escribir_cal(K, D, ancho, alto, ruta=RUTA_CAL, nota=""):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w") as f:
        f.write("# camara de la cara del Go2 ('go2v2 calibrar-camara') %s\n" % nota)
        f.write("ancho: %d\nalto: %d\nfx: %.3f\nfy: %.3f\ncx: %.3f\ncy: %.3f\ndist: [%s]\n" % (
            ancho, alto, K[0, 0], K[1, 1], K[0, 2], K[1, 2], ", ".join("%.6f" % v for v in D)))


def bytes_de(binary):
    """El 'binary' de unitree_api/Response (int8[] o uint8[], lista / array / bytes) -> bytes."""
    if isinstance(binary, (bytes, bytearray)):
        return bytes(binary)
    a = np.asarray(binary)
    return a.astype(np.int16).astype(np.uint8).tobytes() if a.dtype.kind == "i" else a.astype(np.uint8).tobytes()


def main_nodo():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.serialization import deserialize_message
    from geometry_msgs.msg import PointStamped, TwistStamped
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Joy
    from std_msgs.msg import Empty, String
    from std_srvs.srv import Trigger

    class NodoAruco(Node):
        def __init__(self):
            super().__init__("go2_aruco")
            P = self.declare_parameter
            self.fuente = str(P("fuente", "go2").value)
            self.topico = str(P("imagen_topico", "").value)
            self.hz = float(P("hz", 8.0).value)
            self.id_base = int(P("id_base", AR.ID_BASE).value)
            self.id_esc = int(P("id_escalera", AR.ID_ESCALERA).value)
            self.esc_dist = float(P("escalera_dist", 2.0).value)
            self.esc_volver = float(P("escalera_volver_s", 0.0).value)
            self.base_dist = float(P("base_dist", 0.40).value)        # m de la camara al codigo al terminar
            self.base_previa = float(P("base_previa", 1.0).value)     # m delante del codigo: hasta aca va con la ruta
            self.acostar_fin = bool(P("acostar_en_base", False).value)
            self.sensor_x = float(P("sensorOffsetX", 0.3).value)
            self.cam = dict(AR.CAM)
            for k in ("dx", "dy", "dz", "cabeceo"):
                self.cam[k] = float(P("cam_" + k, AR.CAM[k]).value)
            try:
                self.det = AR.Detector(str(P("diccionario", AR.DICCIONARIO).value), float(P("lado_m", AR.LADO_M).value))
            except ImportError as e:
                self.det = None
                self.get_logger().error("ARUCO APAGADO: %s" % e)
            self.servo = AR.Servo(dist=self.base_dist, brazo=self.sensor_x + self.cam["dx"], cam=self.cam)
            self.cal, self.t_cal = leer_cal(), 0.0
            self.Odometry, self.deser = Odometry, deserialize_message
            self.odom = None
            self.base = AR.Promedio()
            self.vistos = {}                       # id -> (t, p_mapa, n_mapa, d, rumbo)
            self.t_foto, self.n_fotos, self.t_pedido, self.ancho, self.alto = None, 0, 0.0, None, None
            self.ms = 0.0
            self.t_esc_pedido, self.t_esc_visto, self.esc_por_aruco = -1e9, -1e9, False
            self.aco = None                        # estado del docking (dict) o None
            self.aco_msg = ""
            self.prev_botones = []
            self.ids = iter(range(1, 1 << 30))
            self.pub_est = self.create_publisher(String, "/go2/aruco", 5)
            self.pub_marcha = self.create_publisher(String, "/go2/marcha", 5)
            self.pub_cmd = self.create_publisher(TwistStamped, "/go2/cmd_acople", 10)
            self.pub_meta = self.create_publisher(PointStamped, "/goal_point", 5)
            self.pub_joy = self.create_publisher(Joy, "/joy", 5)
            self.Twist, self.Punto, self.Joy, self.String = TwistStamped, PointStamped, Joy, String
            self.create_subscription(Odometry, "/state_estimation", self.cb_odom, qos_profile_sensor_data, raw=True)
            self.create_subscription(Joy, "/joy", self.cb_joy, 10)
            self.create_subscription(String, "/go2/llegada", self.cb_llegada, 5)
            self.create_subscription(Empty, "/reset_visibility_graph", self.cb_olvidar, 2)
            self.create_subscription(String, "/go2/reubicado", self.cb_olvidar, 2)
            self.llegada = {}
            if self.topico:
                self.fuente = "topico"
                if "compressed" in self.topico:
                    from sensor_msgs.msg import CompressedImage
                    self.create_subscription(CompressedImage, self.topico, self.cb_comprimida, qos_profile_sensor_data)
                else:
                    from sensor_msgs.msg import Image
                    self.create_subscription(Image, self.topico, self.cb_imagen, qos_profile_sensor_data)
            else:
                from unitree_api.msg import Request, Response
                self.Request = Request
                self.pub_video = self.create_publisher(Request, "/api/videohub/request", 5)
                self.create_subscription(Response, "/api/videohub/response", self.cb_video, 5)
                self.create_timer(1.0 / max(self.hz, 1.0), self.pedir_foto)
            self.create_service(Trigger, "/go2/acoplar", self.srv_acoplar)
            self.create_service(Trigger, "/go2/acople_cancelar", self.srv_cancelar)
            self.create_timer(0.05, self.lazo)
            self.create_timer(0.5, self.publicar)
            self.create_timer(5.0, self.revisar)
            self.get_logger().info("go2_aruco: camara %s; codigo %d = BASE ('go2v2 dock' o PS), %d = ESCALERA (marcha "
                                   "de escaleras a menos de %.1f m)" % (self.topico or "del Go2 (videohub)", self.id_base,
                                                                       self.id_esc, self.esc_dist))

        def ahora(self):
            return time.monotonic()

        # ------------------------------------------------------------------ camara
        def pedir_foto(self):
            t = self.ahora()
            if t - self.t_pedido < 0.9 / max(self.hz, 1.0):
                return
            r = self.Request()
            r.header.identity.id = next(self.ids)
            r.header.identity.api_id = API_VIDEO
            r.header.policy.noreply = False
            r.parameter = ""
            self.pub_video.publish(r)
            self.t_pedido = t

        def cb_video(self, m):
            try:
                if m.header.identity.api_id != API_VIDEO or m.header.status.code != 0:
                    return
                datos = bytes_de(m.binary)
            except AttributeError:
                return
            if datos:
                self.foto_jpeg(datos)

        def cb_comprimida(self, m):
            self.foto_jpeg(bytes_de(m.data))

        def cb_imagen(self, m):
            a = np.frombuffer(bytes_de(m.data), np.uint8)
            if m.encoding in ("mono8", "8UC1"):
                g = a.reshape(m.height, m.width)
            else:
                c = 4 if m.encoding in ("bgra8", "rgba8") else 3
                g = a.reshape(m.height, m.width, c).mean(axis=2).astype(np.uint8)
            self.foto(g)

        def foto_jpeg(self, datos):
            import cv2
            g = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_GRAYSCALE)
            if g is not None:
                self.foto(g)

        def foto(self, gris):
            t = self.ahora()
            self.t_foto = t
            self.n_fotos += 1
            self.alto, self.ancho = gris.shape[:2]
            if self.det is None:
                return
            pose = self.pose_l1()
            K, D = AR.intrinsecas(self.ancho, self.alto, self.cal)
            t0 = time.monotonic()
            for i, esq in self.det.detectar(gris):
                r = self.det.pose(esq, K, D)
                if r is None:
                    continue
                p, n = AR.en_l1(r[0], r[1], self.cam)
                d = float(np.hypot(p[0] - self.cam["dx"], p[1] - self.cam["dy"]))
                rumbo = math.degrees(math.atan2(p[1] - self.cam["dy"], p[0] - self.cam["dx"]))
                pm, nm = (p, n) if pose is None else AR.a_mapa(p, n, pose[0], pose[1])
                self.vistos[i] = (t, pm, nm, d, rumbo, p, n)
                if i == self.id_base and pose is not None:
                    self.base.agregar(t, pm, nm)
                elif i == self.id_esc:
                    self.vio_escalera(t, d)
            self.ms = 0.8 * self.ms + 0.2 * 1000 * (time.monotonic() - t0)

        def pose_l1(self):
            """(pos (3,), R (3x3), yaw) del L1 segun el SLAM, o None."""
            if self.odom is None:
                return None
            try:
                o = self.deser(self.odom, self.Odometry) if isinstance(self.odom, (bytes, bytearray)) else self.odom
                p, q = o.pose.pose.position, o.pose.pose.orientation
                R = AR.quat_a_R(float(q.x), float(q.y), float(q.z), float(q.w))
                return np.array([float(p.x), float(p.y), float(p.z)]), R, math.atan2(R[1, 0], R[0, 0])
            except (AttributeError, TypeError, ValueError):
                return None

        # ------------------------------------------------------------------ escalera
        def vio_escalera(self, t, d):
            if d > self.esc_dist:
                return
            self.t_esc_visto = t
            if t - self.t_esc_pedido > 3.0:
                self.pub_marcha.publish(self.String(data="escalera:codigo %d a %.1f m" % (self.id_esc, d)))
                self.t_esc_pedido = t
                self.esc_por_aruco = True
                self.get_logger().warn("ARUCO %d (escalera) a %.1f m: marcha de ESCALERAS" % (self.id_esc, d))

        # ------------------------------------------------------------------ entradas
        def cb_odom(self, m):
            self.odom = m

        def cb_llegada(self, m):
            try:
                self.llegada = json.loads(m.data)
            except ValueError:
                pass

        def cb_olvidar(self, _m):
            """SLAM de cero o reubicado: la base guardada esta en el mapa viejo."""
            self.base.borrar()
            if self.aco is not None:
                self.cancelar("el SLAM se reinicio / reubico")

        def cb_joy(self, m):
            if m.header.frame_id != "joy":          # solo el PS4 (go2v2 / RViz / metas mandan otros)
                return
            b = list(m.buttons)
            prev, self.prev_botones = self.prev_botones, b
            ps = len(b) > 10 and b[10] and not (len(prev) > 10 and prev[10])
            if ps:
                if self.aco is None:
                    self.empezar()
                else:
                    self.cancelar("boton PS")
                return
            if self.aco is not None:
                ejes = list(m.axes)
                palancas = any(abs(a) > 0.3 for i, a in enumerate(ejes) if i in (0, 1, 3, 4))
                otro = any(v and not (i < len(prev) and prev[i]) for i, v in enumerate(b) if i != 10)
                if palancas or otro:
                    self.cancelar("el control")

        def srv_acoplar(self, _req, res):
            ok, msg = self.empezar()
            res.success, res.message = ok, msg
            return res

        def srv_cancelar(self, _req, res):
            res.success = self.aco is not None
            self.cancelar("pedido")
            res.message = self.aco_msg
            return res

        # ------------------------------------------------------------------ docking
        def visto(self, i, edad=0.5):
            v = self.vistos.get(i)
            return v if v is not None and self.ahora() - v[0] <= edad else None

        def empezar(self):
            t = self.ahora()
            if self.det is None:
                return self.fin(False, "no puedo: OpenCV sin aruco (ver el log de go2_aruco)")
            if self.t_foto is None or t - self.t_foto > 2.0:
                return self.fin(False, "no llega imagen de la camara: no puedo ir a la base")
            if self.pose_l1() is None:
                return self.fin(False, "sin pose del SLAM")
            self.aco = {"fase": None, "t0": t, "t_fase": t, "giro": 0.0, "yaw_prev": None, "intentos": 0, "listo_desde": None}
            v = self.visto(self.id_base)
            if v is not None and v[3] < self.base_previa + 0.6:
                self.fase("acercar", "veo la base a %.2f m" % v[3])
            elif self.base.valor() is not None:
                self.fase("ir", "voy a la base")
            else:
                self.fase("buscar", "no se donde esta la base: giro buscando el codigo %d" % self.id_base)
            return True, self.aco_msg

        def fase(self, f, msg):
            self.aco["fase"], self.aco["t_fase"] = f, self.ahora()
            self.aco_msg = "DOCK: " + msg
            self.get_logger().warn(self.aco_msg)
            if f == "ir":
                p, n, _ = self.base.valor()
                obj = p[:2] + self.base_previa * n
                self.ir_a(obj[0], obj[1], p[2])
            elif f in ("acercar", "buscar"):
                self.parar_ruta()

        def fin(self, ok, msg):
            self.aco_msg = ("DOCK: " if not msg.startswith("DOCK") else "") + msg
            (self.get_logger().warn if ok else self.get_logger().error)(self.aco_msg)
            return ok, self.aco_msg

        def cancelar(self, por):
            if self.aco is None:
                return
            self.aco = None
            self.mandar(0.0, 0.0, 0.0)
            self.fin(False, "cancelado (%s)" % por)

        def joy(self, navegar):
            """Lo mismo que herramientas.joy_navegar / joy_quieto (el boton Goalpoint de RViz / 'go2v2 parar')."""
            j = self.Joy()
            j.header.frame_id = "go2v2"
            j.axes = [0.0, 0.0, -1.0, 0.0, 1.0, 1.0, 0.0, 0.0] if navegar else [0.0] * 8
            j.buttons = [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0] if navegar else [0] * 11
            return j

        def ir_a(self, x, y, z):
            j = self.joy(True)
            j.header.stamp = self.get_clock().now().to_msg()
            self.pub_joy.publish(j)
            m = self.Punto()
            m.header.stamp = j.header.stamp
            m.header.frame_id = "map"
            m.point.x, m.point.y, m.point.z = float(x), float(y), float(z)
            self.pub_meta.publish(m)

        def parar_ruta(self):
            """Que el pathFollower de CMU no siga a la meta de la ruta mientras el docking maneja (como 'go2v2 parar')."""
            j = self.joy(False)
            j.header.stamp = self.get_clock().now().to_msg()
            self.pub_joy.publish(j)

        def mandar(self, vx, vy, wz):
            m = self.Twist()
            m.header.stamp = self.get_clock().now().to_msg()
            m.header.frame_id = "vehicle"
            m.twist.linear.x, m.twist.linear.y, m.twist.angular.z = float(vx), float(vy), float(wz)
            self.pub_cmd.publish(m)

        def lazo(self):
            a = self.aco
            t = self.ahora()
            if self.esc_volver > 0 and self.esc_por_aruco and t - self.t_esc_visto > self.esc_volver:
                self.pub_marcha.publish(self.String(data="normal:no veo el codigo de escalera hace %.0f s" % self.esc_volver))
                self.esc_por_aruco = False
            if a is None:
                return
            pose = self.pose_l1()
            if t - a["t0"] > 150.0:
                self.aco = None
                self.mandar(0.0, 0.0, 0.0)
                self.fin(False, "no llegue a la base en 150 s")
                return
            v = self.visto(self.id_base)
            if a["fase"] == "buscar":
                if v is not None:
                    self.mandar(0.0, 0.0, 0.0)
                    self.fase("acercar" if v[3] < self.base_previa + 0.6 else "ir", "la encontre a %.2f m" % v[3])
                    return
                if pose is not None:
                    if a["yaw_prev"] is not None:
                        a["giro"] += abs(math.atan2(math.sin(pose[2] - a["yaw_prev"]), math.cos(pose[2] - a["yaw_prev"])))
                    a["yaw_prev"] = pose[2]
                if a["giro"] > 2 * math.pi + 0.3:
                    self.aco = None
                    self.mandar(0.0, 0.0, 0.0)
                    self.fin(False, "di una vuelta y no veo el codigo %d: acercame a la base" % self.id_base)
                    return
                self.mandar(0.0, 0.0, 0.35)
            elif a["fase"] == "ir":
                if v is not None and v[3] < self.base_previa + 0.6 and abs(v[4]) < 30.0:
                    self.fase("acercar", "veo la base a %.2f m: tramo final" % v[3])
                elif self.llegada.get("llego") and t - a["t_fase"] > 2.0:
                    if v is not None:
                        self.fase("acercar", "llegue delante de la base")
                    else:
                        self.fase("buscar", "llegue y no veo el codigo: giro buscandolo")
                        a["giro"], a["yaw_prev"] = 0.0, None
            elif a["fase"] == "acercar":
                bv = self.base.valor()
                if bv is None or pose is None:
                    self.mandar(0.0, 0.0, 0.0)
                    return
                vv = self.visto(self.id_base, 1.5)
                if vv is None:
                    self.mandar(0.0, 0.0, 0.0)
                    if t - max(a["t_fase"], self.vistos.get(self.id_base, (0,))[0]) > 4.0:
                        a["intentos"] += 1
                        if a["intentos"] > 2:
                            self.aco = None
                            self.fin(False, "pierdo el codigo %d una y otra vez: acercame a la base" % self.id_base)
                        else:
                            a["giro"], a["yaw_prev"] = 0.0, None
                            self.fase("buscar", "perdi el codigo: giro buscandolo")
                    return
                # la ULTIMA vista (no la mediana: la base no se mueve, pero de cerca se ve mejor) pasada a donde esta ahora
                p_l1, n_l1 = AR.de_mapa(vv[1], vv[2], pose[0], pose[2])
                vx, vy, wz, listo = self.servo.paso(p_l1, n_l1)
                if listo:
                    a["listo_desde"] = a["listo_desde"] or t
                    self.mandar(0.0, 0.0, 0.0)
                    if t - a["listo_desde"] > 0.8:
                        self.aco = None
                        e, eg = self.servo.errores(p_l1, n_l1)
                        self.fin(True, "EN LA BASE (a %.2f m del codigo, corrido %.1f cm, %.1f grados)" % (
                            float(np.hypot(*(p_l1 - [self.cam["dx"], self.cam["dy"]]))), 100 * e[1], math.degrees(eg)))
                        if self.acostar_fin:
                            self.acostar()
                else:
                    a["listo_desde"] = None
                    self.mandar(vx, vy, wz)

        def acostar(self):
            cli = self.create_client(Trigger, "/go2/acostar")
            if cli.service_is_ready():
                cli.call_async(Trigger.Request())

        # ------------------------------------------------------------------ estado
        def publicar(self):
            t = self.ahora()
            d = {"camara": {"fuente": self.fuente, "ok": self.t_foto is not None and t - self.t_foto < 2.0,
                            "hz": self.n_fotos * 2, "ancho": self.ancho, "alto": self.alto, "ms": round(self.ms, 1),
                            "calibrada": self.cal is not None},
                 "ve": [{"id": i, "d": round(v[3], 2), "rumbo": round(v[4], 1),
                         "x": round(float(v[1][0]), 2), "y": round(float(v[1][1]), 2)}
                        for i, v in sorted(self.vistos.items()) if t - v[0] < 1.0]}
            b = self.base.valor()
            d["base"] = None if b is None else {"x": round(float(b[0][0]), 2), "y": round(float(b[0][1]), 2),
                                                "hace_s": round(t - b[2], 1)}
            d["dock"] = None if self.aco is None else self.aco["fase"]
            d["dock_msg"] = self.aco_msg
            self.n_fotos = 0
            self.pub_est.publish(self.String(data=json.dumps(d)))

        def revisar(self):
            c = leer_cal()
            if c != self.cal:
                self.cal = c
                if c:
                    self.get_logger().warn("camara calibrada: fx %.1f (go2v2 calibrar-camara)" % c["fx"])
            if self.det is not None and (self.t_foto is None or self.ahora() - self.t_foto > 5.0):
                self.get_logger().warn("no llega imagen de la camara (%s) hace 5 s: sin aruco" % (
                    self.topico or "/api/videohub/response del Go2"), throttle_duration_sec=60.0)

    rclpy.init()
    n = NodoAruco()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


def calibrar(dist_m, segundos=6.0):
    """'go2v2 calibrar-camara D': un codigo (el 0 o el 1, 15 cm) derecho a D m de la camara, centrado. Compara la distancia
    que da la camara con la de verdad y corrige fx, fy (la distorsion queda la de fabrica)."""
    import rclpy
    from rclpy.node import Node
    from unitree_api.msg import Request, Response
    det = AR.Detector()
    rclpy.init()
    n = Node("go2_calibrar_camara")
    medidas, tam, ids = [], [], iter(range(1, 1 << 30))

    def cb(m):
        if m.header.identity.api_id != API_VIDEO or m.header.status.code != 0:
            return
        import cv2
        g = cv2.imdecode(np.frombuffer(bytes_de(m.binary), np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is None:
            return
        tam[:] = [g.shape[1], g.shape[0]]
        K, D = AR.intrinsecas(g.shape[1], g.shape[0], leer_cal())
        for _i, esq in det.detectar(g):
            r = det.pose(esq, K, D)
            if r is not None:
                medidas.append(float(r[1][2]))
    pub = n.create_publisher(Request, "/api/videohub/request", 5)
    n.create_subscription(Response, "/api/videohub/response", cb, 5)
    t0 = time.monotonic()
    while time.monotonic() - t0 < segundos:
        r = Request()
        r.header.identity.id = next(ids)
        r.header.identity.api_id = API_VIDEO
        r.header.policy.noreply = False
        pub.publish(r)
        rclpy.spin_once(n, timeout_sec=0.15)
    n.destroy_node()
    rclpy.try_shutdown()
    if len(medidas) < 5:
        print("no vi el codigo (%d vistas): derecho, centrado, a %.2f m y con luz" % (len(medidas), dist_m))
        return 1
    med = float(np.median(medidas))
    K, D = AR.intrinsecas(tam[0], tam[1], leer_cal())
    s = dist_m / med
    if not 0.7 < s < 1.4:
        print("la camara dice %.2f m y tu %.2f m: demasiado distinto (lado del codigo 15 cm?). No guardo" % (med, dist_m))
        return 1
    K[0, 0] *= s
    K[1, 1] *= s
    escribir_cal(K, D, tam[0], tam[1], nota="(%.2f m medidos, la camara decia %.3f)" % (dist_m, med))
    print("listo: la camara decia %.3f m (%d vistas) y son %.2f -> fx %.1f. Guardado en %s (go2_aruco lo toma solo)"
          % (med, len(medidas), dist_m, K[0, 0], RUTA_CAL))
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "calibrar":
        sys.exit(calibrar(float(sys.argv[2])))
    sys.exit(main_nodo())
