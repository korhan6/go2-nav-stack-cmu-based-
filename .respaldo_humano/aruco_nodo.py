"""go2_aruco (01/11 tarde): codigos ARUCO con la camara de la cara del Go2 (la logica: aruco.py).

PUESTOS (01/11 tarde 2): llevas el perro delante del codigo y 'go2v2 guardar docking' (o 'guardar escalera'). Despues,
'go2v2 ir docking' (o 'go2v2 dock', o el boton PS) y 'go2v2 ir escalera' (o CUADRADO):
  1. va con la ruta (A*) al punto guardado (si no hay punto pero ya vio el codigo: 1 m delante de el);
  2. cuando ve el codigo se pone DELANTE (la camara a 'dist_vista' m, derecho y centrado) y lo MIRA quieto 1 s;
  3. GIRA en el sitio 180 grados (la cola hacia el codigo) y RETROCEDE hasta que la cola queda a 'cola_dist' m;
     (01/11 tarde 4: 2 y 3 por tandas a velocidades que el Go2 SI camina, aruco.Ajuste. Antes mandaba 5-15 cm/s para los
     ultimos cm y el perro se quedaba pisando delante del codigo para siempre)
  4. docking (codigo 0): se ACUESTA. escalera (codigo 1): se SIENTA. ('go2v2 levantar' / TRIANGULO lo para)
  Si al llegar no ve el codigo, gira en el sitio buscandolo (una vuelta). Las palancas, otro boton, una meta nueva o
  'go2v2 dock-cancelar' lo cortan. El tramo final pasa por go2_guardian (/go2/cmd_acople: freno de cercania incluido).

Camara: 'fuente' = go2 (servicio videohub de Unitree por DDS: /api/videohub/request -> response con un JPEG) o un topico
de imagen ('imagen_topico': sensor_msgs/CompressedImage o Image, una camara USB / RealSense). /go2/camara (Image, con los
codigos dibujados): 'go2v2 camara' la muestra. /go2/aruco (JSON): que ve, los puestos, el docking ('go2v2 aruco').
  python3 aruco_nodo.py calibrar D   ('go2v2 calibrar-camara D'): con un codigo a D m de la camara corrige la escala
  python3 aruco_nodo.py prueba       ('go2v2 camara' si no llega imagen): pide fotos al videohub y dice que pasa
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
RUTA_PUNTOS = os.path.expanduser("~/.go2_v2/puntos.yaml")          # los de 'go2v2 guardar NOMBRE' (herramientas.py)
RUTA_PRUEBA = os.path.expanduser("~/.go2_v2/camara_prueba")
# puesto -> (nombres con los que se puede guardar, que hace al final)
PUESTOS = {"docking": (("docking", "dock", "base"), "acostar"),
           "escalera": (("escalera", "escaleras"), "sentar"),
           # 01/11 noche: CASA = un punto guardado ('go2v2 guardar casa') al que llega EXACTO (posicion y rumbo con el SLAM),
           # sin codigo aruco: 'go2v2 ir casa' (o una meta a menos de 0.5 m de ahi). Al llegar se queda parado
           "casa": (("casa", "home"), None)}
BOTON_CUADRADO, BOTON_SHARE, BOTON_PS = 3, 8, 10


def leer_cal(ruta=None):
    ruta = ruta or RUTA_CAL
    try:
        import yaml
        with open(ruta) as f:
            d = yaml.safe_load(f) or {}
        return {"ancho": int(d["ancho"]), "fx": float(d["fx"]), "fy": float(d["fy"]), "cx": float(d["cx"]),
                "cy": float(d["cy"]), "dist": [float(v) for v in d["dist"]]}
    except Exception:                     # noqa: BLE001  (sin archivo / roto: la tabla de aruco.py)
        return None


def escribir_cal(K, D, ancho, alto, ruta=None, nota=""):
    ruta = ruta or RUTA_CAL
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w") as f:
        f.write("# camara de la cara del Go2 ('go2v2 calibrar-camara') %s\n" % nota)
        f.write("ancho: %d\nalto: %d\nfx: %.3f\nfy: %.3f\ncx: %.3f\ncy: %.3f\ndist: [%s]\n" % (
            ancho, alto, K[0, 0], K[1, 1], K[0, 2], K[1, 2], ", ".join("%.6f" % v for v in D)))


def leer_puntos(ruta=None):
    ruta = ruta or RUTA_PUNTOS
    try:
        import yaml
        with open(ruta) as f:
            d = yaml.safe_load(f) or {}
        # (x, y, rumbo o None): el rumbo (rad) lo guarda 'go2v2 guardar' desde el 01/11 tarde (3)
        return {str(k).lower(): (float(v[0]), float(v[1]), float(v[2]) if len(v) >= 3 else None) for k, v in d.items()}
    except Exception:                     # noqa: BLE001
        return {}


def punto_de(puesto, puntos):
    for nombre in PUESTOS[puesto][0]:
        if nombre in puntos:
            return puntos[nombre]
    return None


def bytes_de(binary):
    """El 'binary' de unitree_api/Response (int8[] o uint8[], lista / array / bytes) -> bytes."""
    if isinstance(binary, (bytes, bytearray)):
        return bytes(binary)
    a = np.asarray(binary)
    return a.astype(np.int16).astype(np.uint8).tobytes() if a.dtype.kind == "i" else a.astype(np.uint8).tobytes()


def dibujar(color, vistos, ancho=640):
    """La foto con los codigos marcados (verde, numero y distancia), achicada a 'ancho' px."""
    import cv2
    img = color.copy()
    for i, esq, d in vistos:
        cv2.polylines(img, [np.round(esq).astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 3)
        p = tuple(int(v) for v in esq.min(axis=0))
        cv2.putText(img, "%d  %.2f m" % (i, d), (p[0], max(30, p[1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
    if img.shape[1] > ancho:
        img = cv2.resize(img, (ancho, int(round(img.shape[0] * ancho / img.shape[1]))), interpolation=cv2.INTER_AREA)
    return img


def main_nodo():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.serialization import deserialize_message
    from geometry_msgs.msg import PointStamped, TwistStamped
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Image, Joy, PointCloud2
    from std_msgs.msg import Empty, String
    from std_srvs.srv import Trigger

    class NodoAruco(Node):
        def __init__(self):
            super().__init__("go2_aruco")
            P = self.declare_parameter
            self.fuente = str(P("fuente", "go2").value)
            self.topico = str(P("imagen_topico", "").value)
            self.hz = float(P("hz", 8.0).value)
            # 01/11 tarde (3): la camara SOLO cuando hace falta (un puesto en curso: 'hz'; alguien mirando /go2/camara: 5 Hz;
            # si no, una foto cada 1/hz_reposo s para saber que anda). Antes 8 fotos/s siempre por el mismo cable que la nube
            self.hz_reposo = float(P("hz_reposo", 0.5).value)
            self.ids = {"docking": int(P("id_base", AR.ID_BASE).value), "escalera": int(P("id_escalera", AR.ID_ESCALERA).value),
                        "casa": None}
            self.dist_vista = float(P("dist_vista", 0.60).value)     # m de la camara al codigo antes de girar
            self.cola_dist = float(P("cola_dist", 0.25).value)       # m de la cola al codigo al terminar
            self.cola_m = float(P("cola_m", 0.35).value)             # m del centro del cuerpo a la cola (huella)
            self.previa = float(P("base_previa", 1.0).value)         # m delante del codigo si no hay punto guardado
            self.sensor_x = float(P("sensorOffsetX", 0.3).value)
            self.cam = dict(AR.CAM)
            for k in ("dx", "dy", "dz", "cabeceo"):
                self.cam[k] = float(P("cam_" + k, AR.CAM[k]).value)
            try:
                self.det = AR.Detector(str(P("diccionario", AR.DICCIONARIO).value), float(P("lado_m", AR.LADO_M).value))
            except ImportError as e:
                self.det = None
                self.get_logger().error("ARUCO APAGADO: %s" % e)
            # 01/11 tarde (4): el tramo final por TANDAS a velocidades que el Go2 SI camina (por debajo de ~0.2 m/s pisa en el
            # sitio sin avanzar). Si en el log sale 'le mando moverse y NO se mueve' con el guardian mandando: subir estos
            # 01/11 noche: el Go2 de verdad camina y gira ~LA MITAD de lo que se le manda (girar_solo: Move z 0.5 -> 0.26
            # rad/s; docking: vx -0.25 -> 11 cm/s). Con 0.22 / 0.30 los empujones finales casi no lo movian ('falta 5
            # grados (quieto)' varias tandas) y todo tardaba el doble: minimos y maximos mas altos
            vmin = float(P("v_min_docking", 0.28).value)
            wmin = float(P("w_min_docking", 0.45).value)
            wmax = float(P("w_max_docking", 1.0).value)
            tol = float(P("tol_docking", 0.03).value)              # m: lo preciso que queda al final (y 3 grados)
            self.alto_l1 = float(P("alto_l1", 0.32).value)            # m del piso al L1 (parado): la pared sin el piso
            self.nube_medir = []
            self.brazo = self.sensor_x + self.cam["dx"]               # m del centro del cuerpo a la camara
            g = math.radians
            # 01/11 noche: mas rapido: asienta menos (0.4 s, como mucho 1.5), camina y gira a la vez (tramos largos), el
            # giro de 180 hasta 6 grados (antes 4) y al final 3 cm / 3 grados en vez de 2 / 2 (con 2 cm hacia 6-10 tandas de
            # empujones). Hacia la pared de cola: ver retroceder_pre
            rap = dict(asentar=0.4, asentar_max=1.5, w_min=wmin, w_max=max(wmin, wmax))
            self.aj = {"orientar": AR.Ajuste(solo_giro=True, tol_giro=g(8), tol_giro_final=g(20), tandas=3, **rap),
                       "acercar": AR.Ajuste(tol=0.08, tol_giro=g(8), tol_final=0.20, tol_giro_final=g(20), tandas=3,
                                            v_min=vmin, v_max=max(vmin, 0.45), giro_caminando=g(25), **rap),
                       "girar": AR.Ajuste(solo_giro=True, tol_giro=g(6), tol_giro_final=g(15), tandas=3, **rap),
                       # retrocede en 2 partes: rapido hasta 'antes_cola' m antes (corta antes: anticipo) y el final con
                       # empujones cortos a v_min: si se pasa, se pasa poco (01/11 noche: "se golpeo la punta de las patas")
                       "retroceder_pre": AR.Ajuste(tol=0.05, tol_giro=g(5), tol_final=0.12, tol_giro_final=g(12), tandas=2,
                                                   v_min=vmin, v_max=max(vmin, 0.30), anticipo=0.35, giro_caminando=g(15),
                                                   **rap),
                       "retroceder": AR.Ajuste(tol=tol, tol_giro=g(3), tol_final=2 * tol, tol_giro_final=g(5), tandas=6,
                                               v_min=vmin, v_max=vmin, anticipo=0.35, giro_caminando=g(15), **rap)}
            self.antes_cola = float(P("antes_cola", 0.10).value)
            # 01/11 noche: buscando el codigo gira a esto (antes 0.35: el Go2 gira ~la mitad de lo que se le manda y a 0.35
            # casi no se movia)
            self.w_buscar = float(P("w_buscar", 0.6).value)
            # 01/11 noche: LLEGADA EXACTA (docking y casa): el planificador da por llegado a ~0.5 m y sin mirar el rumbo; el
            # puesto termina de llegar con el SLAM hasta 'tol_llegada' m y 'tol_llegada_grados' del punto guardado (y su rumbo)
            tl = float(P("tol_llegada", 0.06).value)
            tlg = float(P("tol_llegada_grados", 4.0).value)
            self.aj["precisar"] = AR.Ajuste(tol=tl, tol_giro=g(tlg), tol_final=2 * tl, tol_giro_final=g(2 * tlg), tandas=4,
                                            v_min=vmin, v_max=max(vmin, 0.40), giro_caminando=g(25), **rap)
            self.ult_cmd = (0.0, 0.0, 0.0)
            self.guardian, self.t_guardian = {}, None
            self.diag = {}
            self.cal = leer_cal()
            self.Odometry, self.deser = Odometry, deserialize_message
            self.odom = None
            self.marcas = {}                        # id -> AR.Promedio (donde esta cada codigo en el mapa)
            self.vistos = {}                        # id -> (t, p_mapa, n_mapa, d, rumbo)
            self.t_foto, self.n_fotos, self.t_pedido, self.ancho, self.alto = None, 0, 0.0, None, None
            self.n_resp, self.ultimo_codigo = 0, None
            self.ms, self.t_cam = 0.0, 0.0
            self.aco = None                         # el puesto en curso (dict) o None
            self.aco_msg = ""
            self.meta_propia = None                 # (t, x, y) de la ultima meta que mande yo
            self.prev_botones = []
            self.llegada = {}
            self.cont = iter(range(1, 1 << 30))
            self.pub_est = self.create_publisher(String, "/go2/aruco", 5)
            self.pub_cmd = self.create_publisher(TwistStamped, "/go2/cmd_acople", 10)
            self.pub_meta = self.create_publisher(PointStamped, "/goal_point", 5)
            self.pub_joy = self.create_publisher(Joy, "/joy", 5)
            self.pub_cam = self.create_publisher(Image, "/go2/camara", 2)
            self.Twist, self.Punto, self.Joy, self.String, self.Image = TwistStamped, PointStamped, Joy, String, Image
            self.Trigger = Trigger
            self.create_subscription(Odometry, "/state_estimation", self.cb_odom, qos_profile_sensor_data, raw=True)
            self.create_subscription(Joy, "/joy", self.cb_joy, 10)
            self.create_subscription(String, "/go2/llegada", self.cb_llegada, 5)
            self.create_subscription(PointStamped, "/goal_point", self.cb_meta, 5)
            self.create_subscription(Empty, "/reset_visibility_graph", self.cb_olvidar, 2)
            self.create_subscription(String, "/go2/reubicado", self.cb_olvidar, 2)
            self.create_subscription(String, "/go2/guardian_estado", self.cb_guardian, 2)
            # 01/11 tarde (4): la pared donde esta el codigo, con el lidar (solo se lee mientras lo mira quieto: 'medir')
            self.create_subscription(PointCloud2, "/registered_scan", self.cb_nube, qos_profile_sensor_data)
            if self.topico:
                self.fuente = "topico"
                if "compressed" in self.topico:
                    from sensor_msgs.msg import CompressedImage
                    self.create_subscription(CompressedImage, self.topico, self.cb_comprimida, qos_profile_sensor_data)
                else:
                    self.create_subscription(Image, self.topico, self.cb_imagen, qos_profile_sensor_data)
            else:
                from unitree_api.msg import Request, Response
                self.Request = Request
                self.pub_video = self.create_publisher(Request, "/api/videohub/request", 5)
                self.create_subscription(Response, "/api/videohub/response", self.cb_video, 5)
                self.create_timer(1.0 / max(self.hz, 1.0), self.pedir_foto)
            self.create_service(Trigger, "/go2/acoplar", lambda q, r: self.srv_puesto("docking", r))
            self.create_service(Trigger, "/go2/ir_escalera", lambda q, r: self.srv_puesto("escalera", r))
            self.create_service(Trigger, "/go2/acople_cancelar", self.srv_cancelar)
            self.cli = {f: self.create_client(Trigger, "/go2/" + f) for f in ("acostar", "sentar")}
            self.create_timer(0.05, self.lazo)
            self.create_timer(0.5, self.publicar)
            self.create_timer(5.0, self.revisar)
            # 05/11: LUZ durante el DOCKING: la luz blanca de la cabeza del Go2 (API VUI de Unitree, brillo 0-10) al maximo
            # mientras dura el docking (para que la camara vea el codigo); al terminar o cancelarse vuelve a luz_normal
            self.luz_docking = int(P("luz_docking", 10).value)
            self.luz_normal = int(P("luz_normal", 0).value)
            self.luz_activa = False                 # al arrancar no toca la luz (solo al empezar y terminar un docking)
            self.t_luz = -1e9
            try:
                from unitree_api.msg import Request as _ReqVui
                self._ReqVui = _ReqVui
                self.pub_vui = self.create_publisher(_ReqVui, "/api/vui/request", 5)
                self.create_timer(0.2, self.luz)
            except ImportError:
                self.pub_vui = None
            self.get_logger().info("go2_aruco: camara %s. Codigo %d = docking (PS / 'go2v2 ir docking': gira, retrocede y se "
                                   "acuesta), %d = escalera (CUADRADO / 'go2v2 ir escalera': ... y se sienta). Guardar el "
                                   "puesto: 'go2v2 guardar docking' delante del codigo" % (
                                       self.topico or "del Go2 (videohub)", self.ids["docking"], self.ids["escalera"]))

        def ahora(self):
            return time.monotonic()

        # ------------------------------------------------------------------ camara
        def hz_ahora(self):
            if self.aco is not None:
                return self.hz
            try:
                if self.pub_cam.get_subscription_count() > 0:
                    return min(self.hz, 5.0)
            except (AttributeError, TypeError):
                pass
            return self.hz_reposo

        def camara_ok(self, t):
            return self.t_foto is not None and t - self.t_foto < max(2.0, 2.0 / max(self.hz_reposo, 0.1) + 1.0)

        def pedir_foto(self):
            t = self.ahora()
            hz = self.hz_ahora()
            if hz <= 0 or t - self.t_pedido < 0.9 / hz:
                return
            r = self.Request()
            r.header.identity.id = next(self.cont)
            r.header.identity.api_id = API_VIDEO
            r.header.policy.noreply = False
            r.parameter = ""
            self.pub_video.publish(r)
            self.t_pedido = t

        def cb_video(self, m):
            try:
                if m.header.identity.api_id != API_VIDEO:
                    return
                self.n_resp += 1
                self.ultimo_codigo = int(m.header.status.code)
                if self.ultimo_codigo != 0:
                    return
                datos = bytes_de(m.binary)
            except (AttributeError, TypeError, ValueError):
                return
            if datos:
                self.foto_jpeg(datos)

        def cb_comprimida(self, m):
            self.foto_jpeg(bytes_de(m.data))

        def cb_imagen(self, m):
            import cv2
            a = np.frombuffer(bytes_de(m.data), np.uint8)
            if m.encoding in ("mono8", "8UC1"):
                self.foto(cv2.cvtColor(a.reshape(m.height, m.width), cv2.COLOR_GRAY2BGR))
            else:
                c = 4 if m.encoding in ("bgra8", "rgba8") else 3
                img = a.reshape(m.height, m.width, c)[:, :, :3]
                self.foto(np.ascontiguousarray(img[:, :, ::-1] if m.encoding.startswith("rgb") else img))

        def foto_jpeg(self, datos):
            import cv2
            img = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                self.foto(img)

        def foto(self, color):
            import cv2
            t = self.ahora()
            self.t_foto = t
            self.n_fotos += 1
            self.alto, self.ancho = color.shape[:2]
            dib = []
            if self.det is not None:
                gris = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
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
                    dib.append((i, esq, d))
                    if pose is None:
                        continue
                    pm, nm = AR.a_mapa(p, n, pose[0], pose[1])
                    self.vistos[i] = (t, pm, nm, d, rumbo)
                    self.marcas.setdefault(i, AR.Promedio()).agregar(t, pm, nm)
                self.ms = 0.8 * self.ms + 0.2 * 1000 * (time.monotonic() - t0)
            if t - self.t_cam >= 0.2:                # /go2/camara a ~5 Hz ('go2v2 camara')
                self.t_cam = t
                img = dibujar(color, dib)
                m = self.Image()
                m.header.stamp = self.get_clock().now().to_msg()
                m.header.frame_id = "camara"
                m.height, m.width = int(img.shape[0]), int(img.shape[1])
                m.encoding, m.is_bigendian, m.step = "bgr8", 0, int(img.shape[1] * 3)
                m.data = img.tobytes()
                self.pub_cam.publish(m)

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

        # ------------------------------------------------------------------ entradas
        def cb_odom(self, m):
            self.odom = m

        def cb_llegada(self, m):
            try:
                self.llegada = json.loads(m.data)
            except ValueError:
                pass

        def cb_nube(self, m):
            if self.aco is None or self.aco["fase"] != "medir":
                return
            try:
                n = int(m.width) * int(m.height)
                of = {f.name: int(f.offset) for f in m.fields}
                paso = int(m.point_step)
                if n == 0 or not all(c in of for c in "xyz"):
                    return
                crudo = np.frombuffer(bytes_de(m.data), np.uint8, count=n * paso).reshape(n, paso)
                xyz = np.empty((n, 3), np.float64)
                for k, c in enumerate("xyz"):
                    xyz[:, k] = np.ascontiguousarray(crudo[:, of[c]:of[c] + 4]).view(np.float32)[:, 0]
            except (AttributeError, TypeError, ValueError):
                return
            self.nube_medir = (self.nube_medir + [xyz[np.isfinite(xyz).all(axis=1)]])[-30:]

        def cb_guardian(self, m):
            try:
                self.guardian, self.t_guardian = json.loads(m.data), self.ahora()
            except ValueError:
                pass

        def cb_olvidar(self, _m):
            """SLAM de cero o reubicado: donde vio los codigos esta en el mapa viejo."""
            self.marcas, self.vistos = {}, {}
            if self.aco is not None:
                self.cancelar("el SLAM se reinicio / reubico")

        def cb_meta(self, m):
            """'go2v2 ir docking' (o RViz cerca del punto guardado) arma el puesto; otra meta corta el que esta en curso."""
            x, y = float(m.point.x), float(m.point.y)
            mp = self.meta_propia
            if mp is not None and self.ahora() - mp[0] < 3.0 and math.hypot(x - mp[1], y - mp[2]) < 0.05:
                return                              # la mande yo
            puntos = leer_puntos()
            for puesto in PUESTOS:
                pt = punto_de(puesto, puntos)
                if pt is not None and math.hypot(x - pt[0], y - pt[1]) < 0.5:
                    if self.aco is None or self.aco["puesto"] != puesto:
                        self.empezar(puesto, desde_meta=True)
                    return
            if self.aco is not None:
                self.cancelar("meta nueva")

        def cb_joy(self, m):
            if m.header.frame_id != "joy":          # solo el PS4 (go2v2 / RViz / metas mandan otros)
                return
            b = list(m.buttons)
            prev, self.prev_botones = self.prev_botones, b

            def flanco(i):
                return len(b) > i and b[i] and not (len(prev) > i and prev[i])
            ejes = list(m.axes)
            otros = any(len(b) > i and b[i] for i in (4, 5, BOTON_SHARE))           # L1, R1, SHARE: son de otros
            gatillos = any(i < len(ejes) and ejes[i] < -0.1 for i in (2, 5))
            for boton, puesto in ((BOTON_PS, "docking"), (BOTON_CUADRADO, "escalera")):
                if flanco(boton) and not otros and not gatillos:
                    if self.aco is not None and self.aco["puesto"] == puesto:
                        self.cancelar("boton otra vez")
                    else:
                        self.empezar(puesto)
                    return
            if self.aco is not None:
                palancas = any(abs(a) > 0.3 for i, a in enumerate(ejes) if i in (0, 1, 3, 4))
                otro = any(flanco(i) for i in range(len(b)) if i not in (BOTON_PS, BOTON_CUADRADO))
                if palancas or otro or gatillos:
                    self.cancelar("el control")

        def srv_puesto(self, puesto, res):
            ok, msg = self.empezar(puesto)
            res.success, res.message = ok, msg
            return res

        def srv_cancelar(self, _req, res):
            res.success = self.aco is not None
            self.cancelar("pedido")
            res.message = self.aco_msg
            return res

        # ------------------------------------------------------------------ el puesto
        def visto(self, i, edad=0.5):
            v = self.vistos.get(i)
            return v if v is not None and self.ahora() - v[0] <= edad else None

        def empezar(self, puesto, desde_meta=False):
            t = self.ahora()
            nombre = puesto.upper()
            i = self.ids.get(puesto)
            if self.det is None and i is not None:
                return self.fin(False, "%s: no puedo, OpenCV sin aruco (ver el log de go2_aruco)" % nombre)
            if self.pose_l1() is None:
                return self.fin(False, "%s: sin pose del SLAM" % nombre)
            if self.aco is not None:
                self.cancelar("otro puesto")
            self.aco = {"puesto": puesto, "id": i, "fase": None, "t0": t, "t_fase": t, "giro": 0.0, "yaw_prev": None,
                        "intentos": 0, "listo_desde": None, "M": None, "n": None, "est": None}
            self.diag = {}
            camara = self.camara_ok(t) or i is None
            v = self.visto(i) if i is not None else None
            pt = punto_de(puesto, leer_puntos())
            mv = self.marcas.get(i) if i is not None else None
            if i is None and pt is None:
                self.aco = None
                return self.fin(False, "%s: no se donde es: llevalo ahi, mirando como queres que quede, y 'go2v2 guardar %s'"
                                % (nombre, puesto))
            if v is not None and v[3] < self.dist_vista + 1.0:
                self.fase("acercar", "veo el codigo %d a %.2f m" % (i, v[3]))
            elif desde_meta:
                self.fase("ir", "voy al punto guardado '%s'" % puesto)
            elif pt is not None:
                self.fase("ir", "voy al punto guardado '%s' (x %.2f, y %.2f)" % (puesto, pt[0], pt[1]))
                self.ir_a(pt[0], pt[1])
            elif mv is not None and mv.valor() is not None:
                p, n, _ = mv.valor()
                obj = p[:2] + self.previa * n
                self.fase("ir", "voy delante del codigo %d (lo vi antes)" % i)
                self.ir_a(obj[0], obj[1])
            else:
                self.aco = None
                return self.fin(False, "%s: no se donde es. Llevalo delante del codigo %d y 'go2v2 guardar %s'" % (
                    nombre, i, puesto))
            if not camara:
                self.get_logger().error("%s: OJO no llega imagen de la camara: va al punto pero no va a poder ver el "
                                        "codigo ('go2v2 camara')" % nombre)
            return True, self.aco_msg

        def fase(self, f, msg):
            self.aco["fase"], self.aco["t_fase"] = f, self.ahora()
            self.aco["giro"], self.aco["yaw_prev"], self.aco["listo_desde"] = 0.0, None, None
            self.aco_msg = "%s: %s" % (self.aco["puesto"].upper(), msg)
            self.get_logger().warn(self.aco_msg)
            if f in ("acercar", "medir"):
                self.marcas[self.aco["id"]] = AR.Promedio()      # de aca en adelante solo las vistas de cerca (medir: quieto)
            if f == "medir":
                self.nube_medir = []
            if f in self.aj:
                self.aj[f].reiniciar()
            if f == "retroceder":
                self.aj["retroceder_pre"].reiniciar()
                self.aco["pre_ok"] = False
            if f in ("acercar", "medir", "buscar", "girar", "retroceder", "orientar", "precisar"):
                self.parar_ruta()

        def fin(self, ok, msg):
            self.aco_msg = msg
            # 01/11 noche: una linea por nivel: rclpy no deja que la MISMA linea loguee con niveles distintos ('Logger
            # severity cannot be changed between calls'): el nodo se moria en el LISTO (despues de un error) sin acostarlo
            if ok:
                self.get_logger().warn(msg)
            else:
                self.get_logger().error(msg)
            return ok, msg

        def cancelar(self, por):
            if self.aco is None:
                return
            nombre = self.aco["puesto"].upper()
            self.aco = None
            self.mandar(0.0, 0.0, 0.0)
            self.fin(False, "%s: cancelado (%s)" % (nombre, por))

        def fallar(self, msg):
            nombre = self.aco["puesto"].upper()
            self.aco = None
            self.mandar(0.0, 0.0, 0.0)
            self.fin(False, "%s: %s" % (nombre, msg))

        def joy(self, navegar):
            """Lo mismo que herramientas.joy_navegar / joy_quieto (el boton Goalpoint de RViz / 'go2v2 parar')."""
            j = self.Joy()
            j.header.frame_id = "go2v2"
            j.header.stamp = self.get_clock().now().to_msg()
            j.axes = [0.0, 0.0, -1.0, 0.0, 1.0, 1.0, 0.0, 0.0] if navegar else [0.0] * 8
            j.buttons = [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0] if navegar else [0] * 11
            return j

        def ir_a(self, x, y):
            self.pub_joy.publish(self.joy(True))
            m = self.Punto()
            m.header.stamp = self.get_clock().now().to_msg()
            m.header.frame_id = "map"
            pose = self.pose_l1()
            m.point.x, m.point.y, m.point.z = float(x), float(y), float(pose[0][2]) if pose is not None else 0.0
            self.meta_propia = (self.ahora(), float(x), float(y))
            self.pub_meta.publish(m)

        def parar_ruta(self):
            """Que el pathFollower de CMU no siga a la meta de la ruta mientras maneja el puesto (como 'go2v2 parar')."""
            self.pub_joy.publish(self.joy(False))

        def mandar(self, vx, vy, wz):
            m = self.Twist()
            m.header.stamp = self.get_clock().now().to_msg()
            m.header.frame_id = "vehicle"
            m.twist.linear.x, m.twist.linear.y, m.twist.angular.z = float(vx), float(vy), float(wz)
            self.pub_cmd.publish(m)
            self.ult_cmd = (float(vx), float(vy), float(wz))

        def codigo_en_mapa(self, i):
            """Donde esta el codigo i en el mapa -> (M (2,), n (2,)) (mediana de las vistas de cerca, o la ultima) o None."""
            mv = self.marcas.get(i)
            val = mv.valor() if mv is not None else None
            if val is not None:
                return np.asarray(val[0][:2], np.float64), np.asarray(val[1][:2], np.float64)
            v = self.vistos.get(i)
            if v is not None:
                return np.asarray(v[1][:2], np.float64), np.asarray(v[2][:2], np.float64)
            return None

        @staticmethod
        def en_cuerpo(obj, centro, yaw):
            """Punto del mapa -> (adelante, izquierda) desde el centro del cuerpo."""
            d = np.asarray(obj[:2], np.float64) - np.asarray(centro[:2], np.float64)
            c, s = math.cos(yaw), math.sin(yaw)
            return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])

        def vigilar(self, t, centro, yaw, e=None, eg=None, est=None):
            """01/11 tarde (4): cada 2 s, en el log, que le falta, que le manda y que dice el guardian; y si le manda
            moverse hace 4 s y el perro no se mueve, POR QUE (esto faltaba: 'me acerco' y despues nada)."""
            a, d = self.aco, self.diag
            c = self.ult_cmd
            mov = math.hypot(c[0], c[1]) >= 0.05 or abs(c[2]) >= 0.1
            h = d.setdefault("hist", [])
            h.append((t, np.array(centro[:2], np.float64), yaw, mov))
            d["hist"] = h = [x for x in h if t - x[0] <= 4.0]
            g = self.guardian if self.t_guardian is not None and t - self.t_guardian < 3.0 else None
            if g is None:
                gtxt = "sin estado del guardian"
            else:
                gtxt = "guardian: docking %s, freno %s, parado por %s" % (
                    "si" if g.get("docking") else "NO", g.get("freno") or "-", g.get("parado_por") or "-")
            if d.get("t") is None or t - d["t"] >= 2.0:
                p = d.get("pose")
                movio = "" if p is None else ", en 2 s se movio %.0f cm y %.0f grados" % (
                    100 * float(np.hypot(*(np.asarray(centro[:2]) - p[0]))), math.degrees(abs(AR.envolver(yaw - p[1]))))
                falta = "" if e is None else "falta %.0f cm adelante, %.0f cm a la izquierda y %.0f grados (%s); " % (
                    100 * e[0], 100 * e[1], math.degrees(eg), est)
                self.get_logger().info("%s %s: %smando vx %.2f vy %.2f wz %.2f%s | %s" % (
                    a["puesto"].upper(), a["fase"], falta, c[0], c[1], c[2], movio, gtxt))
                d["t"], d["pose"] = t, (np.array(centro[:2], np.float64), yaw)
            if len(h) >= 20 and t - h[0][0] >= 3.5 and sum(x[3] for x in h) >= 0.8 * len(h) and \
                    t - d.get("t_aviso", -1e9) >= 8.0:
                dmax = max(float(np.hypot(*(x[1] - h[0][1]))) for x in h)
                gmax = max(abs(AR.envolver(x[2] - h[0][2])) for x in h)
                if dmax < 0.015 and gmax < math.radians(2.0):
                    if g is None:
                        por = "no llega /go2/guardian_estado: esta corriendo go2_guardian?"
                    elif not g.get("docking"):
                        por = "el guardian NO usa las ordenes del docking (palancas tocadas o manual?)"
                    elif g.get("parado_por"):
                        por = "el guardian lo para: %s" % g["parado_por"]
                    elif g.get("freno"):
                        por = "freno de cercania: algo %s" % g["freno"]
                    else:
                        por = ("el guardian manda Move y el perro no camina con esa velocidad: subir v_min_docking / "
                               "w_min_docking en el launch")
                    self.get_logger().warn("%s %s: le mando moverse hace %.0f s y NO se mueve (%s)" % (
                        a["puesto"].upper(), a["fase"], t - h[0][0], por))
                    d["t_aviso"] = t

        def rumbo_objetivo(self, a, pose):
            """Hacia donde mirar al llegar -> (rumbo rad, de donde sale) o None: hacia donde se vio el codigo en este mapa
            (si se vio), si no el rumbo con el que se guardo el puesto ('go2v2 guardar')."""
            mv = self.marcas.get(a["id"])
            val = mv.valor() if mv is not None else None
            if val is not None:
                d = np.asarray(val[0][:2]) - pose[0][:2]
                if float(np.hypot(d[0], d[1])) > 0.3:
                    return math.atan2(d[1], d[0]), "donde vi el codigo"
            pt = punto_de(a["puesto"], leer_puntos())
            if pt is not None and pt[2] is not None:
                return pt[2], "como lo guardaste"
            return None

        def objetivo_exacto(self, a):
            """01/11 noche: a donde termina de llegar exacto -> (posicion del L1 (2,), rumbo rad o None, de donde sale) o None.
            El punto guardado ('go2v2 guardar' guarda la pose del L1) mirando al codigo si se vio, si no con el rumbo con el
            que se guardo; sin punto guardado, delante del codigo visto antes (mirandolo)."""
            pt = punto_de(a["puesto"], leer_puntos())
            mv = self.marcas.get(a["id"]) if a["id"] is not None else None
            val = mv.valor() if mv is not None else None
            if pt is not None:
                pos = np.array(pt[:2], np.float64)
                if val is not None:
                    d = np.asarray(val[0][:2], np.float64) - pos
                    if float(np.hypot(d[0], d[1])) > 0.3:
                        return pos, math.atan2(d[1], d[0]), "mirando a donde vi el codigo"
                if pt[2] is not None:
                    return pos, pt[2], "con el rumbo con que lo guardaste"
                return pos, None, "sin rumbo guardado"
            if val is not None:
                p, n, _ = val
                return (np.asarray(p[:2], np.float64) + self.previa * np.asarray(n[:2], np.float64),
                        math.atan2(-n[1], -n[0]), "delante del codigo que vi")
            return None

        def lazo(self):
            a = self.aco
            if a is None:
                return
            t = self.ahora()
            pose = self.pose_l1()
            if t - a["t0"] > 180.0:
                return self.fallar("no termine en 3 minutos")
            if pose is None:
                return self.mandar(0.0, 0.0, 0.0)
            i, f = a["id"], a["fase"]
            v = self.visto(i) if i is not None else None
            yaw = pose[2]
            centro = pose[0][:2] - self.sensor_x * np.array([math.cos(yaw), math.sin(yaw)])
            if f == "ir":
                if v is not None and v[3] < self.dist_vista + 1.0 and abs(v[4]) < 30.0:
                    self.fase("acercar", "veo el codigo %d a %.2f m: me acerco" % (i, v[3]))
                elif self.llegada.get("llego") and t - a["t_fase"] > 2.0:
                    ob = self.objetivo_exacto(a)
                    if v is not None:
                        self.fase("acercar", "llegue y veo el codigo")
                    elif ob is not None:
                        a["obj"] = ob
                        self.fase("precisar", "llegue (el planificador): termino de llegar EXACTO al punto guardado (%s)"
                                  % ob[2])
                    else:
                        obj = self.rumbo_objetivo(a, pose)
                        if obj is None:
                            self.fase("buscar", "llegue y no veo el codigo %d: giro buscandolo" % i)
                        else:
                            a["rumbo_obj"] = obj[0]
                            self.fase("orientar", "llegue: giro a %s (%.0f grados)" % (obj[1], math.degrees(obj[0])))
            elif f == "precisar":
                # 01/11 noche: llegada exacta con el SLAM (posicion del L1 y rumbo del punto guardado)
                if v is not None and abs(v[4]) < 30.0:
                    self.mandar(0.0, 0.0, 0.0)
                    return self.fase("acercar", "veo el codigo %d a %.2f m: me pongo delante" % (i, v[3]))
                pos, h, _ = a["obj"]
                hh = yaw if h is None else h
                e = self.en_cuerpo(np.asarray(pos) - self.sensor_x * np.array([math.cos(hh), math.sin(hh)]), centro, yaw)
                eg = 0.0 if h is None else AR.envolver(h - yaw)
                vx, vy, wz, est = self.aj["precisar"].paso(t, e, eg)
                if est not in ("listo", "aceptado", "no"):
                    self.mandar(vx, vy, wz)
                    return self.vigilar(t, centro, yaw, e, eg, est)
                self.mandar(0.0, 0.0, 0.0)
                d_cm, g_gr = 100 * float(np.hypot(*e)), math.degrees(abs(eg))
                if i is None:                        # casa: listo
                    self.aco = None
                    return self.fin(est != "no", "%s: LISTO en el punto guardado (a %.0f cm y %.0f grados)%s" % (
                        a["puesto"].upper(), d_cm, g_gr, "" if est != "no" else " (no pude dejarlo mas exacto)"))
                self.fase("buscar", "en el punto guardado (a %.0f cm y %.0f grados) y no veo el codigo %d: giro buscandolo"
                          % (d_cm, g_gr, i))
            elif f == "orientar":
                # 01/11 tarde (3): llega mirando como cuando se guardo el puesto (o hacia donde vio el codigo): asi lo ve
                if v is not None and abs(v[4]) < 35.0:
                    self.mandar(0.0, 0.0, 0.0)
                    return self.fase("acercar", "veo el codigo %d a %.2f m: me pongo delante" % (i, v[3]))
                eg = AR.envolver(a["rumbo_obj"] - yaw)
                _, _, w, est = self.aj["orientar"].paso(t, (0.0, 0.0), eg)
                self.vigilar(t, centro, yaw, (0.0, 0.0), eg, est)
                if est not in ("listo", "aceptado", "no"):
                    a["listo_desde"] = None
                    return self.mandar(0.0, 0.0, w)
                self.mandar(0.0, 0.0, 0.0)
                a["listo_desde"] = a["listo_desde"] or t
                if t - a["listo_desde"] > 1.0:               # quieto 1 s mirando: 8 fotos para encontrarlo
                    self.fase("buscar", "mirando como lo guardaste y no veo el codigo %d: giro buscandolo" % i)
            elif f == "buscar":
                if v is not None:
                    self.mandar(0.0, 0.0, 0.0)
                    return self.fase("acercar", "lo encontre a %.2f m" % v[3])
                if a["yaw_prev"] is not None:
                    a["giro"] += abs(AR.envolver(yaw - a["yaw_prev"]))
                a["yaw_prev"] = yaw
                if a["giro"] > 2 * math.pi + 0.3:
                    return self.fallar("di una vuelta y no veo el codigo %d (la camara: 'go2v2 camara')" % i)
                self.mandar(0.0, 0.0, self.w_buscar)
            elif f == "acercar":
                # 01/11 tarde (4): DELANTE del codigo (la camara a dist_vista, mirandolo de frente) con la pose del SLAM y
                # donde se vio el codigo (no hace falta verlo todo el tiempo); por tandas (aruco.Ajuste)
                mc = self.codigo_en_mapa(i)
                if mc is None:
                    self.mandar(0.0, 0.0, 0.0)
                    if t - a["t_fase"] > 4.0:
                        self.fase("buscar", "perdi el codigo: giro buscandolo")
                    return
                M, n = mc
                e = self.en_cuerpo(M + (self.dist_vista + self.brazo) * n, centro, yaw)
                eg = AR.envolver(math.atan2(-n[1], -n[0]) - yaw)
                vx, vy, wz, est = self.aj["acercar"].paso(t, e, eg)
                if est not in ("listo", "aceptado", "no"):
                    self.mandar(vx, vy, wz)
                    return self.vigilar(t, centro, yaw, e, eg, est)
                self.mandar(0.0, 0.0, 0.0)
                self.fase("medir", "delante del codigo (%.0f cm y %.0f grados de donde queria): lo miro quieto" % (
                    100 * float(np.hypot(*e)), math.degrees(abs(eg))))
            elif f == "medir":
                # quieto mirandolo de frente: la mediana de estas vistas es donde esta el codigo (y hacia donde mira)
                self.mandar(0.0, 0.0, 0.0)
                mv = self.marcas.get(i)
                nv = len(mv.p) if mv is not None else 0
                if t - a["t_fase"] >= 1.0 and nv >= 4:
                    p, nn, _ = mv.valor()
                    M, nn = np.asarray(p[:2], np.float64), np.asarray(nn[:2], np.float64)
                    # hacia donde mira el codigo: la PARED del lidar (< 1 grado) si hay una pared derecha ahi; si no, la
                    # camara (+-3-5 grados de una foto a otra: la mediana lo baja, pero queda 1-3)
                    z0 = float(pose[0][2])
                    n2, M2, info = AR.pared(np.vstack(self.nube_medir) if self.nube_medir else np.zeros((0, 3)), M, nn,
                                            z_min=z0 - self.alto_l1 + 0.10, z_max=z0 + 0.8)
                    if n2 is not None:
                        fuente = "la pared del lidar: %d puntos, %.1f grados distinta de la camara" % (
                            info["puntos"], info["grados"])
                        M, nn = M2, n2
                    else:
                        fuente = "la camara (%s)" % info
                    a["M"], a["n"] = M, nn
                    cam = pose[0][:2] + self.cam["dx"] * np.array([math.cos(yaw), math.sin(yaw)])
                    return self.fase("girar", "medido (%d fotos, el codigo a %.2f m; hacia donde mira: %s): me doy "
                                              "vuelta" % (nv, float(np.hypot(*(a["M"] - cam))), fuente))
                if t - a["t_fase"] > 4.0:
                    a["intentos"] += 1
                    if a["intentos"] > 2:
                        return self.fallar("pierdo el codigo %d una y otra vez" % i)
                    self.fase("buscar", "no veo el codigo %d desde delante: giro buscandolo" % i)
            elif f == "girar":
                eg = AR.envolver(math.atan2(a["n"][1], a["n"][0]) - yaw)
                _, _, w, est = self.aj["girar"].paso(t, (0.0, 0.0), eg)
                if est not in ("listo", "aceptado", "no"):
                    self.mandar(0.0, 0.0, w)
                    return self.vigilar(t, centro, yaw, (0.0, 0.0), eg, est)
                self.mandar(0.0, 0.0, 0.0)
                self.fase("retroceder", "la cola hacia el codigo (%.0f grados de mas): retrocedo hasta %.0f cm" % (
                    math.degrees(abs(eg)), 100 * self.cola_dist))
            elif f == "retroceder":
                pre = not a.get("pre_ok")
                if pre and float(np.dot(centro - a["M"], a["n"])) - self.cola_m - self.cola_dist <= self.antes_cola + 0.05:
                    a["pre_ok"], pre = True, False         # ya esta a menos de eso: directo al final (no ir y volver)
                extra = self.antes_cola if pre else 0.0
                e = self.en_cuerpo(a["M"] + (self.cola_dist + extra + self.cola_m) * a["n"], centro, yaw)
                eg = AR.envolver(math.atan2(a["n"][1], a["n"][0]) - yaw)
                vx, vy, wz, est = self.aj["retroceder_pre" if pre else "retroceder"].paso(t, e, eg)
                if pre and est in ("listo", "aceptado", "no"):
                    a["pre_ok"] = True
                    self.get_logger().info("%s: a %.0f cm de donde va: el final despacio" % (
                        a["puesto"].upper(), 100 * float(np.hypot(*e)) + 100 * self.antes_cola))
                    return self.mandar(0.0, 0.0, 0.0)
                trabado = t - a["t_fase"] > 45.0
                cola = float(np.dot(centro - a["M"], a["n"])) - self.cola_m
                # 01/11 noche: "se golpeo la punta de las patas". Atras no ve (el cuerpo tapa al L1): 1) si ya quedo MAS
                # cerca que lo pedido (3 cm), nunca mas para atras (solo corrige hacia adelante); 2) si le manda retroceder
                # hace 2 s y en el ultimo 1.2 s no se movio, toco algo: para ahi y termina
                if vx < 0.0 and cola < self.cola_dist - 0.03:
                    vx = 0.0
                if vx < -0.1:
                    a.setdefault("t_atras", t)
                    atras = [x for x in a.get("atras", []) if t - x[0] <= 1.2] + [(t, np.array(centro[:2], np.float64))]
                else:
                    a.pop("t_atras", None)
                    atras = []
                a["atras"] = atras
                toco = (t - a.get("t_atras", t) >= 2.0 and len(atras) >= 10 and t - atras[0][0] >= 1.1
                        and float(np.hypot(*(atras[-1][1] - atras[0][1]))) < 0.015)
                if toco:
                    self.get_logger().warn("%s: le mando retroceder y no se mueve: toco algo atras, paro aca" % (
                        a["puesto"].upper()))
                if est not in ("listo", "aceptado", "no") and not trabado and not toco:
                    self.mandar(vx, vy, wz)
                    return self.vigilar(t, centro, yaw, e, eg, est)
                lado = float(np.dot(centro - a["M"], np.array([-a["n"][1], a["n"][0]])))
                final = PUESTOS[a["puesto"]][1]
                self.aco = None
                self.mandar(0.0, 0.0, 0.0)
                nota = ""
                if trabado or est == "no" or toco:
                    nota = " (no pude dejarlo mas preciso%s)" % (": trabado 45 s, freno?" if trabado else
                                                                 (": toco algo atras" if toco else ""))
                self.fin(True, "%s: LISTO, la cola a %.1f cm del codigo (corrido %.1f cm, %.1f grados)%s: %s" % (
                    a["puesto"].upper(), 100 * cola, 100 * lado, math.degrees(eg), nota,
                    "me acuesto" if final == "acostar" else "me siento"))
                cli = self.cli[final]
                if cli.service_is_ready():
                    cli.call_async(self.Trigger.Request())
                else:
                    self.get_logger().error("no encuentro /go2/%s (go2_guardian)" % final)

        # ------------------------------------------------------------------ estado
        def publicar(self):
            t = self.ahora()
            puntos = leer_puntos()
            d = {"camara": {"fuente": self.fuente, "ok": self.camara_ok(t), "pidiendo_hz": self.hz_ahora(),
                            "hz": self.n_fotos * 2, "ancho": self.ancho, "alto": self.alto, "ms": round(self.ms, 1),
                            "respuestas_videohub": self.n_resp, "codigo_videohub": self.ultimo_codigo,
                            "calibrada": self.cal is not None},
                 "ve": [{"id": i, "d": round(v[3], 2), "rumbo": round(v[4], 1),
                         "x": round(float(v[1][0]), 2), "y": round(float(v[1][1]), 2)}
                        for i, v in sorted(self.vistos.items()) if t - v[0] < 1.0],
                 "puestos": {p: {"codigo": self.ids.get(p), "al_final": PUESTOS[p][1],
                                 "punto": None if punto_de(p, puntos) is None else [
                                     round(punto_de(p, puntos)[0], 2), round(punto_de(p, puntos)[1], 2)],
                                 "grados": None if punto_de(p, puntos) is None or punto_de(p, puntos)[2] is None else
                                 round(math.degrees(punto_de(p, puntos)[2]), 0)} for p in PUESTOS},
                 "en_curso": None if self.aco is None else {"puesto": self.aco["puesto"], "fase": self.aco["fase"]},
                 "mensaje": self.aco_msg}
            self.n_fotos = 0
            self.pub_est.publish(self.String(data=json.dumps(d)))

        def luz(self):
            """Brillo de la luz de la cabeza: luz_docking mientras hay un docking en curso, luz_normal si no."""
            activo = self.aco is not None and self.aco.get("puesto") == "docking"
            t = self.ahora()
            if activo == self.luz_activa and not (activo and t - self.t_luz > 5.0):
                return
            nivel = max(0, min(10, self.luz_docking if activo else self.luz_normal))
            r = self._ReqVui()
            r.header.identity.id = next(self.cont)
            r.header.identity.api_id = 1005                      # VUI SetBrightness (unitree_sdk2: ROBOT_API_ID_VUI_SET_BRIGHTNESS)
            r.header.policy.noreply = True
            r.parameter = json.dumps({"brightness": nivel})
            self.pub_vui.publish(r)
            if activo != self.luz_activa:
                self.get_logger().info("luz de la cabeza: %d (%s)" % (nivel, "docking" if activo else "fin del docking"))
            self.luz_activa, self.t_luz = activo, t

        def revisar(self):
            c = leer_cal()
            if c != self.cal:
                self.cal = c
                if c:
                    self.get_logger().warn("camara calibrada: fx %.1f (go2v2 calibrar-camara)" % c["fx"])
            if not self.camara_ok(self.ahora()):
                if self.topico:
                    q = "no llega nada por %s" % self.topico
                elif self.n_resp == 0:
                    q = "el videohub del Go2 no contesta (/api/videohub/response)"
                else:
                    q = "el videohub contesta con error %s" % self.ultimo_codigo
                self.get_logger().warn("CAMARA: sin imagen: %s. 'go2v2 camara' lo prueba" % q,
                                       throttle_duration_sec=60.0)

    rclpy.init()
    n = NodoAruco()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


def _pedir_fotos(segundos, cb_foto):
    """Pide fotos al videohub 'segundos' s. -> (respuestas, codigos de error vistos, bytes de la ultima)."""
    import rclpy
    from rclpy.node import Node
    from unitree_api.msg import Request, Response
    rclpy.init()
    n = Node("go2_camara_prueba")
    info = {"resp": 0, "codigos": {}, "bytes": 0}
    cont = iter(range(1, 1 << 30))

    def cb(m):
        if m.header.identity.api_id != API_VIDEO:
            return
        info["resp"] += 1
        c = int(m.header.status.code)
        info["codigos"][c] = info["codigos"].get(c, 0) + 1
        if c == 0:
            b = bytes_de(m.binary)
            info["bytes"] = len(b)
            cb_foto(b)
    pub = n.create_publisher(Request, "/api/videohub/request", 5)
    n.create_subscription(Response, "/api/videohub/response", cb, 5)
    t0 = time.monotonic()
    while time.monotonic() - t0 < segundos:
        r = Request()
        r.header.identity.id = next(cont)
        r.header.identity.api_id = API_VIDEO
        r.header.policy.noreply = False
        pub.publish(r)
        rclpy.spin_once(n, timeout_sec=0.15)
    n.destroy_node()
    rclpy.try_shutdown()
    return info


def prueba(segundos=5.0):
    """'go2v2 camara' cuando no llega imagen: pide fotos al videohub y dice que pasa (y guarda la ultima)."""
    import cv2
    det = None
    try:
        det = AR.Detector()
    except ImportError as e:
        print("OpenCV sin aruco: %s" % e)
    ult = {}

    def foto(b):
        img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            ult["img"] = img
    info = _pedir_fotos(segundos, foto)
    lineas = ["videohub del Go2 (%.0f s pidiendo fotos): %d respuestas, codigos %s, ultima foto %d bytes"
              % (segundos, info["resp"], info["codigos"], info["bytes"])]
    if info["resp"] == 0:
        lineas.append("NO CONTESTA: el servicio de video del Go2 no responde por DDS (con el Air puede no estar). Opcion: "
                      "una camara USB en la laptop/el perro ('imagen_topico' de go2_aruco)")
    elif "img" not in ult:
        lineas.append("contesta pero sin foto (codigo de error de Unitree arriba)")
    else:
        img = ult["img"]
        vistos = []
        if det is not None:
            K, D = AR.intrinsecas(img.shape[1], img.shape[0], leer_cal())
            for i, esq in det.detectar(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)):
                r = det.pose(esq, K, D)
                if r is not None:
                    p, _ = AR.en_l1(r[0], r[1])
                    vistos.append((i, esq, float(np.hypot(p[0] - AR.CAM["dx"], p[1]))))
        cv2.imwrite(RUTA_PRUEBA + ".jpg", dibujar(img, vistos, ancho=img.shape[1]))
        lineas.append("FOTO OK: %dx%d, codigos: %s" % (img.shape[1], img.shape[0],
                                                       ", ".join("%d a %.2f m" % (i, d) for i, _, d in vistos) or "ninguno"))
    txt = "\n".join(lineas)
    print(txt)
    with open(RUTA_PRUEBA + ".txt", "w") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + txt + "\n")
    return 0 if "img" in ult else 1


def calibrar(dist_m, segundos=6.0):
    """'go2v2 calibrar-camara D': un codigo (15 cm) derecho a D m de la camara, centrado. Compara la distancia que da la
    camara con la de verdad y corrige fx, fy (la distorsion queda la de fabrica)."""
    import cv2
    det = AR.Detector()
    medidas, tam = [], []

    def foto(b):
        g = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is None:
            return
        tam[:] = [g.shape[1], g.shape[0]]
        K, D = AR.intrinsecas(g.shape[1], g.shape[0], leer_cal())
        for _i, esq in det.detectar(g):
            r = det.pose(esq, K, D)
            if r is not None:
                medidas.append(float(r[1][2]))
    _pedir_fotos(segundos, foto)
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
    if len(sys.argv) > 1 and sys.argv[1] == "prueba":
        sys.exit(prueba())
    sys.exit(main_nodo())
