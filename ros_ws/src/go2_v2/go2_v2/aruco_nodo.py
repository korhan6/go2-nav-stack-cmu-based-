"""Nodo go2_aruco: lleva al perro a sus puestos usando los codigos ArUco que ve la camara de la cara.
La logica de los codigos esta en aruco.py.

Como se usa: pones el perro delante del codigo y 'go2v2 guardar docking' (o 'guardar escalera').
Despues 'go2v2 ir docking' (o el boton PS) y 'go2v2 ir escalera' (o CUADRADO). Lo que hace:
  1. va por la ruta al punto guardado (si no hay punto pero ya vio el codigo, a 1 m delante de el),
  2. cuando ve el codigo se pone delante, derecho y centrado, y lo mira quieto un segundo,
  3. gira 180 grados y retrocede hasta que la cola queda cerca del codigo,
  4. en el docking se acuesta; en la escalera se sienta.
19/11 DOCKING EN CAJA (docking_modo 'caja', el de ahora): el codigo 0 (10 cm) va en el FONDO de una caja apenas mas
ancha que el perro (5-6 cm por lado). Entra DE FRENTE mirando el codigo:
  a. se para a ~1 m de la caja mirando el codigo y mide quieto: el codigo (camara), el fondo y las dos paredes de los
     costados (lidar) -> el EJE de la caja con < 1 cm y < 1 grado;
  b. se ALINEA afuera con el eje (1.5 cm, 1.5 grados; por tandas);
  c. ENTRA derecho por el eje; mientras ve el codigo entero corrige lo que se corrio el SLAM; para con la nariz a
     caja_gap del fondo (o si el freno / algo lo frena) y se acuesta.
  Para salir: 'go2v2 dock-salir', el boton PS otra vez, o cualquier meta nueva (se para y sale derecho para atras
  antes de ir). docking_modo:=pared = el de antes (gira 180 y retrocede hasta la pared).
Si al llegar no ve el codigo, gira buscandolo una vuelta. Las palancas, otro boton, una meta nueva o
'go2v2 dock-cancelar' lo cortan. El tramo final pasa por go2_guardian (con su freno de cercania).
Durante el docking prende la luz de la cabeza al maximo para que la camara vea bien.

La camara: la del Go2 (videohub por DDS) o un topico de imagen ('imagen_topico').
/go2/camara es la imagen con los codigos dibujados ('go2v2 camara') y /go2/aruco el estado ('go2v2 aruco').
  python3 aruco_nodo.py calibrar D   ('go2v2 calibrar-camara D') corrige la escala con un codigo a D metros
  python3 aruco_nodo.py prueba       pide fotos al videohub y dice que pasa
"""
import json
import math
import os
import sys
import time

import numpy as np

try:
    from . import aruco as AR
except ImportError:  # corrido como script desde el launch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import aruco as AR                    # noqa: E402

API_VIDEO = 1001                          # videohub GetImageSample
RUTA_CAL = os.path.expanduser("~/.go2_v2/camara.yaml")
RUTA_PUNTOS = os.path.expanduser("~/.go2_v2/puntos.yaml")          # los de 'go2v2 guardar NOMBRE'
RUTA_PRUEBA = os.path.expanduser("~/.go2_v2/camara_prueba")
# cada puesto: (con que nombres se puede guardar, que hace al llegar)
PUESTOS = {"docking": (("docking", "dock", "base"), "acostar"),
           "escalera": (("escalera", "escaleras"), "sentar"),
           # casa no tiene codigo: llega exacto al punto guardado con el SLAM y se queda parado
           "casa": (("casa", "home"), None)}
BOTON_CUADRADO, BOTON_SHARE, BOTON_PS = 3, 8, 10


def leer_cal(ruta=None):
    """La calibracion de la camara, o None si no hay (entonces se usa la tabla de aruco.py)."""
    ruta = ruta or RUTA_CAL
    try:
        import yaml
        with open(ruta) as f:
            datos = yaml.safe_load(f) or {}
        return {"ancho": int(datos["ancho"]), "fx": float(datos["fx"]), "fy": float(datos["fy"]),
                "cx": float(datos["cx"]), "cy": float(datos["cy"]), "dist": [float(v) for v in datos["dist"]]}
    except Exception:                     # noqa: BLE001
        return None


def escribir_cal(K, D, ancho, alto, ruta=None, nota=""):
    ruta = ruta or RUTA_CAL
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w") as f:
        f.write("# camara de la cara del Go2 ('go2v2 calibrar-camara') %s\n" % nota)
        f.write("ancho: %d\nalto: %d\nfx: %.3f\nfy: %.3f\ncx: %.3f\ncy: %.3f\ndist: [%s]\n" % (
            ancho, alto, K[0, 0], K[1, 1], K[0, 2], K[1, 2], ", ".join("%.6f" % v for v in D)))


def leer_puntos(ruta=None):
    """Los puntos guardados: nombre -> (x, y, rumbo o None)."""
    ruta = ruta or RUTA_PUNTOS
    try:
        import yaml
        with open(ruta) as f:
            datos = yaml.safe_load(f) or {}
        return {str(k).lower(): (float(v[0]), float(v[1]), float(v[2]) if len(v) >= 3 else None)
                for k, v in datos.items()}
    except Exception:                     # noqa: BLE001
        return {}


def punto_de(puesto, puntos):
    for nombre in PUESTOS[puesto][0]:
        if nombre in puntos:
            return puntos[nombre]
    return None


def bytes_de(binary):
    """El 'binary' de la respuesta de Unitree (int8 o uint8, lista o bytes) pasado a bytes."""
    if isinstance(binary, (bytes, bytearray)):
        return bytes(binary)
    arreglo = np.asarray(binary)
    if arreglo.dtype.kind == "i":
        return arreglo.astype(np.int16).astype(np.uint8).tobytes()
    return arreglo.astype(np.uint8).tobytes()


def dibujar(color, vistos, ancho=640):
    """La foto con los codigos marcados en verde (numero y distancia), achicada a 'ancho' pixeles."""
    import cv2
    img = color.copy()
    for codigo, esquinas, distancia in vistos:
        cv2.polylines(img, [np.round(esquinas).astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 3)
        arriba_izq = tuple(int(v) for v in esquinas.min(axis=0))
        cv2.putText(img, "%d  %.2f m" % (codigo, distancia), (arriba_izq[0], max(30, arriba_izq[1] - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
    if img.shape[1] > ancho:
        img = cv2.resize(img, (ancho, int(round(img.shape[0] * ancho / img.shape[1]))), interpolation=cv2.INTER_AREA)
    return img


def _clase():
    """La clase del nodo (los imports de ROS aca adentro: las pruebas la sacan con un ROS de mentira)."""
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
            # la camara va rapido solo cuando hace falta (comparte el cable con la nube)
            self.hz_reposo = float(P("hz_reposo", 0.5).value)
            self.ids = {"docking": int(P("id_base", AR.ID_BASE).value), "escalera": int(P("id_escalera", AR.ID_ESCALERA).value),
                        "casa": None}
            self.dist_vista = float(P("dist_vista", 0.60).value)     # de la camara al codigo antes de girar
            self.cola_dist = float(P("cola_dist", 0.25).value)       # de la cola al codigo al terminar
            self.cola_m = float(P("cola_m", 0.35).value)             # del centro del cuerpo a la cola
            self.previa = float(P("base_previa", 1.0).value)         # cuanto delante del codigo si no hay punto guardado
            self.sensor_x = float(P("sensorOffsetX", 0.3).value)
            self.cam = dict(AR.CAM)
            for k in ("dx", "dy", "dz", "cabeceo"):
                self.cam[k] = float(P("cam_" + k, AR.CAM[k]).value)
            # 19/11 docking en caja
            self.modo_docking = str(P("docking_modo", "caja").value)
            self.lado_m = float(P("lado_m", AR.LADO_M).value)
            self.lado_caja = float(P("lado_docking", AR.LADO_DOCKING_CAJA).value)
            self.lados = {self.ids["docking"]: self.lado_caja if self.modo_docking == "caja" else self.lado_m,
                          self.ids["escalera"]: self.lado_m}
            # de la camara al fondo cuando se para a medir y se alinea afuera (mas, si la caja es honda: la nariz siempre
            # queda >= 12 cm afuera de la boca, para que al corregirse de costado no se lleve la punta de una pared)
            self.caja_alinear = float(P("caja_alinear", 1.10).value)
            self.caja_gap = float(P("caja_gap", 0.12).value)          # de la nariz al fondo al terminar
            self.cam_min = float(P("caja_cam_min", 0.28).value)       # mas cerca, el codigo de 10 cm ya no entra entero
            nariz = float(P("nariz_m", 0.0).value)                    # del centro del cuerpo a la nariz (0 = la huella)
            if nariz <= 0.0:
                try:
                    import yaml
                    with open(os.path.expanduser("~/.go2_v2/huella.yaml")) as f:
                        nariz = float((yaml.safe_load(f) or {}).get("frente", 0.35)) + 0.02
                except Exception:              # noqa: BLE001
                    nariz = 0.37
            self.nariz_m = nariz
            self.en_caja = None                 # despues de un docking en caja: donde quedo (para salir derecho)
            # 25/11 MODELO DE LA CAJA anclado al codigo: ancho por dentro, hondo (del fondo a la boca) y cuanto esta el
            # codigo corrido del medio del fondo (+ = a la izquierda mirando desde afuera). Arranca con lo medido el
            # 25/11 (43.2 x 84 cm, codigo 3.2 cm corrido) y se actualiza solo cada vez que el lidar mide bien las
            # paredes. Si un dia el lidar no ve bien las paredes (un fantasma, poca nube), la caja sale del codigo (donde
            # esta y hacia donde mira, con la pared del fondo del lidar) + este modelo
            self.ruta_modelo = os.path.expanduser(str(P("caja_modelo", "~/.go2_v2/caja_docking.json").value))
            self.modelo = {"ancho": float(P("caja_ancho", 0.432).value), "fondo": float(P("caja_hondo", 0.84).value),
                           "corrido": float(P("caja_corrido", -0.032).value), "de": "valores de fabrica (25/11)"}
            try:
                with open(self.ruta_modelo) as fh:
                    d = json.load(fh)
                if all(0.25 < float(d[k]) < 1.6 for k in ("ancho", "fondo")) and abs(float(d["corrido"])) < 0.15:
                    self.modelo = {"ancho": float(d["ancho"]), "fondo": float(d["fondo"]), "corrido": float(d["corrido"]),
                                   "de": self.ruta_modelo}
            except (OSError, ValueError, KeyError, TypeError):
                pass
            try:
                self.det = AR.Detector(str(P("diccionario", AR.DICCIONARIO).value), self.lado_m)
            except ImportError as ex:
                self.det = None
                self.get_logger().error("ARUCO APAGADO: %s" % ex)
            # el Go2 camina y gira mas o menos la mitad de lo que se le manda, y muy despacio pisa sin avanzar:
            # por eso velocidades minimas altas. Si en el log sale 'le mando moverse y NO se mueve', subir estas
            vel_min = float(P("v_min_docking", 0.28).value)
            giro_min = float(P("w_min_docking", 0.45).value)
            giro_max = float(P("w_max_docking", 1.0).value)
            tolerancia = float(P("tol_docking", 0.03).value)          # que tan preciso queda al final
            self.alto_l1 = float(P("alto_l1", 0.32).value)            # del piso al L1, para ver la pared sin el piso
            self.nube_medir = []
            self.brazo = self.sensor_x + self.cam["dx"]               # del centro del cuerpo a la camara
            g = math.radians
            comun = dict(asentar=0.4, asentar_max=1.5, w_min=giro_min, w_max=max(giro_min, giro_max))
            # un Ajuste por cada fase: mueve al perro por tandas hasta quedar donde tiene que quedar
            self.aj = {"orientar": AR.Ajuste(solo_giro=True, tol_giro=g(8), tol_giro_final=g(20), tandas=3, **comun),
                       "acercar": AR.Ajuste(tol=0.08, tol_giro=g(8), tol_final=0.20, tol_giro_final=g(20), tandas=3,
                                            v_min=vel_min, v_max=max(vel_min, 0.45), giro_caminando=g(25), **comun),
                       "girar": AR.Ajuste(solo_giro=True, tol_giro=g(6), tol_giro_final=g(15), tandas=3, **comun),
                       # retrocede en dos partes: rapido hasta un poco antes y el final con empujones cortos,
                       # asi si se pasa, se pasa poco (antes se golpeaba las patas)
                       "retroceder_pre": AR.Ajuste(tol=0.05, tol_giro=g(5), tol_final=0.12, tol_giro_final=g(12), tandas=2,
                                                   v_min=vel_min, v_max=max(vel_min, 0.30), anticipo=0.35,
                                                   giro_caminando=g(15), **comun),
                       "retroceder": AR.Ajuste(tol=tolerancia, tol_giro=g(3), tol_final=2 * tolerancia, tol_giro_final=g(5),
                                               tandas=6, v_min=vel_min, v_max=vel_min, anticipo=0.35, giro_caminando=g(15),
                                               **comun)}
            self.antes_cola = float(P("antes_cola", 0.10).value)
            self.w_buscar = float(P("w_buscar", 0.6).value)           # a que velocidad gira buscando el codigo
            # llegada exacta (docking y casa): el planificador da por llegado a medio metro y sin mirar el rumbo,
            # asi que el ultimo tramo lo hace este nodo con el SLAM
            tol_llegada = float(P("tol_llegada", 0.06).value)
            tol_llegada_grados = float(P("tol_llegada_grados", 4.0).value)
            tol_caja = float(P("tol_caja", 0.015).value)
            tol_caja_g = g(float(P("tol_caja_grados", 1.5).value))
            self.aj["alinear"] = AR.Ajuste(tol=tol_caja, tol_giro=tol_caja_g, tol_final=2 * tol_caja,
                                           tol_giro_final=2 * tol_caja_g, tandas=10, v_min=vel_min,
                                           v_max=max(vel_min, 0.30), giro_caminando=g(10), **comun)
            # entrar y salir: derecho por el eje, corrigiendo costado (vy) y rumbo (wz) mientras camina
            self.aj["entrar"] = AR.Entrada(v=vel_min, tol_lon=0.04, vy_max=0.20)
            self.aj["salir"] = AR.Entrada(v=vel_min, tol_lon=0.10, empujones=1, atras=True, k_lat=3.5, ki_lat=3.0,
                                          vy_max=0.20)
            self.aj["precisar"] = AR.Ajuste(tol=tol_llegada, tol_giro=g(tol_llegada_grados), tol_final=2 * tol_llegada,
                                            tol_giro_final=g(2 * tol_llegada_grados), tandas=4, v_min=vel_min,
                                            v_max=max(vel_min, 0.40), giro_caminando=g(25), **comun)
            self.ult_cmd = (0.0, 0.0, 0.0)
            self.guardian, self.t_guardian = {}, None
            self.diag = {}
            self.cal = leer_cal()
            self.Odometry, self.deser = Odometry, deserialize_message
            self.odom = None
            self.marcas = {}                        # codigo -> donde esta en el mapa (AR.Promedio)
            self.vistos = {}                        # codigo -> (t, posicion en el mapa, normal, distancia, rumbo)
            self.t_foto, self.n_fotos, self.t_pedido, self.ancho, self.alto = None, 0, 0.0, None, None
            self.n_resp, self.ultimo_codigo = 0, None
            self.ms, self.t_cam = 0.0, 0.0
            self.aco = None                         # el puesto en curso, o None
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
            # 25/11: la caja (modelo / medida) para RViz: Add -> By topic -> /go2/caja_rviz (Marker). Verde = paredes y fondo,
            # amarillo = por donde tiene que pasar el perro (su ancho), queda la ultima caja usada
            self.ult_caja = None
            try:
                from visualization_msgs.msg import Marker
                self.Marker = Marker
                self.pub_caja = self.create_publisher(Marker, "/go2/caja_rviz", 2)
            except ImportError:
                self.pub_caja = None
            self.Twist, self.Punto, self.Joy, self.String, self.Image = TwistStamped, PointStamped, Joy, String, Image
            self.Trigger = Trigger
            self.create_subscription(Odometry, "/state_estimation", self.cb_odom, qos_profile_sensor_data, raw=True)
            self.create_subscription(Joy, "/joy", self.cb_joy, 10)
            self.create_subscription(String, "/go2/llegada", self.cb_llegada, 5)
            self.create_subscription(PointStamped, "/goal_point", self.cb_meta, 5)
            self.create_subscription(Empty, "/reset_visibility_graph", self.cb_olvidar, 2)
            self.create_subscription(String, "/go2/reubicado", self.cb_olvidar, 2)
            self.create_subscription(String, "/go2/guardian_estado", self.cb_guardian, 2)
            # la pared donde esta el codigo, con el lidar (solo mientras lo mira quieto)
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
            self.create_service(Trigger, "/go2/dock_salir", self.srv_salir)
            self.cli = {f: self.create_client(Trigger, "/go2/" + f) for f in ("acostar", "sentar", "levantar")}
            self.create_timer(0.05, self.lazo)
            # 25/11 CONFIRMAR UNA BAJADA con la camara (go2_escaleras lo pide frente al borde): el perro se inclina hacia
            # adelante (go2_guardian, Euler) a dos cabeceos, una foto en cada uno; con las dos (paralaje, como 'go2v2 brazo
            # asomarse') se mide si el piso del otro lado del borde esta mas abajo (REAL) o sigue a la misma altura
            # (FALSA: reflejo, piso oscuro). Respuesta en /go2/bajada_veredicto
            from std_msgs.msg import Float32
            self.Float32 = Float32
            self.pub_inclinar = self.create_publisher(Float32, "/go2/inclinar", 5)
            self.pub_veredicto = self.create_publisher(String, "/go2/bajada_veredicto", 5)
            self.create_subscription(String, "/go2/confirmar_bajada", self.cb_confirmar_bajada, 2)
            self.baj_cab = (float(P("bajada_cabeceo_1", 0.20).value), float(P("bajada_cabeceo_2", 0.42).value))
            self.baj_espera = float(P("bajada_espera", 1.6).value)    # s quieto despues de cada inclinacion
            self.ruta_signo = os.path.expanduser("~/.go2_v2/inclinar_signo.json")
            self.baj_signo = 1.0
            try:
                with open(self.ruta_signo) as fh:
                    self.baj_signo = -1.0 if float(json.load(fh).get("signo", 1.0)) < 0 else 1.0
            except (OSError, ValueError, TypeError, AttributeError):
                pass
            self.bajada = None
            self.ult_color = None                # (t, imagen BGR sin dibujar, pose del L1)
            self.create_timer(0.1, self.lazo_bajada)
            self.create_timer(0.5, self.publicar)
            self.create_timer(5.0, self.revisar)
            # la luz blanca de la cabeza (brillo 0 a 10): al maximo durante el docking, despues vuelve a luz_normal
            self.luz_docking = int(P("luz_docking", 10).value)
            self.luz_normal = int(P("luz_normal", 0).value)
            self.luz_activa = False                 # al arrancar no se toca la luz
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

        # ---- camara

        def hz_ahora(self):
            """Cuantas fotos por segundo pedir: rapido con un puesto en curso, 5 si alguien mira, si no casi nada."""
            if self.aco is not None or getattr(self, "bajada", None) is not None:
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
            pedido = self.Request()
            pedido.header.identity.id = next(self.cont)
            pedido.header.identity.api_id = API_VIDEO
            pedido.header.policy.noreply = False
            pedido.parameter = ""
            self.pub_video.publish(pedido)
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
            pixeles = np.frombuffer(bytes_de(m.data), np.uint8)
            if m.encoding in ("mono8", "8UC1"):
                self.foto(cv2.cvtColor(pixeles.reshape(m.height, m.width), cv2.COLOR_GRAY2BGR))
            else:
                canales = 4 if m.encoding in ("bgra8", "rgba8") else 3
                img = pixeles.reshape(m.height, m.width, canales)[:, :, :3]
                self.foto(np.ascontiguousarray(img[:, :, ::-1] if m.encoding.startswith("rgb") else img))

        def foto_jpeg(self, datos):
            import cv2
            img = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                self.foto(img)

        def foto(self, color):
            """Llega una foto: busca los codigos, los ubica en el mapa y publica la imagen dibujada."""
            import cv2
            t = self.ahora()
            self.t_foto = t
            self.n_fotos += 1
            if getattr(self, "bajada", None) is not None:
                self.ult_color = (t, color.copy(), self.pose_l1())
            self.alto, self.ancho = color.shape[:2]
            para_dibujar = []
            if self.det is not None:
                gris = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
                pose = self.pose_l1()
                K, D = AR.intrinsecas(self.ancho, self.alto, self.cal)
                empezo = time.monotonic()
                for codigo, esquinas in self.det.detectar(gris):
                    pose_codigo = self.det.pose(esquinas, K, D, self.lados.get(codigo))
                    if pose_codigo is None:
                        continue
                    pos, normal = AR.en_l1(pose_codigo[0], pose_codigo[1], self.cam)
                    distancia = float(np.hypot(pos[0] - self.cam["dx"], pos[1] - self.cam["dy"]))
                    rumbo = math.degrees(math.atan2(pos[1] - self.cam["dy"], pos[0] - self.cam["dx"]))
                    para_dibujar.append((codigo, esquinas, distancia))
                    if pose is None:
                        continue
                    pos_mapa, normal_mapa = AR.a_mapa(pos, normal, pose[0], pose[1])
                    self.vistos[codigo] = (t, pos_mapa, normal_mapa, distancia, rumbo)
                    self.marcas.setdefault(codigo, AR.Promedio()).agregar(t, pos_mapa, normal_mapa)
                self.ms = 0.8 * self.ms + 0.2 * 1000 * (time.monotonic() - empezo)
            if t - self.t_cam >= 0.2:                # /go2/camara a unos 5 Hz
                self.t_cam = t
                img = dibujar(color, para_dibujar)
                m = self.Image()
                m.header.stamp = self.get_clock().now().to_msg()
                m.header.frame_id = "camara"
                m.height, m.width = int(img.shape[0]), int(img.shape[1])
                m.encoding, m.is_bigendian, m.step = "bgr8", 0, int(img.shape[1] * 3)
                m.data = img.tobytes()
                self.pub_cam.publish(m)

        def pose_l1(self):
            """La pose del L1 segun el SLAM: (posicion, rotacion, rumbo), o None."""
            if self.odom is None:
                return None
            try:
                odom = self.deser(self.odom, self.Odometry) if isinstance(self.odom, (bytes, bytearray)) else self.odom
                pos, q = odom.pose.pose.position, odom.pose.pose.orientation
                R = AR.quat_a_R(float(q.x), float(q.y), float(q.z), float(q.w))
                return np.array([float(pos.x), float(pos.y), float(pos.z)]), R, math.atan2(R[1, 0], R[0, 0])
            except (AttributeError, TypeError, ValueError):
                return None

        # ---- lo que llega

        def cb_odom(self, m):
            self.odom = m

        def cb_llegada(self, m):
            try:
                self.llegada = json.loads(m.data)
            except ValueError:
                pass

        def cb_nube(self, m):
            """Solo mientras mide el codigo: guarda las nubes para ver la pared donde esta."""
            if self.aco is None or self.aco["fase"] != "medir":
                return
            try:
                n_puntos = int(m.width) * int(m.height)
                offsets = {f.name: int(f.offset) for f in m.fields}
                paso = int(m.point_step)
                if n_puntos == 0 or not all(c in offsets for c in "xyz"):
                    return
                crudo = np.frombuffer(bytes_de(m.data), np.uint8, count=n_puntos * paso).reshape(n_puntos, paso)
                xyz = np.empty((n_puntos, 3), np.float64)
                for k, eje in enumerate("xyz"):
                    xyz[:, k] = np.ascontiguousarray(crudo[:, offsets[eje]:offsets[eje] + 4]).view(np.float32)[:, 0]
            except (AttributeError, TypeError, ValueError):
                return
            self.nube_medir = (self.nube_medir + [xyz[np.isfinite(xyz).all(axis=1)]])[-60:]   # 25/11: 30 -> 60

        def cb_guardian(self, m):
            try:
                self.guardian, self.t_guardian = json.loads(m.data), self.ahora()
            except ValueError:
                pass

        def cb_olvidar(self, _m):
            """El SLAM empezo de cero o se reubico: donde vio los codigos ya no vale."""
            self.marcas, self.vistos = {}, {}
            if self.aco is not None:
                self.cancelar("el SLAM se reinicio / reubico")

        def cb_meta(self, m):
            """Una meta cerca de un punto guardado arranca ese puesto; cualquier otra meta corta el que esta en curso."""
            x, y = float(m.point.x), float(m.point.y)
            mia = self.meta_propia
            if mia is not None and self.ahora() - mia[0] < 3.0 and math.hypot(x - mia[1], y - mia[2]) < 0.05:
                return                              # la mande yo
            if self.en_caja is not None and (self.aco is None or self.aco["puesto"] == "salir"):
                # 19/11: esta adentro de la caja: primero sale derecho para atras y despues va
                if self.aco is None:
                    self.empezar_salir("meta nueva", (x, y))
                else:
                    self.aco["pendiente"] = (x, y)
                return
            puntos = leer_puntos()
            for puesto in PUESTOS:
                punto = punto_de(puesto, puntos)
                if punto is not None and math.hypot(x - punto[0], y - punto[1]) < 0.5:
                    if self.aco is None or self.aco["puesto"] != puesto:
                        self.empezar(puesto, desde_meta=True)
                    return
            if self.aco is not None:
                self.cancelar("meta nueva")

        def cb_joy(self, m):
            """El control PS4: PS = docking, CUADRADO = escalera. Tocar otra cosa cancela."""
            if m.header.frame_id != "joy":          # solo el PS4 (go2v2, RViz y las metas mandan otros)
                return
            botones = list(m.buttons)
            antes, self.prev_botones = self.prev_botones, botones

            def recien_apretado(i):
                return len(botones) > i and botones[i] and not (len(antes) > i and antes[i])
            ejes = list(m.axes)
            de_otros = any(len(botones) > i and botones[i] for i in (4, 5, BOTON_SHARE))   # L1, R1 y SHARE
            gatillos = any(i < len(ejes) and ejes[i] < -0.1 for i in (2, 5))
            if recien_apretado(BOTON_PS) and not de_otros and not gatillos and self.en_caja is not None and \
                    self.aco is None:
                self.empezar_salir("boton PS")
                return
            for boton, puesto in ((BOTON_PS, "docking"), (BOTON_CUADRADO, "escalera")):
                if recien_apretado(boton) and not de_otros and not gatillos:
                    if self.aco is not None and self.aco["puesto"] == puesto:
                        self.cancelar("boton otra vez")
                    else:
                        self.empezar(puesto)
                    return
            if self.aco is not None:
                palancas = any(abs(eje) > 0.3 for i, eje in enumerate(ejes) if i in (0, 1, 3, 4))
                otro_boton = any(recien_apretado(i) for i in range(len(botones)) if i not in (BOTON_PS, BOTON_CUADRADO))
                if palancas or otro_boton or gatillos:
                    self.cancelar("el control")

        def srv_puesto(self, puesto, res):
            ok, msg = self.empezar(puesto)
            res.success, res.message = ok, msg
            return res

        def srv_salir(self, _req, res):
            ok, msg = self.empezar_salir("pedido")
            res.success, res.message = ok, msg
            return res

        def empezar_salir(self, por, pendiente=None):
            """19/11: salir de la caja derecho para atras (se para si estaba acostado)."""
            if self.en_caja is None:
                return self.fin(False, "SALIR: no estoy en una caja")
            if self.aco is not None:
                self.cancelar("salir de la caja")
            t = self.ahora()
            c = self.en_caja
            # mirando al fondo: mientras sale ve el codigo y corrige lo que se corre el SLAM (como al entrar)
            self.aco = {"puesto": "salir", "id": c.get("id"), "fase": None, "t0": t, "t_fase": t, "giro": 0.0,
                        "yaw_prev": None, "intentos": 0, "pendiente": pendiente, "listo_desde": None,
                        "M": np.asarray(c.get("M", c["p"]), np.float64), "eje_n": c["n"]}
            self.fase("levantar", "salgo de la caja (%s): me paro" % por)
            return True, self.aco_msg

        def srv_cancelar(self, _req, res):
            res.success = self.aco is not None
            self.cancelar("pedido")
            res.message = self.aco_msg
            return res

        # ---- el puesto

        def visto(self, codigo, edad=0.5):
            """Lo ultimo que se vio de ese codigo, si fue hace menos de 'edad' segundos."""
            v = self.vistos.get(codigo)
            return v if v is not None and self.ahora() - v[0] <= edad else None

        def empezar(self, puesto, desde_meta=False):
            """Arranca un puesto: decide si va directo al codigo, al punto guardado o a donde lo vio antes."""
            t = self.ahora()
            nombre = puesto.upper()
            codigo = self.ids.get(puesto)
            if self.det is None and codigo is not None:
                return self.fin(False, "%s: no puedo, OpenCV sin aruco (ver el log de go2_aruco)" % nombre)
            if self.pose_l1() is None:
                return self.fin(False, "%s: sin pose del SLAM" % nombre)
            if self.aco is not None:
                self.cancelar("otro puesto")
            self.aco = {"puesto": puesto, "id": codigo, "fase": None, "t0": t, "t_fase": t, "giro": 0.0, "yaw_prev": None,
                        "intentos": 0, "listo_desde": None, "M": None, "n": None, "est": None}
            self.diag = {}
            hay_camara = self.camara_ok(t) or codigo is None
            visto = self.visto(codigo) if codigo is not None else None
            punto = punto_de(puesto, leer_puntos())
            marca = self.marcas.get(codigo) if codigo is not None else None
            if codigo is None and punto is None:
                self.aco = None
                return self.fin(False, "%s: no se donde es: llevalo ahi, mirando como queres que quede, y 'go2v2 guardar %s'"
                                % (nombre, puesto))
            if visto is not None and visto[3] < self.dist_vista + 1.0:
                self.fase("acercar", "veo el codigo %d a %.2f m" % (codigo, visto[3]))
            elif desde_meta:
                self.fase("ir", "voy al punto guardado '%s'" % puesto)
            elif punto is not None:
                self.fase("ir", "voy al punto guardado '%s' (x %.2f, y %.2f)" % (puesto, punto[0], punto[1]))
                self.ir_a(punto[0], punto[1])
            elif marca is not None and marca.valor() is not None:
                pos, normal, _ = marca.valor()
                destino = pos[:2] + self.previa * normal
                self.fase("ir", "voy delante del codigo %d (lo vi antes)" % codigo)
                self.ir_a(destino[0], destino[1])
            else:
                self.aco = None
                return self.fin(False, "%s: no se donde es. Llevalo delante del codigo %d y 'go2v2 guardar %s'" % (
                    nombre, codigo, puesto))
            if not hay_camara:
                self.get_logger().error("%s: OJO no llega imagen de la camara: va al punto pero no va a poder ver el "
                                        "codigo ('go2v2 camara')" % nombre)
            return True, self.aco_msg

        def fase(self, nueva, msg):
            """Pasa a otra fase del puesto y lo dice en el log."""
            self.aco["fase"], self.aco["t_fase"] = nueva, self.ahora()
            self.aco["giro"], self.aco["yaw_prev"], self.aco["listo_desde"] = 0.0, None, None
            self.aco_msg = "%s: %s" % (self.aco["puesto"].upper(), msg)
            self.get_logger().warn(self.aco_msg)
            if nueva in ("acercar", "medir"):
                self.marcas[self.aco["id"]] = AR.Promedio()      # de aca en adelante solo cuenta lo visto de cerca
            if nueva == "medir":
                self.nube_medir = []
            if nueva in self.aj:
                self.aj[nueva].reiniciar()
            if nueva == "retroceder":
                self.aj["retroceder_pre"].reiniciar()
                self.aco["pre_ok"] = False
            if nueva in ("alinear", "entrar", "salir"):
                self.aco["corr"], self.aco["vivas"] = np.zeros(2), []
            if nueva in ("acercar", "medir", "buscar", "girar", "retroceder", "orientar", "precisar", "alinear", "entrar",
                         "levantar", "salir"):
                self.parar_ruta()

        def fin(self, ok, msg):
            self.aco_msg = msg
            # cada nivel en su propia linea: rclpy no deja que una misma linea loguee con niveles distintos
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
            """El mismo mensaje que el boton de RViz (navegar) o 'go2v2 parar' (no navegar)."""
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
            """Que el seguidor de ruta de CMU deje de manejar mientras el puesto maneja."""
            self.pub_joy.publish(self.joy(False))

        def mandar(self, vx, vy, wz):
            m = self.Twist()
            m.header.stamp = self.get_clock().now().to_msg()
            m.header.frame_id = "vehicle"
            m.twist.linear.x, m.twist.linear.y, m.twist.angular.z = float(vx), float(vy), float(wz)
            self.pub_cmd.publish(m)
            self.ult_cmd = (float(vx), float(vy), float(wz))

        def codigo_en_mapa(self, codigo):
            """Donde esta el codigo en el mapa: (posicion, hacia donde mira), o None."""
            marca = self.marcas.get(codigo)
            valor = marca.valor() if marca is not None else None
            if valor is not None:
                return np.asarray(valor[0][:2], np.float64), np.asarray(valor[1][:2], np.float64)
            v = self.vistos.get(codigo)
            if v is not None:
                return np.asarray(v[1][:2], np.float64), np.asarray(v[2][:2], np.float64)
            return None

        @staticmethod
        def en_cuerpo(obj, centro, yaw):
            """Un punto del mapa visto desde el centro del cuerpo: (adelante, izquierda)."""
            dif = np.asarray(obj[:2], np.float64) - np.asarray(centro[:2], np.float64)
            c, s = math.cos(yaw), math.sin(yaw)
            return np.array([c * dif[0] + s * dif[1], -s * dif[0] + c * dif[1]])

        def vigilar(self, t, centro, yaw, e=None, eg=None, est=None):
            """Cada 2 s dice en el log que le falta, que le manda y que dice el guardian.
            Si le manda moverse hace 4 s y no se mueve, dice por que."""
            a, d = self.aco, self.diag
            orden = self.ult_cmd
            moviendose = math.hypot(orden[0], orden[1]) >= 0.05 or abs(orden[2]) >= 0.1
            historia = d.setdefault("hist", [])
            historia.append((t, np.array(centro[:2], np.float64), yaw, moviendose))
            d["hist"] = historia = [x for x in historia if t - x[0] <= 4.0]
            guardian = self.guardian if self.t_guardian is not None and t - self.t_guardian < 3.0 else None
            if guardian is None:
                texto_guardian = "sin estado del guardian"
            else:
                texto_guardian = "guardian: docking %s, freno %s, parado por %s" % (
                    "si" if guardian.get("docking") else "NO", guardian.get("freno") or "-",
                    guardian.get("parado_por") or "-")
            if d.get("t") is None or t - d["t"] >= 2.0:
                antes = d.get("pose")
                cuanto_se_movio = "" if antes is None else ", en 2 s se movio %.0f cm y %.0f grados" % (
                    100 * float(np.hypot(*(np.asarray(centro[:2]) - antes[0]))),
                    math.degrees(abs(AR.envolver(yaw - antes[1]))))
                falta = "" if e is None else "falta %.0f cm adelante, %.0f cm a la izquierda y %.0f grados (%s); " % (
                    100 * e[0], 100 * e[1], math.degrees(eg), est)
                self.get_logger().info("%s %s: %smando vx %.2f vy %.2f wz %.2f%s | %s" % (
                    a["puesto"].upper(), a["fase"], falta, orden[0], orden[1], orden[2], cuanto_se_movio, texto_guardian))
                d["t"], d["pose"] = t, (np.array(centro[:2], np.float64), yaw)
            mandando_casi_siempre = sum(x[3] for x in historia) >= 0.8 * len(historia)
            if len(historia) >= 20 and t - historia[0][0] >= 3.5 and mandando_casi_siempre and \
                    t - d.get("t_aviso", -1e9) >= 8.0:
                mas_lejos = max(float(np.hypot(*(x[1] - historia[0][1]))) for x in historia)
                mas_giro = max(abs(AR.envolver(x[2] - historia[0][2])) for x in historia)
                if mas_lejos < 0.015 and mas_giro < math.radians(2.0):
                    if guardian is None:
                        por = "no llega /go2/guardian_estado: esta corriendo go2_guardian?"
                    elif not guardian.get("docking"):
                        por = "el guardian NO usa las ordenes del docking (palancas tocadas o manual?)"
                    elif guardian.get("parado_por"):
                        por = "el guardian lo para: %s" % guardian["parado_por"]
                    elif guardian.get("freno"):
                        por = "freno de cercania: algo %s" % guardian["freno"]
                    else:
                        por = ("el guardian manda Move y el perro no camina con esa velocidad: subir v_min_docking / "
                               "w_min_docking en el launch")
                    self.get_logger().warn("%s %s: le mando moverse hace %.0f s y NO se mueve (%s)" % (
                        a["puesto"].upper(), a["fase"], t - historia[0][0], por))
                    d["t_aviso"] = t

        def rumbo_objetivo(self, a, pose):
            """Hacia donde mirar al llegar: hacia donde se vio el codigo, o el rumbo con que se guardo el puesto.
            Devuelve (rumbo, de donde salio) o None."""
            marca = self.marcas.get(a["id"])
            valor = marca.valor() if marca is not None else None
            if valor is not None:
                hacia = np.asarray(valor[0][:2]) - pose[0][:2]
                if float(np.hypot(hacia[0], hacia[1])) > 0.3:
                    return math.atan2(hacia[1], hacia[0]), "donde vi el codigo"
            punto = punto_de(a["puesto"], leer_puntos())
            if punto is not None and punto[2] is not None:
                return punto[2], "como lo guardaste"
            return None

        def objetivo_exacto(self, a):
            """A donde termina de llegar exacto: (posicion del L1, rumbo o None, de donde salio), o None.
            Es el punto guardado, mirando al codigo si se vio; sin punto guardado, delante del codigo."""
            punto = punto_de(a["puesto"], leer_puntos())
            marca = self.marcas.get(a["id"]) if a["id"] is not None else None
            valor = marca.valor() if marca is not None else None
            if punto is not None:
                pos = np.array(punto[:2], np.float64)
                if valor is not None:
                    hacia = np.asarray(valor[0][:2], np.float64) - pos
                    if float(np.hypot(hacia[0], hacia[1])) > 0.3:
                        return pos, math.atan2(hacia[1], hacia[0]), "mirando a donde vi el codigo"
                if punto[2] is not None:
                    return pos, punto[2], "con el rumbo con que lo guardaste"
                return pos, None, "sin rumbo guardado"
            if valor is not None:
                pos_codigo, normal, _ = valor
                return (np.asarray(pos_codigo[:2], np.float64) + self.previa * np.asarray(normal[:2], np.float64),
                        math.atan2(-normal[1], -normal[0]), "delante del codigo que vi")
            return None

        def es_caja(self, a):
            return a is not None and a["puesto"] == "docking" and self.modo_docking == "caja"

        def d_acercar(self, a):
            """De la camara al codigo donde se para a medirlo: en la caja, a caja_alinear (afuera, viendo la caja)."""
            return self.caja_alinear if self.es_caja(a) else self.dist_vista

        def corregir_eje(self, a, t, quieto):
            """19/11: mientras ve el codigo ENTERO (camara a mas de caja_cam_min), lo que el codigo parece haberse movido
            en el mapa es lo que se corrio el SLAM: se corrige el objetivo. De costado siempre; a lo largo solo quieto
            (caminando, la foto llega ~0.1 s tarde y eso lo correria a lo largo)."""
            v = self.vistos.get(a["id"])
            if v is None or t - v[0] > 0.3 or v[3] < self.cam_min or v[0] == a.get("t_viva") or abs(v[4]) > 20.0:
                return
            a["t_viva"] = v[0]
            n = a["eje_n"]
            tg = np.array([-n[1], n[0]])
            dif = np.asarray(v[1][:2], np.float64) - a["M"]
            a["vivas"] = [x for x in a["vivas"] if t - x[0] < 1.5] + [(t, float(dif @ tg), float(dif @ n), quieto)]
            if len(a["vivas"]) >= 5:
                lat = float(np.median([x[1] for x in a["vivas"]]))
                lon = [x[2] for x in a["vivas"] if x[3]]
                corr = lat * tg + (float(np.median(lon)) * n if len(lon) >= 3 else float(a["corr"] @ n) * n)
                L = float(np.hypot(*corr))
                if L > 0.06:                                  # mas que esto no es deriva: algo raro, no corregir tanto
                    corr = corr * 0.06 / L
                # de a poco (5 mm por foto): una foto mala no lo tira contra una pared de la caja
                paso = corr - a["corr"]
                Lp = float(np.hypot(*paso))
                if Lp > 0.005:
                    corr = a["corr"] + paso * 0.005 / Lp
                if float(np.hypot(*(corr - a["corr"]))) > 0.01:
                    self.get_logger().info("%s: corrijo el eje con el codigo en vivo: %.1f cm de costado, %.1f a lo largo"
                                           % (a["puesto"].upper(), 100 * float(corr @ tg), 100 * float(corr @ n)))
                a["corr"] = corr

        def huella_medio(self):
            try:
                import yaml
                with open(os.path.expanduser("~/.go2_v2/huella.yaml")) as f:
                    return float((yaml.safe_load(f) or {}).get("medio_ancho", 0.165))
            except Exception:              # noqa: BLE001
                return 0.165

        def medir_caja(self, a, info, con_pared, nube, altura_l1, n_vistas, dist_cam, de_donde):
            """19/11: con lo medido quieto delante de la caja, el EJE por donde entrar."""
            # la camara y el lidar tienen que coincidir en la distancia al fondo: si no, el codigo impreso no es de
            # lado_docking (uno MAS CHICO lo haria creer el fondo mas lejos y se lo llevaria puesto). El fondo se busca
            # con el lidar en la franja del medio de la caja, 80 cm para cada lado de donde la camara pone el codigo
            # a la altura del codigo (+-15 cm): asi no cuentan la tabla baja de la boca ni el piso de la caja
            zc = a.get("z_codigo")
            z0, z1 = (zc - 0.15, zc + 0.15) if zc is not None else (altura_l1 - self.alto_l1 + 0.10, altura_l1 + 0.8)
            fondo_lidar, inf2 = AR.fondo_caja(nube, a["M"], a["n"], z_min=z0, z_max=z1)
            if fondo_lidar is None and self.ahora() - a["t_fase"] < 5.0:
                # 25/11: el L1 tiene pocos puntos: quieto juntando nubes (hasta 5 s) antes de rendirse
                if not a.get("espera_fondo"):
                    a["espera_fondo"] = True
                    self.get_logger().warn("DOCKING: el fondo tiene pocos puntos todavia (%s): sigo quieto juntando nube"
                                           % inf2)
                return None
            if fondo_lidar is None:
                return self.fallar("no veo con el lidar el fondo de la caja detras del codigo (%s): NO entro sin "
                                   "confirmar la distancia" % inf2)
            corrido = float((a["M"] - fondo_lidar) @ a["n"])
            if abs(corrido) > 0.04 + 0.04 * dist_cam:
                return self.fallar("la camara pone el codigo %.0f cm %s del fondo que ve el lidar: el codigo impreso no "
                                   "mide %.0f cm o la camara esta mal calibrada. NO entro (imprime el PDF de 10 cm al "
                                   "100 %%, o lado_docking:=...)" % (100 * abs(corrido), "delante" if corrido > 0 else
                                                                      "detras", 100 * self.lado_caja))
            a["M"] = fondo_lidar.copy()                       # la distancia al fondo, la del lidar
            # las paredes de los costados: desde 15 cm del piso (no las tablas del piso de la caja ni la de la boca)
            # 25/11: sin lo que esta pegado delante del perro (un fantasma del L1 alli ensuciaba la pared izquierda)
            u_nariz = None
            pose = self.pose_l1()
            if pose is not None:
                yaw = pose[2]
                centro = pose[0][:2] - self.sensor_x * np.array([math.cos(yaw), math.sin(yaw)])
                nariz = centro + self.nariz_m * np.array([math.cos(yaw), math.sin(yaw)])
                u_nariz = float((nariz - np.asarray(a["M"])[:2]) @ (np.asarray(a["n"])[:2] / max(
                    float(np.hypot(*np.asarray(a["n"])[:2])), 1e-9)))
            r, motivo = AR.caja(nube, a["M"], a["n"], z_min=altura_l1 - self.alto_l1 + 0.15, z_max=altura_l1 + 0.8,
                                u_perro=u_nariz)
            Mo = self.modelo
            if r is not None and (abs(r["ancho"] - Mo["ancho"]) > 0.04 or abs(r["fondo"] - Mo["fondo"]) > 0.12 or
                                  abs(r["corrido"] - Mo["corrido"]) > 0.05):
                # 25/11: lo que dice el lidar no se parece a la caja conocida: manda el modelo
                motivo = "el lidar da %.1f x %.0f cm (codigo corrido %.1f) y la caja es %.1f x %.0f (%.1f)" % (
                    100 * r["ancho"], 100 * r["fondo"], 100 * r["corrido"], 100 * Mo["ancho"], 100 * Mo["fondo"],
                    100 * Mo["corrido"])
                r = None
            elif r is not None:
                # medida buena: el modelo aprende (promedio suave)
                for k in ("ancho", "fondo", "corrido"):
                    Mo[k] = 0.7 * Mo[k] + 0.3 * float(r[k])
                Mo["de"] = self.ruta_modelo
                try:
                    os.makedirs(os.path.dirname(self.ruta_modelo), exist_ok=True)
                    with open(self.ruta_modelo, "w") as fh:
                        json.dump({k: round(Mo[k], 4) for k in ("ancho", "fondo", "corrido")}, fh)
                except OSError:
                    pass
            if r is None and self.es_caja(a):
                # 25/11 MODELO: la caja sale del codigo (centro M y normal n del fondo) + el modelo. El eje pasa por el
                # medio del fondo: el codigo esta 'corrido' del medio (+ = a la izquierda mirando desde afuera)
                n_ = np.asarray(a["n"], np.float64)[:2]
                n_ = n_ / max(float(np.hypot(*n_)), 1e-9)
                tg = np.array([-n_[1], n_[0]])
                r = {"p": np.asarray(a["M"], np.float64)[:2] - Mo["corrido"] * tg, "n": n_, "ancho": Mo["ancho"],
                     "fondo": Mo["fondo"], "corrido": Mo["corrido"], "grados": 0.0, "puntos": 0, "modelo": motivo}
            if r is not None:
                a["eje_p"], a["eje_n"], a["ancho"], a["fondo"] = r["p"], r["n"], r["ancho"], r["fondo"]
                if r.get("modelo"):
                    eje = ("el MODELO de la caja anclado al codigo (%.1f x %.0f cm, codigo %.1f cm del medio; %s) porque "
                           "el lidar no: %s" % (100 * r["ancho"], 100 * r["fondo"], 100 * r["corrido"], Mo["de"],
                                                r["modelo"]))
                else:
                    eje = ("las paredes de la caja (lidar: %d puntos, %.1f cm de ancho adentro, %.0f cm de hondo, el "
                           "codigo pegado %.1f cm del medio, el eje %.1f grados del fondo)" % (
                               r["puntos"], 100 * r["ancho"], 100 * r["fondo"], 100 * r["corrido"], r["grados"]))
                holgura = r["ancho"] / 2 - self.huella_medio()
                if holgura < 0.02:
                    return self.fallar("la caja mide %.1f cm adentro y el perro %.1f: no entra (sobran %.1f cm por lado)"
                                       % (100 * r["ancho"], 200 * self.huella_medio(), 100 * holgura))
            else:
                a["eje_p"], a["eje_n"], a["ancho"], a["fondo"] = a["M"].copy(), a["n"].copy(), None, None
                eje = "el codigo y el fondo (NO veo las paredes de los costados: %s; el codigo tiene que estar en el " \
                      "MEDIO del fondo)" % motivo
            return self.fase("alinear", "medido (%d fotos, el codigo a %.2f m, mira hacia: %s). EJE de la caja: %s. Me "
                                        "alineo afuera" % (n_vistas, dist_cam, de_donde, eje))

        def lazo(self):
            """Cada 50 ms: maneja la fase en curso del puesto."""
            a = self.aco
            if a is None:
                return
            t = self.ahora()
            pose = self.pose_l1()
            if t - a["t0"] > 180.0:
                return self.fallar("no termine en 3 minutos")
            if pose is None:
                return self.mandar(0.0, 0.0, 0.0)
            codigo, fase = a["id"], a["fase"]
            visto = self.visto(codigo) if codigo is not None else None
            yaw = pose[2]
            centro = pose[0][:2] - self.sensor_x * np.array([math.cos(yaw), math.sin(yaw)])
            listos = ("listo", "aceptado", "no")

            if fase == "ir":
                # va por la ruta; cuando ve el codigo o llega, sigue
                if visto is not None and visto[3] < self.d_acercar(a) + 1.0 and abs(visto[4]) < 30.0:
                    self.fase("acercar", "veo el codigo %d a %.2f m: me acerco" % (codigo, visto[3]))
                elif self.llegada.get("llego") and t - a["t_fase"] > 2.0:
                    exacto = self.objetivo_exacto(a)
                    if visto is not None:
                        self.fase("acercar", "llegue y veo el codigo")
                    elif exacto is not None:
                        a["obj"] = exacto
                        self.fase("precisar", "llegue (el planificador): termino de llegar EXACTO al punto guardado (%s)"
                                  % exacto[2])
                    else:
                        hacia = self.rumbo_objetivo(a, pose)
                        if hacia is None:
                            self.fase("buscar", "llegue y no veo el codigo %d: giro buscandolo" % codigo)
                        else:
                            a["rumbo_obj"] = hacia[0]
                            self.fase("orientar", "llegue: giro a %s (%.0f grados)" % (hacia[1], math.degrees(hacia[0])))

            elif fase == "precisar":
                # termina de llegar exacto al punto guardado con el SLAM
                if visto is not None and abs(visto[4]) < 30.0:
                    self.mandar(0.0, 0.0, 0.0)
                    return self.fase("acercar", "veo el codigo %d a %.2f m: me pongo delante" % (codigo, visto[3]))
                pos, rumbo_final, _ = a["obj"]
                rumbo = yaw if rumbo_final is None else rumbo_final
                falta = self.en_cuerpo(np.asarray(pos) - self.sensor_x * np.array([math.cos(rumbo), math.sin(rumbo)]),
                                       centro, yaw)
                falta_giro = 0.0 if rumbo_final is None else AR.envolver(rumbo_final - yaw)
                vx, vy, wz, est = self.aj["precisar"].paso(t, falta, falta_giro)
                if est not in listos:
                    self.mandar(vx, vy, wz)
                    return self.vigilar(t, centro, yaw, falta, falta_giro, est)
                self.mandar(0.0, 0.0, 0.0)
                cm, grados = 100 * float(np.hypot(*falta)), math.degrees(abs(falta_giro))
                if codigo is None:                   # casa: ya esta
                    self.aco = None
                    return self.fin(est != "no", "%s: LISTO en el punto guardado (a %.0f cm y %.0f grados)%s" % (
                        a["puesto"].upper(), cm, grados, "" if est != "no" else " (no pude dejarlo mas exacto)"))
                self.fase("buscar", "en el punto guardado (a %.0f cm y %.0f grados) y no veo el codigo %d: giro buscandolo"
                          % (cm, grados, codigo))

            elif fase == "orientar":
                # gira a mirar como cuando se guardo el puesto, asi ve el codigo
                if visto is not None and abs(visto[4]) < 35.0:
                    self.mandar(0.0, 0.0, 0.0)
                    return self.fase("acercar", "veo el codigo %d a %.2f m: me pongo delante" % (codigo, visto[3]))
                falta_giro = AR.envolver(a["rumbo_obj"] - yaw)
                _, _, w, est = self.aj["orientar"].paso(t, (0.0, 0.0), falta_giro)
                self.vigilar(t, centro, yaw, (0.0, 0.0), falta_giro, est)
                if est not in listos:
                    a["listo_desde"] = None
                    return self.mandar(0.0, 0.0, w)
                self.mandar(0.0, 0.0, 0.0)
                a["listo_desde"] = a["listo_desde"] or t
                if t - a["listo_desde"] > 1.0:               # un segundo quieto mirando para encontrarlo
                    self.fase("buscar", "mirando como lo guardaste y no veo el codigo %d: giro buscandolo" % codigo)

            elif fase == "buscar":
                # gira en el sitio hasta verlo, como mucho una vuelta
                if visto is not None:
                    self.mandar(0.0, 0.0, 0.0)
                    return self.fase("acercar", "lo encontre a %.2f m" % visto[3])
                if a["yaw_prev"] is not None:
                    a["giro"] += abs(AR.envolver(yaw - a["yaw_prev"]))
                a["yaw_prev"] = yaw
                if a["giro"] > 2 * math.pi + 0.3:
                    return self.fallar("di una vuelta y no veo el codigo %d (la camara: 'go2v2 camara')" % codigo)
                self.mandar(0.0, 0.0, self.w_buscar)

            elif fase == "acercar":
                # se pone delante del codigo, de frente, con la pose del SLAM (no hace falta verlo todo el tiempo)
                en_mapa = self.codigo_en_mapa(codigo)
                if en_mapa is None:
                    self.mandar(0.0, 0.0, 0.0)
                    if t - a["t_fase"] > 4.0:
                        self.fase("buscar", "perdi el codigo: giro buscandolo")
                    return
                pos_codigo, normal = en_mapa
                falta = self.en_cuerpo(pos_codigo + (self.d_acercar(a) + self.brazo) * normal, centro, yaw)
                falta_giro = AR.envolver(math.atan2(-normal[1], -normal[0]) - yaw)
                vx, vy, wz, est = self.aj["acercar"].paso(t, falta, falta_giro)
                if est not in listos:
                    self.mandar(vx, vy, wz)
                    return self.vigilar(t, centro, yaw, falta, falta_giro, est)
                self.mandar(0.0, 0.0, 0.0)
                self.fase("medir", "delante del codigo (%.0f cm y %.0f grados de donde queria): lo miro quieto" % (
                    100 * float(np.hypot(*falta)), math.degrees(abs(falta_giro))))

            elif fase == "medir":
                # quieto y de frente: el promedio de estas vistas dice donde esta el codigo y hacia donde mira
                self.mandar(0.0, 0.0, 0.0)
                marca = self.marcas.get(codigo)
                n_vistas = len(marca.p) if marca is not None else 0
                if t - a["t_fase"] >= 1.0 and n_vistas >= 4:
                    pos_codigo, normal, _ = marca.valor()
                    a["z_codigo"] = float(pos_codigo[2]) if len(pos_codigo) > 2 else None
                    pos_codigo, normal = np.asarray(pos_codigo[:2], np.float64), np.asarray(normal[:2], np.float64)
                    # hacia donde mira el codigo: mejor la pared que ve el lidar (menos de 1 grado) que la camara
                    altura_l1 = float(pose[0][2])
                    nube = np.vstack(self.nube_medir) if self.nube_medir else np.zeros((0, 3))
                    zc = a.get("z_codigo")
                    if self.es_caja(a) and zc is not None:      # caja de marco: solo lo que esta a la altura del codigo
                        z0, z1 = zc - 0.15, zc + 0.15
                    else:
                        z0, z1 = altura_l1 - self.alto_l1 + 0.10, altura_l1 + 0.8
                    normal_pared, pos_pared, info = AR.pared(nube, pos_codigo, normal, z_min=z0, z_max=z1)
                    if normal_pared is not None:
                        de_donde = "la pared del lidar: %d puntos, %.1f grados distinta de la camara" % (
                            info["puntos"], info["grados"])
                        pos_codigo, normal = pos_pared, normal_pared
                    else:
                        de_donde = "la camara (%s)" % info
                    a["M"], a["n"] = pos_codigo, normal
                    camara = pose[0][:2] + self.cam["dx"] * np.array([math.cos(yaw), math.sin(yaw)])
                    if self.es_caja(a):
                        return self.medir_caja(a, info, normal_pared is not None, nube, altura_l1, n_vistas,
                                               float(np.hypot(*(a["M"] - camara))), de_donde)
                    return self.fase("girar", "medido (%d fotos, el codigo a %.2f m; hacia donde mira: %s): me doy "
                                              "vuelta" % (n_vistas, float(np.hypot(*(a["M"] - camara))), de_donde))
                if t - a["t_fase"] > 4.0:
                    a["intentos"] += 1
                    if a["intentos"] > 2:
                        return self.fallar("pierdo el codigo %d una y otra vez" % codigo)
                    self.fase("buscar", "no veo el codigo %d desde delante: giro buscandolo" % codigo)

            elif fase == "alinear":
                # 19/11 caja: afuera, en el eje, mirando al fondo, a caja_alinear de la camara al fondo
                self.corregir_eje(a, t, quieto=math.hypot(*self.ult_cmd[:2]) < 0.05 and abs(self.ult_cmd[2]) < 0.1)
                u_al = max(self.caja_alinear + self.brazo, (a.get("fondo") or 0.0) + self.nariz_m + 0.12)
                punto, rumbo = AR.objetivo_caja(a["eje_p"] + a["corr"], a["eje_n"], u_al)
                falta = self.en_cuerpo(punto, centro, yaw)
                falta_giro = AR.envolver(rumbo - yaw)
                vx, vy, wz, est = self.aj["alinear"].paso(t, falta, falta_giro)
                if est not in listos:
                    self.mandar(vx, vy, wz)
                    return self.vigilar(t, centro, yaw, falta, falta_giro, est)
                self.mandar(0.0, 0.0, 0.0)
                if est == "no":
                    a["intentos"] += 1
                    if a["intentos"] > 2:
                        return self.fallar("no logro alinearme con la caja (%.1f cm, %.1f grados): no entro" % (
                            100 * float(np.hypot(*falta)), math.degrees(abs(falta_giro))))
                    return self.fase("alinear", "alineando otra vez (%.1f cm, %.1f grados)" % (
                        100 * float(np.hypot(*falta)), math.degrees(abs(falta_giro))))
                # 25/11: la CAMARA confirma que el pasillo esta libre: desde la boca tiene que ver el codigo ENTERO en el
                # fondo (si algo se mete en el medio de la caja a la altura de la camara, lo tapa). Lo bajo lo mira el lidar
                if visto is None:
                    a.setdefault("t_sin_codigo", t)
                    if t - a["t_sin_codigo"] > 2.0:
                        return self.fallar("alineado pero NO veo el codigo del fondo: algo tapa el medio de la caja (o la "
                                           "luz). NO entro")
                    return
                a.pop("t_sin_codigo", None)
                self.fase("entrar", "ALINEADO con la caja (%.1f cm de costado, %.1f grados): entro derecho hasta %.0f cm "
                          "del fondo" % (100 * abs(float(falta[1])), math.degrees(abs(falta_giro)), 100 * self.caja_gap))

            elif fase == "entrar":
                # 19/11 caja: derecho por el eje hasta la nariz a caja_gap del fondo
                quieto = math.hypot(*self.ult_cmd[:2]) < 0.05 and abs(self.ult_cmd[2]) < 0.1
                self.corregir_eje(a, t, quieto)
                eje_p = a["eje_p"] + a["corr"]
                punto, rumbo = AR.objetivo_caja(eje_p, a["eje_n"], self.caja_gap + self.nariz_m)
                falta = self.en_cuerpo(punto, centro, yaw)
                falta_giro = AR.envolver(rumbo - yaw)
                u_c = float(np.dot(centro - eje_p, a["eje_n"]))
                sobre_eje = eje_p + u_c * a["eje_n"]                  # el punto del eje a la altura del centro
                e_lat = float(self.en_cuerpo(sobre_eje, centro, yaw)[1])
                vx, vy, wz, est = self.aj["entrar"].paso(t, u_c - (self.caja_gap + self.nariz_m), e_lat, falta_giro)
                # nunca mas cerca del fondo que lo pedido menos 2 cm (el L1 casi no ve tan cerca)
                al_fondo = float(np.dot(centro - eje_p, a["eje_n"])) - self.nariz_m
                if vx > 0.0 and al_fondo < self.caja_gap - 0.02:
                    vx = 0.0
                if vx > 0.1:
                    a["adelante"] = [x for x in a.get("adelante", []) if t - x[0] <= 1.2] + [(t, centro.copy())]
                else:
                    a["adelante"] = []
                    a.pop("t_adelante", None)
                if vx > 0.1:
                    a.setdefault("t_adelante", t)
                ad = a.get("adelante", [])
                frenado = (t - a.get("t_adelante", t) >= 2.0 and len(ad) >= 10 and t - ad[0][0] >= 1.1
                           and float(np.hypot(*(ad[-1][1] - ad[0][1]))) < 0.015)
                trabado = t - a["t_fase"] > 40.0
                if est not in listos and not frenado and not trabado:
                    self.mandar(vx, vy, wz)
                    return self.vigilar(t, centro, yaw, falta, falta_giro, est)
                self.mandar(0.0, 0.0, 0.0)
                tg = np.array([-a["eje_n"][1], a["eje_n"][0]])
                corrido = float(np.dot(centro - eje_p, tg))
                torcido = math.degrees(AR.envolver(yaw - rumbo))
                # cuanto le sobra a cada lado (con el ancho de la caja medido y el del perro de la huella)
                medio = self.huella_medio()
                lados = ""
                if a.get("ancho"):
                    holgura = a["ancho"] / 2 - medio
                    cola_lat = corrido - math.sin(math.radians(torcido)) * (self.cola_m)
                    nariz_lat = corrido + math.sin(math.radians(torcido)) * (self.nariz_m)
                    peor = max(abs(cola_lat), abs(nariz_lat))
                    lados = " | sobra ~%.1f cm a cada lado si queda centrado; el punto mas corrido del cuerpo esta a " \
                            "%.1f cm del medio -> queda %.1f cm al lado mas justo" % (100 * holgura, 100 * peor,
                                                                                     100 * (holgura - peor))
                nota = ""
                if frenado:
                    nota = " (paro: el freno o algo adelante no lo deja avanzar)"
                elif trabado:
                    nota = " (40 s sin terminar: paro aca)"
                elif est == "no":
                    nota = " (no pude dejarlo mas exacto)"
                self.en_caja = {"p": eje_p.copy(), "n": a["eje_n"].copy(), "fondo": a.get("fondo"), "t": t,
                                "ancho": a.get("ancho"),
                                "centro": centro.copy(), "M": a["M"] + a["corr"], "id": a["id"]}
                if (frenado or trabado) and al_fondo > self.caja_gap + 0.10:
                    # 19/11 noche: algo lo paro LEJOS del fondo (en la boca): NO se acuesta ahi
                    g = self.guardian if self.t_guardian is not None and t - self.t_guardian < 3.0 else {}
                    self.aco = None
                    return self.fin(False, "DOCKING EN CAJA: me pare con la nariz a %.0f cm del fondo y NO puedo avanzar "
                                           "(guardian: freno %s, parado por %s): no me acuesto aca. 'go2v2 dock-salir' para "
                                           "salir derecho" % (100 * al_fondo, g.get("freno") or "-",
                                                              g.get("parado_por") or "-"))
                self.aco = None
                self.fin(True, "DOCKING EN CAJA: LISTO. Corrido %.1f cm del eje, %.1f grados, nariz a %.1f cm del fondo%s%s: "
                         "me acuesto" % (100 * corrido, torcido, 100 * al_fondo, nota, lados))
                cliente = self.cli["acostar"]
                if cliente.service_is_ready():
                    cliente.call_async(self.Trigger.Request())
                else:
                    self.get_logger().error("no encuentro /go2/acostar (go2_guardian)")

            elif fase == "levantar":
                # 19/11 salir de la caja: pararse primero (estaba acostado)
                acostado = bool(self.guardian.get("acostado") or self.guardian.get("sentado")) \
                    if self.t_guardian is not None and t - self.t_guardian < 3.0 else False
                if acostado and not a.get("pidio_levantar"):
                    a["pidio_levantar"] = True
                    cliente = self.cli["levantar"]
                    if cliente.service_is_ready():
                        cliente.call_async(self.Trigger.Request())
                self.mandar(0.0, 0.0, 0.0)
                if acostado:
                    a["parado_desde"] = None
                    if t - a["t_fase"] > 10.0:
                        return self.fallar("no me pude parar para salir de la caja")
                    return
                a["parado_desde"] = a.get("parado_desde") or t
                if t - a["parado_desde"] >= (1.5 if a.get("pidio_levantar") else 0.3):
                    self.fase("salir", "parado: salgo derecho para atras")

            elif fase == "salir":
                c = self.en_caja
                fondo = c["fondo"] if c.get("fondo") else 0.85
                u_fuera = fondo + self.cola_m + 0.35
                self.corregir_eje(a, t, quieto=math.hypot(*self.ult_cmd[:2]) < 0.05 and abs(self.ult_cmd[2]) < 0.1)
                p_eje = c["p"] + a["corr"]
                punto, rumbo = AR.objetivo_caja(p_eje, c["n"], u_fuera)
                falta = self.en_cuerpo(punto, centro, yaw)
                falta_giro = AR.envolver(rumbo - yaw)
                u_c = float(np.dot(centro - p_eje, c["n"]))
                e_lat = float(self.en_cuerpo(p_eje + u_c * c["n"], centro, yaw)[1])
                vx, vy, wz, est = self.aj["salir"].paso(t, u_fuera - u_c, e_lat, falta_giro)
                if est not in listos and t - a["t_fase"] < 30.0:
                    self.mandar(vx, vy, wz)
                    return self.vigilar(t, centro, yaw, falta, falta_giro, est)
                self.mandar(0.0, 0.0, 0.0)
                pendiente = a.get("pendiente")
                self.en_caja, self.aco = None, None
                self.fin(True, "SALI DE LA CAJA (a %.0f cm de donde queria)%s" % (
                    100 * float(np.hypot(*falta)), "" if pendiente is None else ": voy a la meta"))
                if pendiente is not None:
                    self.ir_a(pendiente[0], pendiente[1])

            elif fase == "girar":
                # media vuelta: la cola hacia el codigo
                falta_giro = AR.envolver(math.atan2(a["n"][1], a["n"][0]) - yaw)
                _, _, w, est = self.aj["girar"].paso(t, (0.0, 0.0), falta_giro)
                if est not in listos:
                    self.mandar(0.0, 0.0, w)
                    return self.vigilar(t, centro, yaw, (0.0, 0.0), falta_giro, est)
                self.mandar(0.0, 0.0, 0.0)
                self.fase("retroceder", "la cola hacia el codigo (%.0f grados de mas): retrocedo hasta %.0f cm" % (
                    math.degrees(abs(falta_giro)), 100 * self.cola_dist))

            elif fase == "retroceder":
                # para atras hasta que la cola queda a cola_dist del codigo
                primera_parte = not a.get("pre_ok")
                distancia_cola = float(np.dot(centro - a["M"], a["n"])) - self.cola_m
                if primera_parte and distancia_cola - self.cola_dist <= self.antes_cola + 0.05:
                    a["pre_ok"], primera_parte = True, False   # ya esta cerca: directo al final
                extra = self.antes_cola if primera_parte else 0.0
                falta = self.en_cuerpo(a["M"] + (self.cola_dist + extra + self.cola_m) * a["n"], centro, yaw)
                falta_giro = AR.envolver(math.atan2(a["n"][1], a["n"][0]) - yaw)
                vx, vy, wz, est = self.aj["retroceder_pre" if primera_parte else "retroceder"].paso(t, falta, falta_giro)
                if primera_parte and est in listos:
                    a["pre_ok"] = True
                    self.get_logger().info("%s: a %.0f cm de donde va: el final despacio" % (
                        a["puesto"].upper(), 100 * float(np.hypot(*falta)) + 100 * self.antes_cola))
                    return self.mandar(0.0, 0.0, 0.0)
                trabado = t - a["t_fase"] > 45.0
                cola = float(np.dot(centro - a["M"], a["n"])) - self.cola_m
                # atras no ve (el cuerpo tapa al L1). Si ya quedo mas cerca de lo pedido, no va mas para atras.
                # Si le manda retroceder hace 2 s y no se movio, toco algo: para ahi y termina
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
                if est not in listos and not trabado and not toco:
                    self.mandar(vx, vy, wz)
                    return self.vigilar(t, centro, yaw, falta, falta_giro, est)
                corrido = float(np.dot(centro - a["M"], np.array([-a["n"][1], a["n"][0]])))
                al_final = PUESTOS[a["puesto"]][1]
                self.aco = None
                self.mandar(0.0, 0.0, 0.0)
                nota = ""
                if trabado or est == "no" or toco:
                    nota = " (no pude dejarlo mas preciso%s)" % (": trabado 45 s, freno?" if trabado else
                                                                 (": toco algo atras" if toco else ""))
                self.fin(True, "%s: LISTO, la cola a %.1f cm del codigo (corrido %.1f cm, %.1f grados)%s: %s" % (
                    a["puesto"].upper(), 100 * cola, 100 * corrido, math.degrees(falta_giro), nota,
                    "me acuesto" if al_final == "acostar" else "me siento"))
                cliente = self.cli[al_final]
                if cliente.service_is_ready():
                    cliente.call_async(self.Trigger.Request())
                else:
                    self.get_logger().error("no encuentro /go2/%s (go2_guardian)" % al_final)

        # ---- estado

        def publicar(self):
            """Cada medio segundo publica que ve, los puestos y el que esta en curso ('go2v2 aruco')."""
            t = self.ahora()
            puntos = leer_puntos()

            def info_puesto(p):
                punto = punto_de(p, puntos)
                return {"codigo": self.ids.get(p), "al_final": PUESTOS[p][1],
                        "punto": None if punto is None else [round(punto[0], 2), round(punto[1], 2)],
                        "grados": None if punto is None or punto[2] is None else round(math.degrees(punto[2]), 0)}
            info = {"camara": {"fuente": self.fuente, "ok": self.camara_ok(t), "pidiendo_hz": self.hz_ahora(),
                               "hz": self.n_fotos * 2, "ancho": self.ancho, "alto": self.alto, "ms": round(self.ms, 1),
                               "respuestas_videohub": self.n_resp, "codigo_videohub": self.ultimo_codigo,
                               "calibrada": self.cal is not None},
                    "ve": [{"id": codigo, "d": round(v[3], 2), "rumbo": round(v[4], 1),
                            "x": round(float(v[1][0]), 2), "y": round(float(v[1][1]), 2)}
                           for codigo, v in sorted(self.vistos.items()) if t - v[0] < 1.0],
                    "puestos": {p: info_puesto(p) for p in PUESTOS},
                    "en_curso": None if self.aco is None else {"puesto": self.aco["puesto"], "fase": self.aco["fase"],
                                                                 "caja": self.caja_medida()},
                    "mensaje": self.aco_msg}
            self.n_fotos = 0
            self.pub_est.publish(self.String(data=json.dumps(info)))
            try:
                self.publicar_caja()
            except Exception as e:  # noqa: BLE001  (dibujar nunca tumba el docking)
                self.get_logger().error("caja_rviz: %s" % e)

        def publicar_caja(self):
            """25/11: la caja en RViz (lineas en el mapa): paredes y fondo en verde, el pasillo del perro en amarillo."""
            if self.pub_caja is None:
                return
            c = self.caja_medida()
            if c is not None:
                self.ult_caja = c
            c = self.ult_caja
            if c is None:
                return
            p, n = np.array(c["p"]), np.array(c["n"])
            tg = np.array([-n[1], n[0]])
            med, fondo = c["ancho"] / 2.0, c["fondo"]
            pose = self.pose_l1()
            z0 = (float(pose[0][2]) - self.alto_l1) if pose is not None else 0.0
            m = self.Marker()
            m.header.frame_id = "map"
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns, m.id, m.type, m.action = "caja", 0, self.Marker.LINE_LIST, self.Marker.ADD
            m.scale.x = 0.012
            m.pose.orientation.w = 1.0
            from geometry_msgs.msg import Point as _P
            from std_msgs.msg import ColorRGBA as _C

            def seg(a, b, z, color):
                for q in (a, b):
                    pt = _P()
                    pt.x, pt.y, pt.z = float(q[0]), float(q[1]), float(z)
                    m.points.append(pt)
                    m.colors.append(color)
            verde, amarillo = _C(r=0.1, g=1.0, b=0.2, a=1.0), _C(r=1.0, g=0.9, b=0.0, a=1.0)
            esq = lambda u, v: p + u * n + v * tg
            for z in (z0 + 0.02, z0 + 0.40):
                seg(esq(0, -med), esq(0, med), z, verde)                 # fondo
                seg(esq(0, med), esq(fondo, med), z, verde)              # pared izquierda
                seg(esq(0, -med), esq(fondo, -med), z, verde)            # pared derecha
            for v in (-med, med):
                for u in (0.0, fondo):
                    a = esq(u, v)                                        # las 4 esquinas, paradas
                    pt1, pt2 = _P(), _P()
                    pt1.x, pt1.y, pt1.z = float(a[0]), float(a[1]), z0 + 0.02
                    pt2.x, pt2.y, pt2.z = float(a[0]), float(a[1]), z0 + 0.40
                    m.points += [pt1, pt2]
                    m.colors += [verde, verde]
            hm = self.huella_medio()
            for v in (-hm, hm):                                          # el pasillo del perro
                seg(esq(0, v), esq(fondo + 0.4, v), z0 + 0.03, amarillo)
            self.pub_caja.publish(m)

        # ---- 25/11 confirmar una bajada con la camara, inclinado

        def cb_confirmar_bajada(self, m):
            try:
                d = json.loads(m.data)
                pedido = {"id": int(d["id"]), "borde": [float(d["borde"][0]), float(d["borde"][1])],
                          "yaw": float(d["yaw"]), "z_l1": float(d["z_l1"])}
            except (ValueError, KeyError, TypeError, IndexError):
                return
            if self.aco is not None:
                return self.contestar(pedido, "no_se", "estoy haciendo un puesto (%s)" % self.aco["puesto"])
            self.bajada = dict(pedido, fase="inclinar", paso=0, t=self.ahora(), fotos=[], pitch0=None, giro_signo=False)
            self.get_logger().warn("BAJADA: me inclino y la miro con la camara (borde a (%.2f, %.2f))" % tuple(
                pedido["borde"]))

        @staticmethod
        def cabeceo_de(pose):
            """Cuanto mira hacia ABAJO el L1 (rad), de la pose del SLAM."""
            R = pose[1]
            return -math.asin(max(-1.0, min(1.0, float(R[2, 0]))))

        def inclinar(self, cab):
            self.pub_inclinar.publish(self.Float32(data=float("nan") if cab is None else float(cab) * self.baj_signo))

        def contestar(self, b, veredicto, motivo, prof=None):
            self.pub_veredicto.publish(self.String(data=json.dumps({"id": b["id"], "veredicto": veredicto,
                                                                    "motivo": motivo, "prof_m": prof})))
            (self.get_logger().warn if veredicto != "falsa" else self.get_logger().error)(
                "BAJADA: %s (%s)" % ({"real": "REAL", "falsa": "FALSA: no bajo", "no_se": "no se puede saber"}
                                     .get(veredicto, veredicto), motivo))

        def lazo_bajada(self):
            b = self.bajada
            if b is None:
                return
            t = self.ahora()
            if t - b["t"] > 25.0:
                self.inclinar(None)
                self.bajada = None
                return self.contestar(b, "no_se", "se me acabo el tiempo")
            if b["fase"] == "inclinar":
                pose = self.pose_l1()
                if pose is None:
                    return
                if b["pitch0"] is None:
                    b["pitch0"] = self.cabeceo_de(pose)
                cab = self.baj_cab[b["paso"]]
                self.inclinar(cab)
                b.update(fase="esperar", t_fase=t, cab=cab)
                return
            if b["fase"] == "esperar":
                if t - b["t_fase"] < self.baj_espera:
                    return
                f = self.ult_color
                if f is None or f[0] < b["t_fase"] + self.baj_espera - 0.2 or f[2] is None:
                    return                                   # una foto ya inclinado y quieto
                giro = self.cabeceo_de(f[2]) - b["pitch0"]
                if b["paso"] == 0 and giro < -0.4 * b["cab"] and not b["giro_signo"]:
                    # se inclino para ARRIBA: el signo del Euler es el otro (se aprende una vez)
                    self.baj_signo = -self.baj_signo
                    b["giro_signo"] = True
                    try:
                        with open(self.ruta_signo, "w") as fh:
                            json.dump({"signo": self.baj_signo}, fh)
                    except OSError:
                        pass
                    self.get_logger().warn("BAJADA: el perro miro para ARRIBA: invierto el signo del cabeceo (guardado)")
                    b["fase"] = "inclinar"
                    return
                if abs(giro) < 0.35 * b["cab"]:
                    self.inclinar(None)
                    self.bajada = None
                    return self.contestar(b, "no_se", "el perro no se inclino (%.0f de %.0f grados): Euler no responde con "
                                          "este firmware" % (math.degrees(giro), math.degrees(b["cab"])))
                b["fotos"].append((f[1], f[2], giro))
                if b["paso"] == 0:
                    b.update(paso=1, fase="inclinar")
                    return
                self.inclinar(None)
                self.bajada = None
                try:
                    v, motivo, prof = self.medir_bajada(b)
                except Exception as e:  # noqa: BLE001
                    v, motivo, prof = "no_se", "error midiendo: %s: %s" % (type(e).__name__, e), None
                return self.contestar(b, v, motivo, prof)

        def medir_bajada(self, b):
            """Las dos fotos inclinadas -> 'real' | 'falsa' | 'no_se' (brazo_vision.verificar_bajada, en el mapa)."""
            import cv2
            from types import SimpleNamespace
            from .brazo_vision import verificar_bajada
            (img_a, pose_a, ga), (img_b, pose_b, gb) = b["fotos"]
            alto, ancho = img_a.shape[:2]
            K, D = AR.intrinsecas(ancho, alto, self.cal)
            ua, ub = cv2.undistort(img_a, K, D), cv2.undistort(img_b, K, D)

            def T_de(pose):
                pos, R, _ = pose
                T = np.eye(4)
                T[:3, :3] = R @ AR.rot_cam(self.cam["cabeceo"])
                T[:3, 3] = np.asarray(pos, np.float64) + R @ np.array([self.cam["dx"], self.cam["dy"], self.cam["dz"]])
                return T
            cam = SimpleNamespace(K=K, fx=float(K[0, 0]))
            z_piso = b["z_l1"] - self.alto_l1
            r = verificar_bajada(ua, T_de(pose_a), ub, T_de(pose_b), cam, b["borde"], b["yaw"], z_piso)
            try:
                carpeta = os.path.expanduser("~/.go2_v2/bajadas")
                os.makedirs(carpeta, exist_ok=True)
                sello = time.strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(os.path.join(carpeta, "%s_%s_a.jpg" % (sello, r["veredicto"])), img_a)
                cv2.imwrite(os.path.join(carpeta, "%s_%s_b.jpg" % (sello, r["veredicto"])), img_b)
            except Exception:  # noqa: BLE001
                pass
            motivo = "%s; inclinado %.0f y %.0f grados" % (r.get("motivo", "-"), math.degrees(ga), math.degrees(gb))
            return r["veredicto"], motivo, r.get("prof_m")

        def caja_medida(self):
            """25/11: la caja MEDIDA (mapa, con la correccion de la camara) mientras se alinea / entra / sale, para el
            freno del guardian: ignora las paredes ya medidas y pone el fondo donde lo midio el docking. None = no hay
            (sin paredes medidas, o en otra fase). p = el fondo en el eje, n = del fondo hacia la boca."""
            a = self.aco
            if a is None:
                return None
            corr = a.get("corr")
            corr = np.zeros(2) if corr is None else np.asarray(corr, np.float64)
            if a["puesto"] == "salir":
                c = self.en_caja
                if c is None or not c.get("ancho") or not c.get("fondo"):
                    return None
                p, n, ancho, fondo = np.asarray(c["p"]) + corr, np.asarray(c["n"]), c["ancho"], c["fondo"]
            elif a.get("fase") in ("alinear", "entrar") and a.get("eje_p") is not None and a.get("ancho") \
                    and a.get("fondo"):
                p, n, ancho, fondo = np.asarray(a["eje_p"]) + corr, np.asarray(a["eje_n"]), a["ancho"], a["fondo"]
            else:
                return None
            return {"p": [round(float(p[0]), 4), round(float(p[1]), 4)], "n": [round(float(n[0]), 5), round(float(n[1]), 5)],
                    "ancho": round(float(ancho), 4), "fondo": round(float(fondo), 4)}

        def luz(self):
            """Encargado de la luz de la cabeza: luz_docking mientras hay un docking, luz_normal si no."""
            en_docking = self.aco is not None and self.aco.get("puesto") == "docking"
            t = self.ahora()
            if en_docking == self.luz_activa and not (en_docking and t - self.t_luz > 5.0):
                return
            brillo = max(0, min(10, self.luz_docking if en_docking else self.luz_normal))
            pedido = self._ReqVui()
            pedido.header.identity.id = next(self.cont)
            pedido.header.identity.api_id = 1005                 # VUI SetBrightness de Unitree
            pedido.header.policy.noreply = True
            pedido.parameter = json.dumps({"brightness": brillo})
            self.pub_vui.publish(pedido)
            if en_docking != self.luz_activa:
                self.get_logger().info("luz de la cabeza: %d (%s)" % (brillo, "docking" if en_docking else "fin del docking"))
            self.luz_activa, self.t_luz = en_docking, t

        def revisar(self):
            """Cada 5 s: relee la calibracion de la camara y avisa si no llega imagen."""
            cal = leer_cal()
            if cal != self.cal:
                self.cal = cal
                if cal:
                    self.get_logger().warn("camara calibrada: fx %.1f (go2v2 calibrar-camara)" % cal["fx"])
            if not self.camara_ok(self.ahora()):
                if self.topico:
                    que_pasa = "no llega nada por %s" % self.topico
                elif self.n_resp == 0:
                    que_pasa = "el videohub del Go2 no contesta (/api/videohub/response)"
                else:
                    que_pasa = "el videohub contesta con error %s" % self.ultimo_codigo
                self.get_logger().warn("CAMARA: sin imagen: %s. 'go2v2 camara' lo prueba" % que_pasa,
                                       throttle_duration_sec=60.0)

    NodoAruco.rclpy = rclpy
    return NodoAruco


def main_nodo():
    NodoAruco = _clase()
    rclpy = NodoAruco.rclpy
    rclpy.init()
    nodo = NodoAruco()
    try:
        rclpy.spin(nodo)
    except KeyboardInterrupt:
        pass
    finally:
        nodo.destroy_node()
        rclpy.try_shutdown()


def _pedir_fotos(segundos, cb_foto):
    """Pide fotos al videohub durante unos segundos. Devuelve cuantas respuestas, los codigos de error y el tamano."""
    import rclpy
    from rclpy.node import Node
    from unitree_api.msg import Request, Response
    rclpy.init()
    nodo = Node("go2_camara_prueba")
    info = {"resp": 0, "codigos": {}, "bytes": 0}
    contador = iter(range(1, 1 << 30))

    def cb(m):
        if m.header.identity.api_id != API_VIDEO:
            return
        info["resp"] += 1
        codigo = int(m.header.status.code)
        info["codigos"][codigo] = info["codigos"].get(codigo, 0) + 1
        if codigo == 0:
            datos = bytes_de(m.binary)
            info["bytes"] = len(datos)
            cb_foto(datos)
    pub = nodo.create_publisher(Request, "/api/videohub/request", 5)
    nodo.create_subscription(Response, "/api/videohub/response", cb, 5)
    empezo = time.monotonic()
    while time.monotonic() - empezo < segundos:
        pedido = Request()
        pedido.header.identity.id = next(contador)
        pedido.header.identity.api_id = API_VIDEO
        pedido.header.policy.noreply = False
        pub.publish(pedido)
        rclpy.spin_once(nodo, timeout_sec=0.15)
    nodo.destroy_node()
    rclpy.try_shutdown()
    return info


def prueba(segundos=5.0):
    """Para 'go2v2 camara' cuando no llega imagen: pide fotos, dice que pasa y guarda la ultima."""
    import cv2
    det = None
    try:
        det = AR.Detector()
    except ImportError as ex:
        print("OpenCV sin aruco: %s" % ex)
    ultima = {}

    def foto(datos):
        img = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            ultima["img"] = img
    info = _pedir_fotos(segundos, foto)
    lineas = ["videohub del Go2 (%.0f s pidiendo fotos): %d respuestas, codigos %s, ultima foto %d bytes"
              % (segundos, info["resp"], info["codigos"], info["bytes"])]
    if info["resp"] == 0:
        lineas.append("NO CONTESTA: el servicio de video del Go2 no responde por DDS (con el Air puede no estar). Opcion: "
                      "una camara USB en la laptop/el perro ('imagen_topico' de go2_aruco)")
    elif "img" not in ultima:
        lineas.append("contesta pero sin foto (codigo de error de Unitree arriba)")
    else:
        img = ultima["img"]
        vistos = []
        if det is not None:
            K, D = AR.intrinsecas(img.shape[1], img.shape[0], leer_cal())
            for codigo, esquinas in det.detectar(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)):
                pose_codigo = det.pose(esquinas, K, D)
                if pose_codigo is not None:
                    pos, _ = AR.en_l1(pose_codigo[0], pose_codigo[1])
                    vistos.append((codigo, esquinas, float(np.hypot(pos[0] - AR.CAM["dx"], pos[1]))))
        cv2.imwrite(RUTA_PRUEBA + ".jpg", dibujar(img, vistos, ancho=img.shape[1]))
        lineas.append("FOTO OK: %dx%d, codigos: %s" % (img.shape[1], img.shape[0],
                                                       ", ".join("%d a %.2f m" % (c, d) for c, _, d in vistos) or "ninguno"))
    texto = "\n".join(lineas)
    print(texto)
    with open(RUTA_PRUEBA + ".txt", "w") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + texto + "\n")
    return 0 if "img" in ultima else 1


def calibrar(dist_m, segundos=6.0):
    """'go2v2 calibrar-camara D': con un codigo de 15 cm derecho y centrado a D metros, compara lo que dice la camara
    con la distancia de verdad y corrige fx y fy."""
    import cv2
    det = AR.Detector()
    medidas, tamano = [], []

    def foto(datos):
        gris = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gris is None:
            return
        tamano[:] = [gris.shape[1], gris.shape[0]]
        K, D = AR.intrinsecas(gris.shape[1], gris.shape[0], leer_cal())
        for _codigo, esquinas in det.detectar(gris):
            pose_codigo = det.pose(esquinas, K, D)
            if pose_codigo is not None:
                medidas.append(float(pose_codigo[1][2]))
    _pedir_fotos(segundos, foto)
    if len(medidas) < 5:
        print("no vi el codigo (%d vistas): derecho, centrado, a %.2f m y con luz" % (len(medidas), dist_m))
        return 1
    mediana = float(np.median(medidas))
    K, D = AR.intrinsecas(tamano[0], tamano[1], leer_cal())
    escala = dist_m / mediana
    if not 0.7 < escala < 1.4:
        print("la camara dice %.2f m y tu %.2f m: demasiado distinto (lado del codigo 15 cm?). No guardo"
              % (mediana, dist_m))
        return 1
    K[0, 0] *= escala
    K[1, 1] *= escala
    escribir_cal(K, D, tamano[0], tamano[1], nota="(%.2f m medidos, la camara decia %.3f)" % (dist_m, mediana))
    print("listo: la camara decia %.3f m (%d vistas) y son %.2f -> fx %.1f. Guardado en %s (go2_aruco lo toma solo)"
          % (mediana, len(medidas), dist_m, K[0, 0], RUTA_CAL))
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "calibrar":
        sys.exit(calibrar(float(sys.argv[2])))
    if len(sys.argv) > 1 and sys.argv[1] == "prueba":
        sys.exit(prueba())
    sys.exit(main_nodo())
