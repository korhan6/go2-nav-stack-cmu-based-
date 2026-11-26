"""go2_guardian: el unico nodo que le habla al perro (ver guardian_logica.py).

  /cmd_vel (geometry_msgs/TwistStamped, pathFollower de CMU)  -> /api/sport/request (Move/StopMove)
  /joy (PS4, solo el control fisico) -> CRUZ acostar | TRIANGULO levantar | CIRCULO pausa |
                                    SHARE+CUADRADO bloquear | SHARE+CIRCULO recuperar
                                    (L1 y R1 los usa CMU: borrar grafo de rutas / mapa de terreno)
  /terrain_map (solo la hora)    -> sin mapa de terreno > 1.5 s: quieto (la evasion no ve)
  servicios std_srvs/Trigger     -> /go2/acostar /go2/levantar /go2/bloquear /go2/desbloquear
                                    /go2/pausa /go2/recuperar
  /go2/guardian_estado (JSON 2 Hz)
Ademas apaga la evasion de obstaculos de Unitree (frena al perro y lo deja pisando en el sitio: la
evasion la hace el planificador de CMU) y manda StopMove al arrancar y al cerrarse.
"""
import itertools
import math
import json
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Joy, PointCloud2
from std_msgs.msg import Bool, Int8, String
from std_srvs.srv import Trigger

from unitree_api.msg import Request, Response

from .guardian_logica import API_STOPMOVE, MODO_ESCALERA, Guardian

EVITA_SET, EVITA_GET = 1001, 1002          # servicio "obstacles_avoid" de Unitree
# /joy que NO son el control: los botones de RViz de CMU, 'go2v2 ir/parar' y 'go2v2 manejar'
JOY_AJENOS = ("goalpoint_tool", "waypoint_tool", "teleop_panel", "go2v2", "teclado")


class NodoGuardian(Node):
    def __init__(self):
        super().__init__("go2_guardian")
        P = self.declare_parameter
        self.g = Guardian(vx_max=float(P("vx_max", 1.0).value), vy_max=float(P("vy_max", 0.6).value),
                          wz_max=float(P("wz_max", 1.5).value), vigencia=float(P("vigencia", 0.25).value),
                          freewalk=bool(P("freewalk", True).value),
                          v_min_caminar=float(P("v_min_caminar", 0.0).value),
                          odom_max=float(P("odom_max_edad", 0.6).value),
                          terreno_max=float(P("terreno_max_edad", 1.5).value),
                          lidar_max=float(P("lidar_max_edad", 0.5).value),
                          giro_max=float(P("giro_max_s", 30.0).value),
                          salto_vel=float(P("salto_vel", 2.5).value),
                          salto_giro=float(P("salto_giro", 4.0).value),
                          vueltas_rad=float(P("vueltas_rad", 4.0).value),
                          vueltas_s=float(P("vueltas_s", 8.0).value),
                          sensor_x=float(P("sensorOffsetX", 0.3).value),
                          coherencia_m=float(P("coherencia_m", 0.05).value),
                          suavizado=(None if not bool(P("suavizar", True).value) else
                                     {k: float(P(k, v).value) for k, v in (
                                         ("acc_lin", 0.8), ("dec_lin", 1.5), ("acc_lat", 0.6), ("dec_lat", 1.2),
                                         ("acc_giro", 2.0), ("dec_giro", 3.0), ("tau_giro", 0.15))}),
                          llegada=(None if not bool(P("llegada_suave", True).value) else
                                   {k: float(P(k, v).value) for k, v in (
                                       ("frenar_desde", 1.5), ("d_llegada", 0.4), ("v_lejos", 0.5),
                                       ("v_llegada", 0.25), ("giro_llegada", 0.5))}),
                          freno=(None if not bool(P("freno_cercania", True).value) else
                                 {k: float(P("freno_" + k, v).value) for k, v in (
                                     ("largo", 0.70), ("ancho", 0.36), ("margen", 0.12), ("margen_v", 0.6),
                                     ("margen_acople", 0.06))}),
                          angosto_lento=bool(P("angosto_lento", True).value),
                          holgura_lenta=float(P("holgura_lenta", 0.06).value),
                          holgura_rapida=float(P("holgura_rapida", 0.25).value),
                          v_lenta=float(P("v_lenta", 0.22).value),
                          slam_tol_m=float(P("slam_tol_m", 0.25).value),
                          slam_tol_grados=float(P("slam_tol_grados", 8.0).value),
                          path_max=float(P("path_max_edad", 0.6).value),
                          giro_ventana=float(P("giro_ventana_s", 3.0).value),
                          giro_frac=float(P("giro_frac_min", 0.3).value),
                          giro_cmd_min=float(P("giro_cmd_min", 1.0).value),
                          giro_reintento=float(P("giro_reintento_s", 5.0).value),
                          deriva_m=float(P("deriva_m", 0.08).value),
                          deriva_grados=float(P("deriva_grados", 3.0).value),
                          deriva_s=float(P("deriva_s", 2.0).value),
                          # 01/11: OMNI: navegando, el giro va hacia el rumbo de go2_planlocal (/go2/rumbo) y el pathFollower
                          # solo traslada: esquiva de costado sin frenar ni girar. omni:=false = el giro del pathFollower
                          omni=(None if not bool(P("omni", True).value) else
                                {"k": float(P("rumbo_k", 1.5).value), "giro_max": float(P("rumbo_giro_max", 1.0).value),
                                 "vigencia": float(P("rumbo_vigencia", 0.35).value)}),
                          # 18/11: PERFIL DE VELOCIDAD (/go2/v_tope de go2_planlocal): navegando sola puede ir hasta perfil_vmax
                          # (launch vel_max) con el tope de ese ciclo. 0 = sin perfil (vx_max siempre)
                          perfil_vmax=float(P("perfil_vmax", 0.0).value),
                          perfil_vigencia=float(P("perfil_vigencia", 0.5).value),
                          # 18/11: el SLAM se mueve > contra_m m en 1 s para el otro lado que las patas (o sin ellas) = se
                          # perdio: PARO como un salto. 0 = no revisar
                          contra_m=float(P("contra_m", 0.35).value),
                          # 19/11: girando en el sitio FAST-LIO (go2.girar_quieto) no publica nube: se tolera hasta esto
                          girando_lidar_max=float(P("girando_lidar_max", 8.0).value))
        self.freno_alto = float(P("freno_alto", 0.25).value)    # m sobre el piso: desde aca es obstaculo
        # 18/11: el freno de cercania mira hasta donde puede frenar a la velocidad mas alta (1.2 m hasta ~1.2 m/s; a 2.5 m/s
        # ~3 m). Antes 1.2 m fijo: mas rapido que eso, lo de adelante entraba al freno cuando ya no alcanzaba a parar
        self.radio_freno2 = self.g.radio_freno() ** 2
        self.terreno_raw = None
        self.pose_lidar = None
        self.apagar_evita = bool(P("apagar_evitacion_unitree", True).value)
        self.lock = threading.Lock()
        self.ids = itertools.count(int(time.time() * 1000) % 1_000_000_000)   # seguro entre hilos
        self.pub_req = self.create_publisher(Request, "/api/sport/request", 10)
        self.pub_evita = self.create_publisher(Request, "/api/obstacles_avoid/request", 10)
        self.pub_stop = self.create_publisher(Int8, "/stop", 5)
        self.pub_est = self.create_publisher(String, "/go2/guardian_estado", 5)
        grupo = MutuallyExclusiveCallbackGroup()
        self.create_subscription(TwistStamped, "/cmd_vel", self.cb_cmd, 10, callback_group=grupo)
        self.create_subscription(Joy, "/joy", self.cb_joy, 10, callback_group=grupo)
        self.create_subscription(TwistStamped, "/go2/cmd_escalera", self.cb_cmd_escalera, 10, callback_group=grupo)
        # 01/11: OMNI: el segundo pathFollower (dirDiffThre 1.4, launch: pathFollowerOmni)
        self.create_subscription(TwistStamped, "/go2/cmd_vel_omni", self.cb_cmd_omni, 10, callback_group=grupo)
        # 01/11 tarde: ARUCO (go2_aruco): el tramo final del docking y la marcha de escaleras (codigo 1 / CUADRADO)
        self.create_subscription(TwistStamped, "/go2/cmd_acople", self.cb_cmd_acople, 10, callback_group=grupo)
        self.create_subscription(String, "/go2/marcha", self.cb_marcha, 5, callback_group=grupo)
        self.modo_robot, self.t_modo_robot, self.marcha_avisada = None, None, None
        try:
            from unitree_go.msg import SportModeState
            # el perro dice en que modo esta (error_code: 2010 = escaleras con el firmware 1.1.x): para confirmar la marcha
            self.create_subscription(SportModeState, "/lf/sportmodestate", self.cb_sport, qos_profile_sensor_data,
                                     callback_group=grupo)
        except ImportError:
            pass
        self.create_subscription(Response, "/api/obstacles_avoid/response", self.cb_evita, 10, callback_group=grupo)
        # el mapa de terreno: solo importa que llegue (raw: sin deserializar la nube en Python)
        self.create_subscription(PointCloud2, "/terrain_map", self.cb_terreno, 2, callback_group=grupo, raw=True)
        # la nube que Point-LIO YA registro: si deja de llegar, la pose sale solo de la IMU (drift).
        # best effort: no frena a Point-LIO si este nodo se atrasa
        self.create_subscription(PointCloud2, "/registered_scan", self.cb_lidar, qos_profile_sensor_data,
                                 callback_group=grupo, raw=True)
        # 30/10: el freno de cercania TAMBIEN mira la nube del L1 de AHORA en el marco del CUERPO
        # (/utlidar/transformed_cloud de go2_sensores): no pasa por el SLAM ni por el mapa de terreno. Si el SLAM se
        # corrio, go2_metas puede borrar una pared real como 'fantasma' (300 s) y el mapa ya no la tiene; y la nube
        # registrada de Point-LIO no tiene nada a menos de 0.3 m del L1 (zona ciega): simulado, el perro frenaba a
        # 20 cm de la pared, la pared entraba en la zona ciega, el freno se soltaba y la atravesaba.
        self.scan_raw = None
        self.t_scan = -1e9
        self.n_freno_nube = 0
        self.piso_nube = None
        self.nube_freno = bool(P("freno_nube", True).value)
        self.cerca_l1 = float(P("freno_nube_desde", 0.22).value)    # m del L1: mas cerca es el propio perro
        self.create_subscription(PointCloud2, "/utlidar/transformed_cloud", self.cb_scan, qos_profile_sensor_data,
                                 callback_group=grupo, raw=True)
        # el camino del planificador local: si deja de llegar, el pathFollower sigue el ultimo a ciegas
        from nav_msgs.msg import Path
        self.create_subscription(Path, "/path", self.cb_path, 5, callback_group=grupo, raw=True)
        # la pose de Point-LIO (miles por segundo): se guarda cruda y se lee a 10 Hz para detectar saltos
        self.odom_raw = None
        self.create_subscription(Odometry, "/state_estimation", self.cb_odom, qos_profile_sensor_data,
                                 callback_group=grupo, raw=True)
        self.create_timer(0.1, self.revisar_pose, callback_group=MutuallyExclusiveCallbackGroup())
        # freno de cercania: los obstaculos del mapa de terreno pegados al cuerpo, 10 Hz
        self.create_timer(0.1, self.revisar_cerca, callback_group=MutuallyExclusiveCallbackGroup())
        # distancia a la meta y si llego (go2_metas): frena al llegar y se queda quieto en la meta
        self.create_subscription(String, "/go2/llegada", self.cb_llegada, 5, callback_group=grupo)
        # 30/10: las patas dicen que el perro esta quieto (go2_patas): si igual el SLAM se mueve, deriva
        from std_msgs.msg import Bool
        self.create_subscription(Bool, "/go2/quieto", self.cb_quieto, 10, callback_group=grupo)
        # 30/10 noche: localizacion en el mapa guardado: FAST-LIO avisa cuando pone la pose (salto a proposito) y go2_ubicar
        # dice si sabe donde esta el perro (si no: no camina solo)
        self.create_subscription(String, "/go2/reubicado", self.cb_reubicado, 5, callback_group=grupo)
        self.create_subscription(String, "/go2/ubicar_estado", self.cb_ubicar, 5, callback_group=grupo)
        # holgura del planlocal: en pasillos estrechos baja la velocidad
        from std_msgs.msg import Float32
        self.create_subscription(Float32, "/go2/holgura", self.cb_holgura, 5, callback_group=grupo)
        # 01/11: OMNI: el rumbo del cuerpo que quiere go2_planlocal (mapa, rad; NaN = ninguno)
        self.create_subscription(Float32, "/go2/rumbo", self.cb_rumbo, 5, callback_group=grupo)
        # 19/11: girando en el sitio (go2_patas): FAST-LIO no publica nube mientras tanto (go2.girar_quieto)
        self.create_subscription(Bool, "/go2/girando", self.cb_girando, 10, callback_group=grupo)
        # 18/11: perfil de velocidad de go2_planlocal (m/s; NaN = ninguno)
        self.create_subscription(Float32, "/go2/v_tope", self.cb_v_tope, 5, callback_group=grupo)
        # 31/10: las patas dicen cuanto camino el perro (para no confundir un hueco sin nube caminando con un salto del SLAM)
        self.create_subscription(TwistStamped, "/go2/vel_patas", self.cb_vel_patas, 20, callback_group=grupo)
        # 31/10: reinicio COMPLETO del SLAM desde el control (SHARE + L1) o el servicio /go2/slam_reset (lo mismo que
        # 'go2v2 slam-reset': FAST-LIO de cero + terreno + rutas + mapa, el origen donde esta el perro)
        from std_msgs.msg import Empty
        self.pub_reset_far = self.create_publisher(Empty, "/reset_visibility_graph", 2)
        self.pub_joy = self.create_publisher(Joy, "/joy", 2)
        self.cli_borrar = self.create_client(Trigger, "/go2/borrar_mapa", callback_group=MutuallyExclusiveCallbackGroup())
        self.reset_fase = None              # (t, fase)
        for nombre, fn in (("acostar", self.g.acostar), ("levantar", self.g.levantar),
                           ("bloquear", self.g.bloquear), ("desbloquear", self.g.desbloquear),
                           ("pausa", self.g.alternar_pausa), ("recuperar", self.g.recuperar),
                           ("slam_reiniciado", self.g.slam_reiniciado), ("slam_reset", self.g.pedir_reset),
                           ("sentar", self.g.sentar),
                           ("marcha_escalera", lambda t: self.g.poner_marcha(t, "escalera", "go2v2 marcha")),
                           ("marcha_normal", lambda t: self.g.poner_marcha(t, "normal", "go2v2 marcha"))):
            self.create_service(Trigger, "/go2/" + nombre, self._srv(nombre, fn), callback_group=grupo)
        self.create_timer(self.g.periodo, self.lazo, callback_group=MutuallyExclusiveCallbackGroup())
        self.create_timer(0.5, self.estado, callback_group=MutuallyExclusiveCallbackGroup())
        self.create_timer(3.0, self.revisar_evitacion, callback_group=MutuallyExclusiveCallbackGroup())
        self.create_timer(0.2, self.revisar_reset, callback_group=MutuallyExclusiveCallbackGroup())
        self.create_timer(1.0, self.revisar_marcha, callback_group=MutuallyExclusiveCallbackGroup())
        # 31/10 noche: el freno de cercania con el cuerpo MEDIDO ('go2v2 calibrar-ancho', huella.py); se actualiza solo
        self.freno_antes = None if self.g.freno is None else (self.g.freno["ancho"], self.g.freno["largo"])
        # 08/11: lo de guardian.yaml, para volver si se borra un valor de medidas_robot.py (huella.py)
        if self.g.freno is not None:
            self.g.freno.setdefault("lado", 0.7)
            self.base_med = {"FRENO_MARGEN": self.g.freno["margen"], "FRENO_MARGEN_V": self.g.freno["margen_v"],
                             "FRENO_LADO_FRAC": self.g.freno["lado"], "FRENO_ALTO": self.freno_alto,
                             "HOLGURA_LENTA": self.g.holgura_lenta, "HOLGURA_RAPIDA": self.g.holgura_rapida,
                             "V_LENTA": self.g.v_lenta}
        self.vigia_huella = None
        if self.g.freno is not None and bool(P("usar_huella", True).value):
            try:
                from . import huella as HU
                self.vigia_huella = HU.Vigia()
                self.revisar_huella()
                self.create_timer(3.0, self.revisar_huella, callback_group=MutuallyExclusiveCallbackGroup())
            except ImportError:
                pass
        self.evita = None
        self.n_cmd = 0
        self.pausa_prev = False

        # Watchdog temporal de Point-LIO:
        # no compara el reloj del sensor contra el reloj ROS del sistema.
        self.ultimo_stamp_odom = None
        self.t_ultimo_avance_odom = None
        self.mandar([(API_STOPMOVE, None)])
        self.get_logger().info("go2_guardian listo: /cmd_vel -> perro (Move a %.0f Hz, StopMove si la orden "
                               "se vence %.2f s). PS4: CRUZ acostar, TRIANGULO levantar, CIRCULO pausa, "
                               "SHARE+CUADRADO bloquear, SHARE+CIRCULO recuperar (CUADRADO = ir a la escalera y "
                               "PS = ir a la base: go2_aruco)"
                               % (1.0 / self.g.periodo, self.g.vigencia))

    def ahora(self):
        return time.monotonic()

    # ------------------------------------------------------------------ entradas
    def cb_cmd(self, m):
        # pathFollower sella /cmd_vel con el timestamp de la odometria usada.
        # Ese reloj puede tener un offset fijo respecto al reloj del sistema.
        # Por eso comprobamos si el timestamp sigue avanzando usando reloj monotónico.
        st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        t_mon = self.ahora()

        with self.lock:
            if st > 0:
                if self.ultimo_stamp_odom is None:
                    # Primer timestamp valido: iniciar el watchdog.
                    self.ultimo_stamp_odom = st
                    self.t_ultimo_avance_odom = t_mon

                elif st > self.ultimo_stamp_odom + 1e-6:
                    # Point-LIO avanzó a una medición más reciente.
                    self.ultimo_stamp_odom = st
                    self.t_ultimo_avance_odom = t_mon

                elif st < self.ultimo_stamp_odom - 1e-3:
                    # Reinicio o salto hacia atrás del reloj del sensor.
                    # Reiniciar la referencia temporal y dar un nuevo periodo de validación.
                    self.ultimo_stamp_odom = st
                    self.t_ultimo_avance_odom = t_mon

            edad = self._edad(t_mon)
            self.g.orden(
                t_mon,
                m.twist.linear.x,
                m.twist.linear.y,
                m.twist.angular.z,
                edad
            )
            self.n_cmd += 1

    def _edad(self, t_mon):
        if self.t_ultimo_avance_odom is None:
            return None
        return max(0.0, t_mon - self.t_ultimo_avance_odom)

    def cb_cmd_omni(self, m):
        with self.lock:
            self.g.orden_omni(self.ahora(), m.twist.linear.x, m.twist.linear.y, m.twist.angular.z)

    def cb_cmd_acople(self, m):
        with self.lock:
            self.g.orden_acople(self.ahora(), m.twist.linear.x, m.twist.linear.y, m.twist.angular.z)

    def cb_marcha(self, m):
        """'escalera', 'normal' o 'alternar', con ':quien lo pide' opcional (go2_aruco: 'escalera:codigo 1 a 1.2 m')."""
        cual, _, por = str(m.data).partition(":")
        with self.lock:
            out = self.g.poner_marcha(self.ahora(), cual.strip().lower(), por.strip())
        self.mandar(out)

    def cb_sport(self, m):
        try:
            self.modo_robot, self.t_modo_robot = int(m.error_code), self.ahora()
        except (AttributeError, TypeError, ValueError):
            pass

    def revisar_marcha(self):
        """2.5 s despues de pedir la marcha de escaleras: el perro tiene que decir 2010 (/lf/sportmodestate). Si no, avisa
        una vez (con otro firmware el pedido puede no servir)."""
        g, t = self.g, self.ahora()
        if g.marcha != "escalera" or t - g.t_marcha < 2.5 or g.acostado or g.bloqueado:
            if g.marcha != "escalera":
                self.marcha_avisada = None
            return
        if self.t_modo_robot is None or t - self.t_modo_robot > 2.0 or self.marcha_avisada == g.t_marcha:
            return
        self.marcha_avisada = g.t_marcha
        if self.modo_robot == MODO_ESCALERA:
            self.get_logger().info("el perro confirma la marcha de ESCALERAS (modo %d)" % self.modo_robot)
        else:
            self.get_logger().error("pedi la marcha de ESCALERAS (WalkStair 1049) y el perro dice modo %s (escaleras = %d): "
                                    "con este firmware puede no servir. Probala en la app de Unitree" % (
                                        self.modo_robot, MODO_ESCALERA))

    def cb_cmd_escalera(self, m):
        """go2_escaleras: subir de frente / bajar en reversa. Reemplaza al planificador mientras llegue."""
        t_mon = self.ahora()
        with self.lock:
            self.g.orden_escalera(t_mon, m.twist.linear.x, m.twist.linear.y, m.twist.angular.z, self._edad(t_mon))

    def cb_terreno(self, m):
        self.terreno_raw = m
        with self.lock:
            self.g.terreno(self.ahora())

    def revisar_cerca(self):
        """Obstaculos (freno_alto < altura < 1.49: sin las 'paredes sin datos') a menos de 1.2 m, en el marco
        del centro del cuerpo -> guardian (freno de cercania)."""
        m, pose = self.terreno_raw, self.pose_lidar
        if m is None or pose is None or self.g.freno is None:
            return
        if isinstance(m, (bytes, bytearray)):
            from rclpy.serialization import deserialize_message
            m = deserialize_message(m, PointCloud2)
        n = m.width * m.height
        campos = {f.name: f.offset for f in m.fields}
        if n == 0 or not all(k in campos for k in ("x", "y", "z", "intensity")):
            xy = np.zeros((0, 2))
        else:
            from .filtros import xyz_de_nube
            xyz, crudo = xyz_de_nube(m.data, n, m.point_step, [campos[c] for c in ("x", "y", "z")])
            o = campos["intensity"]
            h = np.ascontiguousarray(crudo[:, o:o + 4]).view(np.float32)[:, 0]
            x, y, yaw = pose
            cx, cy = x - self.g.sensor_x * math.cos(yaw), y - self.g.sensor_x * math.sin(yaw)
            dx, dy = xyz[:, 0] - cx, xyz[:, 1] - cy
            escalera = self.g.escalera_activa(self.ahora())
            alto_min = max(self.freno_alto, 0.4) if escalera else self.freno_alto
            if not escalera and self.g.acople_activo(self.ahora()):
                # 19/11 noche: en el DOCKING (go2_aruco) la caja la midio el docking: el terreno marcaba el adentro de una
                # caja de marco como 'caida sin ver el fondo' (1.3) y sus tablas como 'borde' (1.4) y lo frenaba en la
                # boca. Esos codigos no frenan; lo que de verdad esta alto (listones, el fondo) si
                k = (h > alto_min) & (h < 1.29) & (dx * dx + dy * dy < self.radio_freno2)
            elif escalera:
                # en la maniobra de escalera: la bajada que se esta bajando (codigo 1.3 de go2_terreno) y los
                # escalones (hasta 0.4 m) no frenan; una pared, una baranda o una persona si
                k = (h > alto_min) & (h < 1.49) & (np.abs(h - 1.3) > 0.02) & (dx * dx + dy * dy < self.radio_freno2)
            else:
                k = (h > alto_min) & (h < 1.49) & (dx * dx + dy * dy < self.radio_freno2)
            c, s = math.cos(yaw), math.sin(yaw)
            xy = np.c_[c * dx[k] + s * dy[k], -s * dx[k] + c * dy[k]]
        # en la maniobra de escalera no: los escalones de adelante quedan mas altos que el piso de la nube
        if self.nube_freno and not self.g.escalera_activa(self.ahora()):
            xy_nube = self._obstaculos_nube(self.freno_alto)
            if len(xy_nube):
                xy = np.vstack([xy, xy_nube])
        with self.lock:
            self.g.obstaculos(self.ahora(), xy)

    def cb_scan(self, m):
        self.scan_raw = m
        self.t_scan = self.ahora()

    def cb_path(self, _m):
        with self.lock:
            self.g.path(self.ahora())

    def _obstaculos_nube(self, alto_min):
        """Obstaculos de la nube del L1 de AHORA en el marco del cuerpo ('body' de go2_sensores: el L1 enderezado,
        sensorOffsetX adelante del centro, sin el propio perro) a menos de 1.2 m del centro. Altura contra el piso
        de la MISMA nube (percentil 10 de z cerca: el L1 ve mucho piso). Solo puntos con vecinos (un punto suelto
        es un fantasma del domo). Vacio si la nube es vieja."""
        m = self.scan_raw
        if m is None or self.ahora() - self.t_scan > 0.3:
            return np.zeros((0, 2))
        if isinstance(m, (bytes, bytearray)):
            from rclpy.serialization import deserialize_message
            m = deserialize_message(m, PointCloud2)
        n = m.width * m.height
        campos = {f.name: f.offset for f in m.fields}
        if n == 0 or not all(k in campos for k in ("x", "y", "z")):
            return np.zeros((0, 2))
        from .filtros import xyz_de_nube
        p, _ = xyz_de_nube(m.data, n, m.point_step, [campos[c] for c in ("x", "y", "z")])
        # 31/10: lo que esta a menos de 'cerca_l1' m del L1 es el propio perro (la carcasa de la cabeza, debajo y delante
        # del domo): 'go2v2 que-ve' mostraba 5-46 puntos "a 0.0 m de la nariz, 0.25 m de alto" con el perro quieto en el
        # medio de la sala -> el freno no lo dejaba avanzar. La zona ciega de FAST-LIO (y del terreno) es 0.3 m
        p = p[np.einsum("ij,ij->i", p, p) > self.cerca_l1 * self.cerca_l1]
        sx = self.g.sensor_x
        xc, yc = p[:, 0] + sx, p[:, 1]                       # al centro del cuerpo
        r2 = xc * xc + yc * yc
        cerca = r2 < 1.44                                    # el piso, cerca (como siempre)
        if int(cerca.sum()) < 10:
            return np.zeros((0, 2))
        piso = float(np.percentile(p[cerca, 2], 10))
        piso = min(max(piso, -0.45), -0.10)                  # de pie el piso queda ~0.25 m bajo 'body'
        self.piso_nube = round(piso, 3)
        h = p[:, 2] - piso
        k = (r2 < self.radio_freno2) & (h > alto_min) & (h < 1.2)   # 18/11: los obstaculos, hasta donde frena
        if not k.any():
            self.n_freno_nube = 0
            return np.zeros((0, 2))
        xy = np.c_[xc[k], yc[k]]
        # puntos sueltos fuera: cuenta por celda de 5 cm (con las 8 vecinas)
        c = np.floor(xy / 0.05).astype(np.int64)
        clave = c[:, 0] * 100003 + c[:, 1]
        uni, inv, cnt = np.unique(clave, return_inverse=True, return_counts=True)
        tot = np.zeros(len(xy), np.int64)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                v = (c[:, 0] + di) * 100003 + (c[:, 1] + dj)
                pos = np.searchsorted(uni, v)
                pos = np.clip(pos, 0, len(uni) - 1)
                tot += np.where(uni[pos] == v, cnt[pos], 0)
        xy = xy[tot >= 3]
        F = self.g.freno
        hl, hw = F["largo"] / 2, F["ancho"] / 2
        enc = (np.abs(xy[:, 0]) < hl + F["margen"] + F["margen_v"]) & (np.abs(xy[:, 1]) < hw + F["margen"])
        self.n_freno_nube = int(enc.sum())
        return xy

    def cb_odom(self, m):
        self.odom_raw = m

    def revisar_huella(self):
        # 09/11: un valor raro en medidas_robot.py nunca puede tumbar el nodo (si se cae, el perro no se mueve)
        try:
            self._revisar_huella()
        except Exception as e:  # noqa: BLE001
            self.get_logger().error('medidas_robot.py / huella: no pude aplicar (%s: %s); sigo con lo de antes'
                                    % (type(e).__name__, e))

    def _revisar_huella(self):
        p = self.vigia_huella.cambio()
        for av in self.vigia_huella.avisos:
            self.get_logger().warn(av)
        self.vigia_huella.avisos = []
        if p is None:
            return
        ancho, largo = (p["freno_ancho"], p["freno_largo"]) if p.get("_cuerpo") else self.freno_antes
        med = p.get("_medidas", {})
        v = lambda k: float(med.get(k, self.base_med[k]))
        with self.lock:
            F = self.g.freno
            F["ancho"], F["largo"] = float(ancho), float(largo)
            F["margen"], F["margen_v"], F["lado"] = v("FRENO_MARGEN"), v("FRENO_MARGEN_V"), v("FRENO_LADO_FRAC")
            self.radio_freno2 = self.g.radio_freno() ** 2      # 18/11: con los margenes nuevos
            self.freno_alto = v("FRENO_ALTO")
            self.g.holgura_lenta, self.g.v_lenta = v("HOLGURA_LENTA"), v("V_LENTA")
            self.g.holgura_rapida = max(v("HOLGURA_RAPIDA"), self.g.holgura_lenta + 0.01)
        self.get_logger().info("freno de cercania con el cuerpo de %.0f x %.0f cm%s; margen %.0f cm (+%.0f cm por m/s, "
                               "costados x%.2f), desde %.2f m de alto; angosto: %.2f m/s con holgura <= %.0f cm" % (
            100 * largo, 100 * ancho, (" (%s)" % p["_texto"]) if p.get("_cuerpo") else " (sin huella: el de antes)",
            100 * F["margen"], 100 * F["margen_v"], F["lado"], self.freno_alto, self.g.v_lenta, 100 * self.g.holgura_lenta))

    def revisar_pose(self):
        m, self.odom_raw = self.odom_raw, None
        if m is None:
            return
        if isinstance(m, (bytes, bytearray)):
            from rclpy.serialization import deserialize_message
            m = deserialize_message(m, Odometry)
        p, q = m.pose.pose.position, m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose_lidar = (p.x, p.y, yaw)
        with self.lock:
            self.g.pose(self.ahora(), p.x, p.y, yaw)

    def cb_llegada(self, m):
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        with self.lock:
            self.g.meta(self.ahora(), d.get("d"), d.get("llego", False))

    def cb_quieto(self, m):
        with self.lock:
            self.g.quieto(self.ahora(), m.data)

    def cb_reubicado(self, m):
        try:
            d = json.loads(m.data)
            texto = "(se movio %.2f m y %.1f grados)" % (math.hypot(d.get("dx", 0), d.get("dy", 0)),
                                                         d.get("dyaw_grados", 0))
        except (ValueError, TypeError, AttributeError):
            texto = ""
        with self.lock:
            self.g.reubicado(self.ahora(), texto)

    def cb_ubicar(self, m):
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        with self.lock:
            self.g.ubicar_estado(self.ahora(), d.get("modo"), d.get("motivo"))

    def cb_vel_patas(self, m):
        with self.lock:
            self.g.patas_vel(self.ahora(), m.twist.linear.x, m.twist.linear.y, m.twist.angular.z)

    # ------------------------------------------------------------------ reinicio del SLAM (SHARE + L1)
    @staticmethod
    def _matar_slam():
        """Mata fastlio_mapping / pointlio_mapping (el launch los vuelve a lanzar: respawn). Como 'go2v2 slam-reset'."""
        import os
        import signal
        n = 0
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                with open("/proc/%s/cmdline" % d, "rb") as f:
                    exe = f.read().split(b"\0")[0].decode("latin1", "replace")
            except OSError:
                continue
            if exe.endswith("fastlio_mapping") or exe.endswith("pointlio_mapping"):
                try:
                    os.kill(int(d), signal.SIGTERM)
                    n += 1
                except OSError:
                    pass
        return n

    def revisar_reset(self):
        t = self.ahora()
        with self.lock:
            pedido = self.g.reset_pedido
            self.g.reset_pedido = False
        if pedido and self.reset_fase is None:
            n = self._matar_slam()
            self.get_logger().warn("SLAM-RESET: %s; espero que renazca (~4 s)" %
                                   ("SLAM detenido" if n else "no encontre el proceso del SLAM (sigo igual)"))
            self.reset_fase = (t, 1)
            return
        if self.reset_fase is None or t - self.reset_fase[0] < 4.0:
            return
        from std_msgs.msg import Empty
        self.pub_reset_far.publish(Empty())
        j = Joy()
        j.header.frame_id = "go2v2"
        j.axes = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        j.buttons = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]          # R1 = borrar el mapa de terreno (CMU y go2_terreno)
        self.pub_joy.publish(j)
        if self.cli_borrar.service_is_ready():
            self.cli_borrar.call_async(Trigger.Request())
        with self.lock:
            out = self.g.slam_reiniciado(t)
        self.mandar(out)
        self.reset_fase = None
        self.get_logger().warn("SLAM-RESET listo: SLAM, terreno, rutas y mapa desde cero (el origen es donde esta el perro)")

    def cb_rumbo(self, m):
        with self.lock:
            self.g.rumbo(self.ahora(), float(m.data))

    def cb_girando(self, m):
        with self.lock:
            self.g.girando(self.ahora(), bool(m.data))

    def cb_v_tope(self, m):
        with self.lock:
            self.g.set_v_tope(self.ahora(), m.data)

    def cb_holgura(self, m):
        with self.lock:
            self.g.set_holgura(m.data, self.ahora())

    def cb_lidar(self, _m):
        with self.lock:
            self.g.lidar(self.ahora())

    def cb_joy(self, m):
        if m.header.frame_id == "teclado":
            with self.lock:
                self.g.modo_manual(list(m.axes))     # A/D/S/Z/C van en manual (R2): sin anti-giro
                if any(abs(a) > 0.05 for i, a in enumerate(m.axes) if i in (0, 3, 4)):
                    self.g.orden_usuario()
                    self.g.palanca(self.ahora())
            return
        if m.header.frame_id in JOY_AJENOS:
            with self.lock:
                self.g.orden_usuario()               # meta nueva (RViz, go2v2 ir/parar)
            return
        # el joy_node publica 20 veces por segundo aunque nadie toque nada: solo cuenta como orden del
        # usuario si mueve un stick, aprieta un gatillo o un boton (antes cada mensaje borraba al toque los
        # frenos 'da vueltas' y 'SLAM corrido')
        ejes = list(m.axes)
        palancas = any(abs(a) > 0.12 for i, a in enumerate(ejes) if i in (0, 1, 3, 4))
        gatillos = any(i < len(ejes) and ejes[i] < -0.1 for i in (2, 5))
        with self.lock:
            if palancas or gatillos or any(m.buttons):
                self.g.orden_usuario()               # el PS4
            if palancas:
                self.g.palanca(self.ahora())
            out = self.g.joystick(self.ahora(), list(m.buttons), ejes)
        self.mandar(out)

    def _srv(self, nombre, fn):
        def cb(_req, res):
            with self.lock:
                out = fn(self.ahora())
            self.mandar(out)
            res.success = True
            res.message = nombre
            return res
        return cb

    def cb_evita(self, m):
        if m.header.identity.api_id != EVITA_GET or m.header.status.code != 0:
            return
        try:
            self.evita = bool(json.loads(m.data).get("enable"))
        except (ValueError, AttributeError):
            pass

    # ------------------------------------------------------------------ salida
    def pedido(self, api, parametros=None, pub=None, sin_respuesta=True):
        r = Request()
        r.header.identity.id = next(self.ids)
        r.header.identity.api_id = api
        r.header.policy.noreply = sin_respuesta
        r.parameter = json.dumps(parametros) if parametros is not None else ""
        (pub or self.pub_req).publish(r)

    def mandar(self, lista):
        for api, par in lista:
            self.pedido(api, par)

    def lazo(self):
        with self.lock:
            out = self.g.paso(self.ahora())
            avisos, self.g.avisos = self.g.avisos, []
            g = self.g
            pausa = g.pausa or g.bloqueado or g.acostado or g.sentado or self.ahora() < g.quieto_hasta
        self.mandar(out)
        for a in avisos:
            self.get_logger().warn(a)
        if pausa != self.pausa_prev:
            # que el seguidor de ruta de CMU tambien frene (y no arranque de golpe al soltar)
            self.pub_stop.publish(Int8(data=15 if pausa else 0))
            self.pausa_prev = pausa

    def revisar_evitacion(self):
        if not self.apagar_evita:
            return
        if self.evita:
            self.get_logger().warn("evasion de obstaculos de Unitree PRENDIDA: la apago (la hace CMU)")
            self.pedido(EVITA_SET, {"enable": False}, pub=self.pub_evita)
        self.pedido(EVITA_GET, None, pub=self.pub_evita, sin_respuesta=False)

    def estado(self):
        with self.lock:
            g = self.g
            d = {"acostado": g.acostado, "sentado": g.sentado, "bloqueado": g.bloqueado, "pausa": g.pausa,
                 "moviendo": g.moviendo, "orden": [round(v, 3) for v in g.cmd],
                 "orden_hace_s": round(self.ahora() - g.t_cmd, 2) if g.t_cmd > 0 else None,
                 "cmd_hz": self.n_cmd * 2, "move_hz": g.n_move * 2, "stops": g.n_stop,
                 "vencidas": g.n_vencidas, "evasion_unitree": self.evita, "manual": g.manual,
                 "parado_por": g.motivo_parada,
                 "edad_odom_s": None if g.edad_odom is None else round(g.edad_odom, 3),
                 "slam_dudoso": g.slam_dudoso, "slam_corrido": g.slam_corrido, "salto": g.salto,
                 "vueltas": g.vueltas, "incoherente": g.incoherente, "freno_nube": self.n_freno_nube,
                 "deriva": g.deriva, "no_gira": g.no_gira, "quieto_patas": g.quieto_patas,
                 "ubicacion": None if g.ubicacion is None else g.ubicacion[1],
                 "piso_nube": self.piso_nube,
                 "meta_m": g.meta_dist, "en_meta": g.meta_llego, "freno": g.freno_activo,
                 "omni": None if g.omni is None else ("usando (rumbo %.0f)" % math.degrees(g.rumbo_obj) if g.omni_usado and g.rumbo_obj is not None
                                                      else "como antes (pasillo / sin rumbo)"),
                 "perfil": (None if g.perfil_vmax <= g.vx_max else
                            ("tope %.2f m/s" % g.v_tope if g.perfil_usado and g.v_tope is not None else "tope de siempre")),
                 "escalera": g.escalera_activa(self.ahora()),
                 "marcha": g.marcha, "marcha_por": g.marcha_por, "modo_robot": self.modo_robot,
                 "docking": g.acople_activo(self.ahora()),
                 "orden_docking": None if g.cmd_aco is None else [round(v, 3) for v in g.cmd_aco],
                 "terreno_hace_s": None if g.t_terreno is None else round(self.ahora() - g.t_terreno, 2),
                 "lidar_hace_s": None if g.t_lidar is None else round(self.ahora() - g.t_lidar, 2)}
            self.n_cmd = 0
            g.n_move = 0
        self.pub_est.publish(String(data=json.dumps(d)))

    def cerrar(self):
        for _ in range(3):
            self.pedido(API_STOPMOVE)
            time.sleep(0.05)


def main():
    # sin el manejador de Ctrl+C de rclpy: el de rclpy apaga ROS ANTES de que se pueda mandar el
    # ultimo StopMove (y el perro podria seguir con la ultima orden). Aca: Ctrl+C -> StopMove -> fin
    try:
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    except (ImportError, TypeError):
        rclpy.init()
    n = NodoGuardian()
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(n)
    try:
        ex.spin()
    except (KeyboardInterrupt, Exception) as e:
        if not isinstance(e, KeyboardInterrupt):
            n.get_logger().error("guardian: %r" % (e,))
    finally:
        try:
            n.cerrar()
        except Exception:
            pass
        try:
            ex.shutdown(timeout_sec=1.0)
        except Exception:
            pass
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
