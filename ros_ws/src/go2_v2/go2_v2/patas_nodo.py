"""Nodo go2_patas: junta la IMU del cuerpo y las patas del Go2 y se las pasa al SLAM.
La logica pesada esta en patas.py (que se prueba sin ROS).

Lo que escucha:
  /lowstate               la IMU del cuerpo y la fuerza de los pies (500 Hz). /lf/lowstate es el de respaldo
  /sportmodestate         lo que Unitree sabe de las patas: velocidad, giro, posicion, altura del cuerpo
  /api/sport/request      las ordenes que manda el guardian (si hay orden de caminar, no esta quieto)
  /utlidar/transformed_raw_imu   la IMU del L1, solo para compararla con la del cuerpo

Lo que publica:
  /go2/imu_cuerpo         la IMU del cuerpo con la hora bien puesta
  /go2/quieto             el perro esta quieto: FAST-LIO pone la velocidad en cero
  /go2/mapa_ok            false durante un golpe o caida: esas nubes no van al mapa
  /go2/vel_patas          la velocidad segun las patas (la usa el guardian)
  /go2/vel_patas_slam     la misma velocidad para FAST-LIO (con el brazo hasta el L1)
  /go2/odom_unitree       la pose del L1 segun Unitree: FAST-LIO la usa como base del movimiento
  /go2/congelar           el perro esta echado: FAST-LIO congela la pose
  /go2/patas_estado y /go2/autocalib_estado   como va todo (los muestra 'go2v2 estado' y 'go2v2 autocalib')

Ademas se autocalibra en vivo (autocalib.py): la escala de las patas contra el SLAM y el atraso y la rotacion de la
IMU del L1 contra la del cuerpo. Lo guarda en ~/.go2_v2/autocalib.yaml.
"""
import json
import math
import os
import time

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu
from std_msgs.msg import Bool, String

from . import patas as PT
from .relojes import RelojLlegada, RelojTick

try:
    from . import autocalib as AC
except ImportError:  # si la imagen es vieja y no tiene autocalib.py, sigue sin autocalibrar
    AC = None

API_MOVE = 1008
APIS_QUE_PARAN = (1003, 1001, 1005)  # StopMove, Damp, StandDown



def es_giro_en_sitio(giro, avance, giro_min=0.35, radio_max=0.25):
    """10/11 noche: girando en el sitio = gira rapido y el radio del giro (avance / giro) es chico. Caminar en circulo no."""
    giro = abs(float(giro))
    return giro > giro_min and float(avance) < radio_max * giro

class NodoPatas(Node):
    def __init__(self):
        super().__init__("go2_patas")
        P = self.declare_parameter
        self.publicar_imu = bool(P("publicar_imu", True).value)

        # quien decide si esta quieto, si hubo un golpe, y el que compara las dos IMU
        self.q = PT.Quietud(giro_max=float(P("quieto_giro", 0.08).value),
                            acel_max=float(P("quieto_acel", 0.6).value),
                            vel_max=float(P("quieto_vel", 0.05).value),
                            quieto_s=float(P("quieto_s", 0.3).value))
        # solo caidas y golpes fuertes: con umbrales bajos saltaba caminando y el mapa dejaba de crecer
        self.golpe = PT.Golpe(acel_max=float(P("golpe_acel", 15.0).value), giro_max=float(P("golpe_giro", 4.0).value),
                              inclinacion_max=float(P("golpe_inclinacion", 40.0).value))
        self.cruce = PT.CruceIMU()
        self.reloj = RelojTick()
        self.reloj_llegada = RelojLlegada()

        rapida = QoSProfile(depth=50, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        corta = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        self.pub_imu = self.create_publisher(Imu, "/go2/imu_cuerpo", 200)
        self.pub_quieto = self.create_publisher(Bool, "/go2/quieto", 10)
        self.pub_ok = self.create_publisher(Bool, "/go2/mapa_ok", 10)
        self.pub_est = self.create_publisher(String, "/go2/patas_estado", 5)
        self.pub_vel = self.create_publisher(TwistStamped, "/go2/vel_patas", 50)
        self.publicar_vel = bool(P("publicar_vel", True).value)

        self.vel_ult = None                  # la ultima velocidad (para el estado)
        self.est = {"lowstate": 0, "lf_lowstate": 0, "malos": 0, "imu_pub": 0, "repetidos": 0, "sport": 0}
        self.t_low = -1e9                    # cuando llego el ultimo /lowstate rapido
        self.ult_tick = None
        self.ult_sello = 0.0
        self.quieto_prev = None
        self.ok_prev = None
        self.t_cruce = time.monotonic()

        try:
            from unitree_go.msg import LowState
            self.create_subscription(LowState, "/lowstate", lambda m: self.cb_low(m, False), rapida, raw=True)
            self.create_subscription(LowState, "/lf/lowstate", lambda m: self.cb_low(m, True), rapida, raw=True)
        except ImportError:
            self.get_logger().error("sin unitree_go: no puedo leer la IMU del cuerpo (FAST-LIO no va a arrancar)")
        try:
            from unitree_go.msg import SportModeState
            self.ult_sport = 0.0
            for topico in ("/sportmodestate", "/lf/sportmodestate"):
                self.create_subscription(SportModeState, topico, self.cb_sport, corta)
        except ImportError:
            self.get_logger().warn("sin SportModeState: 'quieto' sale solo de la IMU del cuerpo y de las ordenes")
        try:
            from unitree_api.msg import Request
            self.create_subscription(Request, "/api/sport/request", self.cb_orden, 20)
        except ImportError:
            pass
        self.create_subscription(Imu, "/utlidar/transformed_raw_imu", self.cb_l1, rapida)

        # autocalibracion en vivo
        self.autocalib = bool(P("autocalib", True).value) and AC is not None
        self.ruta_ac = os.path.expanduser(str(P("autocalib_archivo", "~/.go2_v2/autocalib.yaml").value))
        self.atraso_max = float(P("atraso_max_s", 0.25).value)

        # cuantos metros adelante del centro del cuerpo esta la IMU que usa FAST-LIO (el L1: 0.3)
        self.brazo_slam = float(P("brazo_slam", 0.3).value)
        # girando en el sitio las patas no se cortan aunque no coincidan con el SLAM
        self.patas_al_girar = bool(P("patas_al_girar", True).value)
        # corte de las patas al frenar (apagado: medimos que la velocidad de Unitree no llega tarde)
        self.frenada = PT.Frenada(caida=float(P("frenada_caida", 0.12).value),
                                  caida_giro=float(P("frenada_caida_giro", 0.2).value),
                                  sostener_s=float(P("frenada_s", 0.6).value)) if bool(P("frenada", False).value) else None
        self.n_frenada_cortadas = 0
        # las patas van siempre a FAST-LIO, tal cual (Unitree da 1.02 veces lo que dicen las articulaciones, sin atraso)
        self.patas_siempre = bool(P("patas_siempre", True).value)
        # con false, girando en el sitio las nubes no se agregan al mapa
        self.mapa_al_girar = bool(P("mapa_al_girar", True).value)
        self.t_sitio = -1e9
        self.en_sitio = False
        self.n_giro_protegido = 0

        # el atraso de la IMU del cuerpo: lo que ya se corrige y hacia donde va (despacio, 5 ms por segundo)
        self.corr_atraso = 0.0
        self.obj_atraso = 0.0
        self.t_atraso = None
        self.escala = None
        self.consenso = None
        self.pub_vel_slam = self.create_publisher(TwistStamped, "/go2/vel_patas_slam", 50)

        # la pose del L1 segun Unitree, para que FAST-LIO la use de base (go2.odom_unitree)
        from nav_msgs.msg import Odometry as _Odom
        self._Odom = _Odom
        self.pub_odom_u = self.create_publisher(_Odom, "/go2/odom_unitree", 50)

        # perro echado o sentado: FAST-LIO congela la pose. Se suelta cuando lleva 'de_pie_s' segundos de pie
        self.altura_echado = float(P("altura_echado", 0.22).value)
        self.altura_de_pie = float(P("altura_de_pie", 0.27).value)
        self.de_pie_s = float(P("de_pie_s", 1.5).value)
        self.congelado = False
        self.t_alto = None
        self.t_pub_congelar = -1e9
        self.pub_congelar = self.create_publisher(Bool, "/go2/congelar", 10)
        # 10/11 noche: GIRANDO EN EL SITIO -> FAST-LIO deja el centro quieto y gira con la IMU (go2.girar_quieto)
        self.pub_girando = self.create_publisher(Bool, "/go2/girando", 10)
        self.t_pub_girando = -1e9
        self.girando_prev = False
        self.t_girando = -1e9

        # 09/11: GUARDIA DE LA ODOMETRIA (patas.GuardiaOdom): si las patas mienten (salto / reinicio de Unitree, inclinado en
        # un escalon, golpe, maniobra de escalera, patina) NO se le mandan a FAST-LIO (odom_unitree ni vel_patas_slam) y
        # sigue con el lidar solo; en salto o patinada el mapa se pausa. guardia_odom:=false = como antes
        self.guardia = PT.GuardiaOdom(
            salto_m=float(P("guardia_salto_m", 0.15).value),
            inclinacion_max=float(P("guardia_inclinacion", 12.0).value),   # 09/11: 8 -> 12 (caminando normal llega a 8)
            espera_s=float(P("guardia_espera_s", 2.0).value),
            patina_m=float(P("guardia_patina_m", 0.15).value),
            patina_frac=float(P("guardia_patina_frac", 0.4).value)) if bool(P("guardia_odom", True).value) else None
        self.guardia_ok_prev = True
        self.guardia_cortes = 0
        if self.guardia is not None:
            from nav_msgs.msg import Odometry as _OdomG
            self.create_subscription(_OdomG, "/state_estimation", self.cb_slam_guardia, corta)
            self.create_subscription(String, "/go2/escalera_estado", self.cb_escalera_guardia, 5)

        self.pub_ac_imu = self.create_publisher(String, "/go2/autocalib_imu", 5)
        self.pub_ac_est = self.create_publisher(String, "/go2/autocalib_estado", 5)
        self.aporte_slam = False
        self.n_imu_corr = 0
        self.t_guardado = None
        self.cambio_sin_guardar = False
        self.efectivos = None
        self.giro = None                     # el que revisa cada giro en el sitio (autocalib.GiroSitio)

        # de donde se lee la calibracion al arrancar (el reproceso lee la del perro y guarda en su carpeta)
        self.ruta_leer = os.path.expanduser(str(P("autocalib_leer", "").value)) or self.ruta_ac
        if self.autocalib:
            guardado = AC.leer(self.ruta_leer) or {}
            escalas = None
            if all(("escala_" + eje) in guardado for eje in "xyw"):
                escalas = {eje: float(guardado["escala_" + eje]) for eje in "xyw"}
                if not all(0.4 <= v <= 3.0 for v in escalas.values()):
                    escalas = None
            self.escala = AC.EscalaPatas(sensor_x=float(P("sensorOffsetX", 0.3).value), k0=escalas)
            self.consenso = AC.ConsensoIMU()
            if hasattr(AC, "GiroSitio"):
                self.giro = AC.GiroSitio(sensor_x=self.escala.sx)
            atraso_guardado = guardado.get("atraso_cuerpo_s")
            if isinstance(atraso_guardado, float) and abs(atraso_guardado) <= self.atraso_max:
                self.corr_atraso = self.obj_atraso = atraso_guardado
            if escalas:
                self.get_logger().info("autocalibracion: cargada de %s: escala patas adelante %.2f, lado %.2f, giro "
                                       "%.2f; atraso IMU cuerpo %.0f ms" % (self.ruta_leer, escalas["x"], escalas["y"],
                                                                           escalas["w"], 1000 * self.corr_atraso))
            else:
                self.get_logger().info("autocalibracion: de cero (camina recto, de lado y gira: 'go2v2 autocalib' "
                                       "muestra como va)")
            from nav_msgs.msg import Odometry
            self.create_subscription(Odometry, "/state_estimation", self.cb_odom, corta)
            self.create_subscription(String, "/go2/fastlio_estado", self.cb_fastlio, 5)
            self.create_timer(0.2, self.paso_autocalib)
        elif AC is None:
            self.get_logger().error("falta go2_v2/autocalib.py en la imagen: corre 'go2v2 instalar' (sigo sin autocalibrar)")

        self.create_timer(0.05, self.publicar_banderas)
        self.create_timer(1.0, self.estado)
        self.get_logger().info("go2_patas: IMU del cuerpo -> /go2/imu_cuerpo (FAST-LIO), /go2/quieto (ZUPT), "
                               "/go2/mapa_ok")

    def ahora(self):
        return time.monotonic()

    def hora_ros(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # ---- IMU del cuerpo

    def cb_low(self, datos, es_respaldo):
        """Llega /lowstate: la IMU del cuerpo. Le pone la hora bien y la publica para FAST-LIO."""
        llego = self.ahora()
        if es_respaldo and llego - self.t_low < 0.5:
            return  # esta llegando el rapido, el de respaldo no hace falta
        if not es_respaldo:
            self.t_low = llego
        self.est["lf_lowstate" if es_respaldo else "lowstate"] += 1
        lectura = PT.leer_lowstate(bytes(datos) if not isinstance(datos, (bytes, bytearray)) else datos)
        if lectura is None:
            self.est["malos"] += 1
            return
        if lectura["tick"] is not None and lectura["tick"] == self.ult_tick:
            self.est["repetidos"] += 1
            return
        self.ult_tick = lectura["tick"]

        # la hora: con el tick del perro si sirve, si no con la hora de llegada
        hora_llegada = self.hora_ros()
        sello = None if lectura["tick"] is None else self.reloj.hora(hora_llegada, lectura["tick"])
        de_donde = "tick"
        if sello is None:
            sello = self.reloj_llegada.hora(hora_llegada)
            de_donde = "llegada"
        sello += self.corr_atraso  # el atraso medido contra el L1
        if sello <= self.ult_sello:
            sello = self.ult_sello + 1e-5  # nunca para atras: FAST-LIO borra su cola si pasa
        self.ult_sello = sello
        self.fuente_hora = de_donde

        giro, acel = lectura["giro"], lectura["acel"]
        self.q.imu(llego, giro, acel)
        self.golpe.imu(llego, giro, acel, lectura["rpy"])
        self.cruce.cuerpo(sello, giro)
        if self.publicar_imu:
            m = Imu()
            m.header.stamp.sec, m.header.stamp.nanosec = int(sello), int((sello % 1.0) * 1e9)
            m.header.frame_id = "imu_cuerpo"
            m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = (float(v) for v in giro)
            m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = (float(v) for v in acel)
            m.orientation.w = 1.0
            m.orientation_covariance[0] = -1.0  # sin orientacion, FAST-LIO no la usa
            self.pub_imu.publish(m)
            self.est["imu_pub"] += 1
        # si cambio quieto o golpe, se avisa ya, sin esperar el timer
        if self.q.quieto != self.quieto_prev or self.golpe.ok(llego) != self.ok_prev:
            self.publicar_banderas()

    def cb_l1(self, m):
        """La IMU del L1, solo para compararla con la del cuerpo."""
        hora = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        self.cruce.l1(hora, (m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z))

    # ---- lo que dice Unitree de las patas

    def cb_sport(self, m):
        """Llega /sportmodestate (a ~60 Hz como mucho)."""
        t = self.ahora()
        if t - self.ult_sport < 0.015:
            return
        self.ult_sport = t
        self.est["sport"] += 1
        self.q.deporte(t, m.velocity, m.yaw_speed, m.foot_force)
        self.revisar_si_esta_echado(t, m)
        self.alimentar_guardia(t, m)
        self.publicar_odom_unitree(m)
        if self.publicar_vel:
            self.publicar_velocidades(t, m)

    def revisar_si_esta_echado(self, t, m):
        """Con la altura del cuerpo: si esta echado, FAST-LIO congela la pose (el L1 de la cabeza baja e inclina
        y el SLAM se iba 1.3 m y 69 grados). Se suelta cuando lleva un rato de pie."""
        try:
            altura = float(m.body_height)
        except (TypeError, AttributeError, ValueError):
            return
        if not math.isfinite(altura) or altura <= 0.0:
            return
        estaba = self.congelado
        if altura < self.altura_echado:
            self.congelado, self.t_alto = True, None
        elif self.congelado:
            if altura > self.altura_de_pie:
                self.t_alto = t if self.t_alto is None else self.t_alto
                if t - self.t_alto >= self.de_pie_s:
                    self.congelado = False
            else:
                self.t_alto = None
        if self.congelado != estaba or t - self.t_pub_congelar > 0.1:
            self.pub_congelar.publish(Bool(data=self.congelado))
            self.t_pub_congelar = t
        if self.congelado != estaba:
            self.get_logger().info("altura del cuerpo %.2f m: %s" % (
                altura, "ECHADO -> pose del SLAM congelada" if self.congelado else "de pie -> pose del SLAM libre"))

    # ---- 09/11: guardia de la odometria (patas.GuardiaOdom)

    def alimentar_guardia(self, t, m):
        g = self.guardia
        if g is None:
            return
        try:
            rpy = m.imu_state.rpy
            x, y, yaw = float(m.position[0]), float(m.position[1]), float(rpy[2])
            roll, pitch = float(rpy[0]), float(rpy[1])
        except (TypeError, IndexError, AttributeError, ValueError):
            return
        if not all(math.isfinite(c) for c in (x, y, yaw, roll, pitch)):
            return
        # la del L1 (como la pose del SLAM): girando en el sitio el L1 da vueltas aunque el centro no se mueva
        salto = g.unitree(t, x + self.brazo_slam * math.cos(yaw), y + self.brazo_slam * math.sin(yaw), yaw)
        if salto:
            self.get_logger().warn("GUARDIA ODOMETRIA: %s -> FAST-LIO sigue SOLO con el lidar y el mapa en pausa un rato"
                                   % salto)
        g.inclinacion(t, roll, pitch)
        self.revisar_guardia(t)

    def cb_slam_guardia(self, m):
        p = m.pose.pose.position
        self.guardia.slam(self.ahora(), float(p.x), float(p.y))
        self.revisar_guardia(self.ahora())

    def cb_escalera_guardia(self, m):
        try:
            estado = json.loads(m.data).get("estado", "libre")
        except (ValueError, AttributeError):
            return
        self.guardia.maniobra_escalera(self.ahora(), estado not in ("libre", "parar", None))

    def revisar_guardia(self, t):
        ok = self.guardia.confiable(t)
        if ok != self.guardia_ok_prev:
            if not ok:
                self.guardia_cortes += 1
                self.get_logger().warn("GUARDIA ODOMETRIA: no le creo a las patas (%s): FAST-LIO solo con el lidar"
                                       % self.guardia.motivo, throttle_duration_sec=2.0)
            else:
                self.get_logger().info("GUARDIA ODOMETRIA: las patas otra vez a FAST-LIO", throttle_duration_sec=2.0)
            self.guardia_ok_prev = ok

    def patas_confiables(self):
        return self.guardia is None or self.guardia.confiable(self.ahora())

    def publicar_odom_unitree(self, m):
        """La pose del L1 segun Unitree: la posicion del cuerpo mas el brazo hasta el L1, con el rumbo de Unitree.
        09/11: no se manda mientras la guardia no le cree (FAST-LIO sigue con el lidar y al volver toma la base de nuevo)."""
        if not self.patas_confiables():
            return
        try:
            rumbo = float(m.imu_state.rpy[2])
            x, y, z = float(m.position[0]), float(m.position[1]), float(m.position[2])
        except (TypeError, IndexError, AttributeError, ValueError):
            return
        if not all(math.isfinite(c) for c in (rumbo, x, y, z)):
            return
        x, y = self.ancla_giro(m, x, y)
        o = self._Odom()
        o.header.stamp = self.get_clock().now().to_msg()
        o.header.frame_id = "odom_unitree"
        o.child_frame_id = "l1"
        o.pose.pose.position.x = x + self.brazo_slam * math.cos(rumbo)
        o.pose.pose.position.y = y + self.brazo_slam * math.sin(rumbo)
        o.pose.pose.position.z = z
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(rumbo / 2), math.cos(rumbo / 2)
        self.pub_odom_u.publish(o)

    def ancla_giro(self, m, x, y):
        """10/11: GIRO EN EL SITIO = el centro NO se mueve. Medido (21:06:17): en un giro de 126 grados Unitree dijo que el
        centro se movio 69 cm (patinan las patas) y FAST-LIO, que le cree a Unitree, lo corrio 129 cm: el mapa se corrio.
        Mientras gira en el sitio (|giro| > ancla_giro_wz y avance < ancla_giro_v) la posicion que va a FAST-LIO queda
        quieta en la del inicio del giro (solo cambia el rumbo); al terminar sigue desde ahi (lo patinado no se suma).
        ancla_giro:=false lo apaga."""
        if not getattr(self, "ancla_on", True):
            return x, y
        if not hasattr(self, "ancla_off"):
            self.ancla_off = (0.0, 0.0)
            self.ancla_pos = None
            try:
                self.ancla_on = bool(self.declare_parameter("ancla_giro", True).value)
                self.ancla_wz = float(self.declare_parameter("ancla_giro_wz", 0.4).value)
                self.ancla_v = float(self.declare_parameter("ancla_giro_v", 0.2).value)
            except Exception:  # noqa: BLE001
                self.ancla_on, self.ancla_wz, self.ancla_v = True, 0.4, 0.2
            if not self.ancla_on:
                return x, y
        try:
            wz = abs(float(m.yaw_speed))
            v = math.hypot(float(m.velocity[0]), float(m.velocity[1]))
        except (TypeError, IndexError, AttributeError, ValueError):
            return x + self.ancla_off[0], y + self.ancla_off[1]
        girando = wz > self.ancla_wz and v < self.ancla_v and es_giro_en_sitio(wz, v)
        xc, yc = x + self.ancla_off[0], y + self.ancla_off[1]
        if girando:
            if self.ancla_pos is None:
                self.ancla_pos = (xc, yc)
            return self.ancla_pos
        if self.ancla_pos is not None:      # termino el giro: lo patinado no cuenta
            self.ancla_off = (self.ancla_pos[0] - x, self.ancla_pos[1] - y)
            xc, yc = self.ancla_pos
            self.ancla_pos = None
        return xc, yc

    def publicar_velocidades(self, t, m):
        """La velocidad de las patas: una para el guardian y otra para FAST-LIO."""
        v = PT.vel_cuerpo(m.velocity, m.imu_state.quaternion)
        if v is None:
            return
        ahora = self.get_clock().now()
        hora = ahora.nanoseconds * 1e-9
        giro = float(m.yaw_speed)
        vx, vy = float(v[0]), float(v[1])
        if abs(giro) > 0.3 and math.hypot(vx, vy) < 0.15:
            self.t_sitio = hora  # esta girando en el sitio
        # para FAST-LIO. 10/11 noche (Korhan: "lo muevo en circulo y el SLAM lo deja girando en el sitio"): con 'avanza menos
        # de 0.25 m/s' caminar en un circulo lento tambien contaba. Ahora por el RADIO del giro (avance / giro): en el sitio
        # es < 0.25 m aunque las patas patinen; un circulo caminando es de 0.3 m o mas
        if es_giro_en_sitio(giro, math.hypot(vx, vy)):
            self.t_girando = hora
        girando = hora - self.t_girando < 0.25
        if girando != self.girando_prev or hora - self.t_pub_girando > 0.05:
            self.pub_girando.publish(Bool(data=girando))
            self.t_pub_girando = hora
            self.girando_prev = girando
        if self.giro is not None:
            self.giro.patas(hora, vx, vy, giro)
            try:
                self.giro.unitree(hora, float(m.position[0]), float(m.position[1]), float(m.imu_state.rpy[2]))
            except (TypeError, IndexError, AttributeError, ValueError):
                pass
        tal_cual = (vx, vy, giro)
        if self.escala is not None:
            self.escala.patas(hora, vx, vy, giro)  # la escala se mide con la velocidad tal cual
            if self.escala.confiable("x"):
                vx, vy, giro = self.escala.corregir(vx, vy, giro)

        # para el guardian (con la escala medida)
        out = TwistStamped()
        out.header.stamp = ahora.to_msg()
        out.header.frame_id = "imu_cuerpo"
        out.twist.linear.x, out.twist.linear.y, out.twist.linear.z = vx, vy, float(v[2])
        out.twist.angular.z = giro
        self.pub_vel.publish(out)

        # para FAST-LIO
        frenando = self.frenada is not None and self.frenada.activa(t)
        if frenando and self.aporte_slam:
            self.n_frenada_cortadas += 1
        if self.patas_siempre:
            vx, vy, giro = tal_cual
        modo_viejo_ok = self.aporte_slam and (self.escala.confiable("y") or abs(float(v[1])) < 0.08 or self.en_sitio)
        if not frenando and (self.patas_siempre or modo_viejo_ok) and self.patas_confiables():
            # FAST-LIO mide la velocidad del L1, que esta 'brazo_slam' adelante: al girar se mueve de costado
            s = TwistStamped()
            s.header = out.header
            s.twist.linear.x, s.twist.linear.y, s.twist.linear.z = vx, vy + self.brazo_slam * giro, float(v[2])
            s.twist.angular.z = giro
            self.pub_vel_slam.publish(s)
        self.vel_ult = (vx, vy, float(v[2]))

    # ---- autocalibracion

    def cb_odom(self, m):
        """La pose del SLAM, para medir la escala de las patas y revisar los giros."""
        hora = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        o = m.pose.pose.orientation
        rumbo = float(np.arctan2(2.0 * (o.w * o.z + o.x * o.y), 1.0 - 2.0 * (o.y * o.y + o.z * o.z)))
        p = m.pose.pose.position
        self.escala.slam(hora, float(p.x), float(p.y), rumbo)
        if self.giro is not None:
            self.giro.slam(hora, float(p.x), float(p.y), rumbo)

    def cb_fastlio(self, m):
        """Cuantos puntos encajan en FAST-LIO (para saber si el SLAM es confiable ahora)."""
        try:
            info = json.loads(m.data)
        except ValueError:
            return
        if "efectivos" in info:
            self.efectivos = info["efectivos"]
            self.escala.calidad(self.hora_ros(), float(info["efectivos"]))

    def paso_autocalib(self):
        """Cada 0.2 s: mide la escala, decide si las patas van a FAST-LIO, revisa los giros, corrige el atraso
        y guarda."""
        t = self.hora_ros()
        e = self.escala
        muestras_antes = e.muestras
        e.paso(t)
        if e.muestras != muestras_antes:
            self.cambio_sin_guardar = True

        # modo viejo: las patas van solo si la escala es confiable y coinciden con el SLAM
        if not e.confiable("x"):
            self.aporte_slam = False
        else:
            vel_slam = e._vel_slam(t - 0.55, t - 0.15)
            recientes = [v for v in e.vels if t - 0.55 <= v[0] <= t - 0.15]
            if vel_slam is None or len(recientes) < 3:
                self.aporte_slam = True  # no hay SLAM nuevo: justo ahi sirven las patas
            else:
                patas = np.mean(np.array(recientes)[:, 1:], 0)
                kx, ky, _ = e.corregir(patas[0], patas[1], 0.0)
                antes = self.aporte_slam
                # girando en el sitio las patas mandan, aunque no coincidan (ahi es justo donde el SLAM se corre)
                estaba_en_sitio = self.en_sitio
                girando = abs(float(patas[2])) > 0.3 and math.hypot(patas[0], patas[1]) < 0.15
                self.en_sitio = self.patas_al_girar and girando
                if self.en_sitio:
                    if not e.acuerdo(t, (vel_slam[0], vel_slam[1]), (kx, ky)):
                        self.n_giro_protegido += 1
                    self.aporte_slam = True
                else:
                    if estaba_en_sitio:
                        e.desacuerdo_desde = None  # termino el giro: se vuelve a mirar desde cero
                    self.aporte_slam = e.acuerdo(t, (vel_slam[0], vel_slam[1]), (kx, ky))
                if antes and not self.aporte_slam and not self.patas_siempre:
                    self.get_logger().warn("las patas no coinciden con el SLAM (resbala? lo empujaron?): FAST-LIO deja de "
                                           "usarlas hasta que vuelvan a coincidir", throttle_duration_sec=10.0)
        if self.patas_siempre:
            self.aporte_slam = True  # lo de arriba queda solo para el diagnostico

        # cada giro en el sitio deja una linea en el log (GIRO EN EL SITIO ...)
        if self.giro is not None:
            self.giro.aporte(t, self.aporte_slam)
            resumen = self.giro.paso(t, (self.cruce.resultado or {}).get("escala_giro"))
            if resumen is not None:
                self.get_logger().warn(resumen["texto"])

        # el atraso de la IMU del cuerpo va hacia el objetivo de a 5 ms por segundo
        dt = 0.2 if self.t_atraso is None else min(max(t - self.t_atraso, 0.0), 1.0)
        self.t_atraso = t
        falta = self.obj_atraso - self.corr_atraso
        if abs(falta) > 1e-6:
            self.corr_atraso += max(-0.005 * dt, min(0.005 * dt, falta))
            if abs(self.obj_atraso - self.corr_atraso) < 1e-4:
                self.corr_atraso = self.obj_atraso
                self.cruce.a, self.cruce.b = [], []  # la proxima medida, ya con los sellos corregidos

        # guardar cada 30 s si hubo algo nuevo y confiable
        hay_algo = any(e.n[eje] >= e.n_conf[eje] for eje in e.EJES) or self.consenso.n_buenas > 0
        if self.cambio_sin_guardar and (self.t_guardado is None or t - self.t_guardado > 30.0) and hay_algo:
            self.guardar_autocalib(t)

    def guardar_autocalib(self, t):
        e = self.escala
        datos = {}
        lo_de_antes = AC.leer(self.ruta_ac) or {}
        for eje in e.EJES:
            if e.n[eje] >= e.n_conf[eje]:
                datos["escala_" + eje] = e.k[eje]
                datos["escala_%s_rms" % eje] = e.rms(eje) or 0.0
            elif ("escala_" + eje) in lo_de_antes:
                datos["escala_" + eje] = lo_de_antes["escala_" + eje]
            else:
                datos["escala_" + eje] = 1.0
        datos["atraso_cuerpo_s"] = self.obj_atraso
        datos["fecha"] = time.strftime("%Y-%m-%d_%H:%M:%S")
        try:
            AC.guardar(self.ruta_ac, datos, "go2_patas: autocalibracion en vivo. Se carga al lanzar. Borrar = de cero\n"
                                            "escala_*: velocidad de verdad = escala x la de Unitree (x adelante, y de lado, w giro)")
            self.t_guardado = t
            self.cambio_sin_guardar = False
        except OSError as ex:
            self.get_logger().error("no pude guardar %s: %s" % (self.ruta_ac, ex), throttle_duration_sec=60.0)

    def autocalib_imu(self, medida):
        """Cada 10 s, con la comparacion de las dos IMU: la rotacion se la manda a go2_sensores y el atraso se
        corrige aca."""
        R, atraso = self.consenso.medida(medida)
        if R is not None:
            self.n_imu_corr += 1
            self.pub_ac_imu.publish(String(data=json.dumps({"R": [float(v) for v in R.ravel()], "n": self.n_imu_corr})))
            self.cruce.a, self.cruce.b = [], []  # la proxima medida, con la IMU del L1 ya corregida
            self.cambio_sin_guardar = True
        if atraso is not None and medida is not None and medida.get("correlacion", 0) > 0.9 and abs(atraso) > 0.002:
            nuevo = self.obj_atraso + max(-0.03, min(0.03, 0.7 * atraso))
            self.obj_atraso = max(-self.atraso_max, min(self.atraso_max, nuevo))
            self.cambio_sin_guardar = True

    def estado_autocalib(self):
        if self.escala is None:
            return
        cruce = self.cruce.resultado or {}
        info = {"escala": self.escala.estado(), "aporte_slam": self.aporte_slam, "efectivos": self.efectivos,
                "descartadas": self.escala.descartadas, "ventanas": self.escala.muestras,
                "giro_en_sitio_sin_corte": self.n_giro_protegido,
                "cargada": self.escala.cargada,
                "imu": {"motivo": self.consenso.motivo, "buenas": self.consenso.n_buenas, "malas": self.consenso.n_malas,
                        "correcciones": self.n_imu_corr, "rot_grados": cruce.get("rot_grados"),
                        "excitacion": cruce.get("excitacion"), "correlacion": cruce.get("correlacion"),
                        "atraso_ms": cruce.get("atraso_ms")},
                "atraso_cuerpo_ms": round(1000 * self.corr_atraso, 1),
                "atraso_objetivo_ms": round(1000 * self.obj_atraso, 1),
                "giro_sitio": None if self.giro is None or self.giro.ultimo is None else
                {k: v for k, v in self.giro.ultimo.items() if k != "texto"},
                "guardado_hace_s": None if self.t_guardado is None else round(self.hora_ros() - self.t_guardado, 0),
                "archivo": self.ruta_ac}
        self.pub_ac_est.publish(String(data=json.dumps(info)))

    # ---- ordenes del guardian

    def cb_orden(self, m):
        api = m.header.identity.api_id
        if api in APIS_QUE_PARAN:
            if self.frenada is not None:
                self.frenada.parar(self.ahora())
            return
        if api != API_MOVE:
            return
        try:
            orden = json.loads(m.parameter)
            vx, vy, wz = float(orden.get("x", 0)), float(orden.get("y", 0)), float(orden.get("z", 0))
            self.q.orden(self.ahora(), vx, vy, wz)
            if self.frenada is not None:
                self.frenada.orden(self.ahora(), vx, vy, wz)
        except (ValueError, TypeError, AttributeError):
            pass

    # ---- lo que se publica

    def publicar_banderas(self):
        """Publica quieto y mapa_ok."""
        t = self.ahora()
        if self.q.g_lp is None:
            return
        self.q.evaluar(t)
        quieto, mapa_ok = bool(self.q.quieto), bool(self.golpe.ok(t))
        motivo = self.golpe.motivo
        if self.guardia is not None:
            if not mapa_ok:
                self.guardia.golpe(t)
                self.revisar_guardia(t)
            elif not self.guardia.mapa_ok(t):
                mapa_ok, motivo = False, "guardia de odometria: %s" % self.guardia.motivo
        if mapa_ok and self.mapa_pausado_por_giro():
            mapa_ok, motivo = False, "girando en el sitio"
        self.pub_quieto.publish(Bool(data=quieto))
        self.pub_ok.publish(Bool(data=mapa_ok))
        if self.ok_prev is not None and mapa_ok != self.ok_prev and not mapa_ok and motivo != "girando en el sitio":
            self.get_logger().warn("MAPA en pausa: %s (esas nubes no se agregan al mapa)" % motivo)
        self.quieto_prev, self.ok_prev = quieto, mapa_ok

    def mapa_pausado_por_giro(self):
        """True si mapa_al_girar esta apagado y esta girando en el sitio (o paro hace menos de 0.6 s)."""
        return not self.mapa_al_girar and self.hora_ros() - self.t_sitio < 0.6

    def estado(self):
        """Cada segundo: el estado para 'go2v2 estado', y cada 10 s la comparacion de las dos IMU."""
        info = dict(self.est)
        info.update({"quieto": self.q.quieto, "motivo": self.q.motivo, "mapa_ok": self.golpe.ok(self.ahora()),
                     "golpe": self.golpe.motivo, "hora": getattr(self, "fuente_hora", None),
                     "tick_valido": self.reloj.valido(), "pies_parado": self.q.base_pies,
                     "vel_cuerpo": None if self.vel_ult is None else [round(float(c), 3) for c in self.vel_ult],
                     "frenadas": None if self.frenada is None else {
                         "n": self.frenada.n, "ahora": self.frenada.activa(self.ahora()),
                         "ultima": self.frenada.motivo, "vel_cortadas": self.n_frenada_cortadas}})
        if self.guardia is not None:
            info["guardia_odom"] = {"patas_a_fastlio": self.guardia.confiable(self.ahora()), "motivo": self.guardia.motivo,
                                    "cortes": dict(self.guardia.n)}
        if self.ahora() - self.t_cruce > 10.0:
            self.t_cruce = self.ahora()
            try:
                medida = self.cruce.calcular(self.hora_ros())
            except (ValueError, np.linalg.LinAlgError):
                medida = None
            if self.autocalib and abs(self.obj_atraso - self.corr_atraso) < 1e-4:
                self.autocalib_imu(medida)
            if medida is not None:
                # la IMU del L1 ya viene girada al cuerpo, asi que la rotacion tiene que dar casi cero
                if medida["correlacion"] > 0.9 and medida["rot_grados"] > 8.0:
                    self.get_logger().warn("la IMU del L1 (ya girada al cuerpo) NO coincide con la del cuerpo: %.0f "
                                           "grados (eje %s). FAST-LIO la usa (imu:=l1): mandale esto a Claude"
                                           % (medida["rot_grados"], medida["eje"]), throttle_duration_sec=60.0)
                else:
                    self.get_logger().info("IMU del L1 contra la del cuerpo: atraso %.0f ms, rotacion %.0f grados (eje "
                                           "%s), el L1 mide el giro %+.1f %%" % (
                                               medida["atraso_ms"], medida["rot_grados"], medida["eje"],
                                               100 * (1.0 / medida.get("escala_giro", 1.0) - 1.0)),
                                           throttle_duration_sec=60.0)
        info["imu_l1_vs_cuerpo"] = None if self.cruce.resultado is None else \
            {k: v for k, v in self.cruce.resultado.items() if k != "R"}
        self.estado_autocalib()
        if info["lowstate"] == 0 and info["lf_lowstate"] == 0:
            self.get_logger().warn("no llega /lowstate: sin IMU del cuerpo FAST-LIO no arranca (cable? DDS?)",
                                   throttle_duration_sec=10.0)
        elif info["hora"] == "llegada":
            self.get_logger().warn("el 'tick' de /lowstate no sirve: la IMU del cuerpo va con la hora de llegada "
                                   "(un poco de temblor)", throttle_duration_sec=60.0)
        self.pub_est.publish(String(data=json.dumps(info)))
        for k in ("lowstate", "lf_lowstate", "malos", "imu_pub", "repetidos", "sport"):
            self.est[k] = 0


def main():
    rclpy.init()
    nodo = NodoPatas()
    try:
        rclpy.spin(nodo)
    except KeyboardInterrupt:
        pass
    finally:
        nodo.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
