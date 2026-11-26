"""go2_patas: la IMU del cuerpo y las patas del Go2 para el SLAM (logica en patas.py, probada sin ROS).

Entradas:  /lowstate (unitree_go/LowState, 500 Hz; /lf/lowstate de respaldo): IMU del cuerpo, tick del MCU, pies
           /sportmodestate (y /lf/sportmodestate): velocidad y giro segun las patas de Unitree, fuerza de los pies
           /api/sport/request: las ordenes que le manda el guardian (Move distinto de cero = no esta quieto)
           /utlidar/transformed_raw_imu: la IMU del L1 (solo para el diagnostico de atraso y rotacion)
Salidas:   /go2/imu_cuerpo (sensor_msgs/Imu, 500 Hz, en la linea de tiempo de la nube): la IMU REAL para FAST-LIO
           /go2/quieto (std_msgs/Bool): las patas dicen que el perro esta quieto -> FAST-LIO pone la velocidad en 0
           /go2/mapa_ok (std_msgs/Bool): False durante un golpe / caida / levantado -> esas nubes no van al mapa
           /go2/vel_patas (geometry_msgs/TwistStamped, ~50 Hz): 30/10 noche, la velocidad segun las patas de Unitree en los
               EJES DEL CUERPO (04/11: /sportmodestate YA la da en el cuerpo; antes se la giraba con el rumbo: MAL). FAST-LIO la usa caminando y girando:
               en un pasillo el lidar no ve el avance a lo largo (pruebas/sim_giro_fastlio.py --mundo pasillo)
           /go2/patas_estado (JSON 1 Hz)
31/10 AUTOCALIBRACION EN VIVO (autocalib.py; ver alli):
           /state_estimation + /go2/fastlio_estado -> ESCALA DE LAS PATAS contra el SLAM (adelante, de lado, giro).
           /go2/vel_patas sale ya con la escala medida (la usa el guardian); /go2/vel_patas_slam (la que lee FAST-LIO)
               sale SOLO con la escala confiable y si patas y SLAM coinciden (si resbala o lo empujan, se corta)
           IMU del L1 contra la del cuerpo cada 10 s -> /go2/autocalib_imu (JSON: rotacion a corregir; la aplica
               go2_sensores) y el ATRASO de la IMU del cuerpo (se corrige aca, en sus sellos)
           /go2/autocalib_estado (JSON 1 Hz: lo muestra 'go2v2 autocalib'); guarda ~/.go2_v2/autocalib.yaml
"""
import json
import math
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
except ImportError:          # (un modulo nuevo sin 'go2v2 instalar': sigue sin autocalibracion)
    AC = None


class NodoPatas(Node):
    def __init__(self):
        super().__init__("go2_patas")
        P = self.declare_parameter
        self.publicar_imu = bool(P("publicar_imu", True).value)
        self.q = PT.Quietud(giro_max=float(P("quieto_giro", 0.08).value),
                            acel_max=float(P("quieto_acel", 0.6).value),
                            vel_max=float(P("quieto_vel", 0.05).value),
                            quieto_s=float(P("quieto_s", 0.3).value))
        # 31/10: solo CAIDAS / golpes fuertes. Con 5 m/s2 saltaba caminando ('MAPA en pausa: golpe (5.0 m/s2)' cada 1-2 s
        # con el control) y FAST-LIO dejaba de agregar al mapa justo cuando entraba a lugares nuevos -> encajaba contra un
        # mapa que no tenia esa parte y se perdia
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
        self.vel_ult = None                  # (vx, vy, vz) en el cuerpo: para el estado
        self.est = {"lowstate": 0, "lf_lowstate": 0, "malos": 0, "imu_pub": 0, "repetidos": 0, "sport": 0}
        self.t_low = -1e9                    # ultimo /lowstate (el rapido): si llega, /lf/lowstate no se usa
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
            for top in ("/sportmodestate", "/lf/sportmodestate"):
                self.create_subscription(SportModeState, top, self.cb_sport, corta)
        except ImportError:
            self.get_logger().warn("sin SportModeState: 'quieto' sale solo de la IMU del cuerpo y de las ordenes")
        try:
            from unitree_api.msg import Request
            self.create_subscription(Request, "/api/sport/request", self.cb_orden, 20)
        except ImportError:
            pass
        self.create_subscription(Imu, "/utlidar/transformed_raw_imu", self.cb_l1, rapida)
        # 31/10: AUTOCALIBRACION EN VIVO
        import os
        self.autocalib = bool(P("autocalib", True).value) and AC is not None
        self.ruta_ac = os.path.expanduser(str(P("autocalib_archivo", "~/.go2_v2/autocalib.yaml").value))
        self.atraso_max = float(P("atraso_max_s", 0.25).value)
        # m delante del centro del cuerpo de la IMU que usa FAST-LIO (imu:=l1 -> el L1, 0.3; imu:=cuerpo -> ~0)
        self.brazo_slam = float(P("brazo_slam", 0.3).value)
        # 01/11 tarde (5): GIRANDO EN EL SITIO las patas NO se cortan por 'no coinciden con el SLAM' (ver paso_autocalib)
        self.patas_al_girar = bool(P("patas_al_girar", True).value)
        # 04/11: al FRENAR o dejar de girar (segun la ORDEN) la velocidad de las patas no va a FAST-LIO 'frenada_s' s: llega
        # tarde y la pose seguia de largo (patas.Frenada). frenada:=false = como antes
        self.frenada = PT.Frenada(caida=float(P("frenada_caida", 0.12).value),
                                  caida_giro=float(P("frenada_caida_giro", 0.2).value),
                                  sostener_s=float(P("frenada_s", 0.6).value)) if bool(P("frenada", False).value) else None
        self.n_frenada_cortadas = 0
        # 04/11 noche: PATAS SIEMPRE. Medido (go2_20261104_210856): la velocidad de Unitree en el cuerpo = 1.02 x la
        # cinematica de los pies apoyados, sin atraso, sin resbalar. Antes solo iba a FAST-LIO con la escala aprendida contra
        # el SLAM y mientras 'coincidia' con el SLAM: justo cuando el SLAM se corria (giros) se cortaba, y la escala salia de
        # un SLAM malo (giro 1.07). Ahora va SIEMPRE, CRUDA (escala 1). El golpe la sigue cortando (FAST-LIO: /go2/mapa_ok).
        # patas_siempre:=false = como antes (autocalibrada y con el corte por desacuerdo)
        self.patas_siempre = bool(P("patas_siempre", True).value)
        # 01/11 noche: mapa_al_girar:=false -> girando EN EL SITIO las nubes NO se agregan al mapa (/go2/mapa_ok falso):
        # FAST-LIO sigue ubicandose contra el mapa de antes del giro (que no se ensucia) y se corrige solo al terminar
        self.mapa_al_girar = bool(P("mapa_al_girar", True).value)
        self.t_sitio = -1e9
        self.en_sitio = False
        self.n_giro_protegido = 0
        self.corr_atraso = 0.0               # s que se le suman a los sellos de la IMU del cuerpo (corregido)
        self.obj_atraso = 0.0                # hacia donde va (despacio: 5 ms/s, para no cortar la IMU de FAST-LIO)
        self.t_atraso = None
        self.escala = None
        self.consenso = None
        self.pub_vel_slam = self.create_publisher(TwistStamped, "/go2/vel_patas_slam", 50)
        # 05/11: ODOMETRIA DE UNITREE para FAST-LIO (go2.odom_unitree): la pose del L1 segun Unitree (posicion del cuerpo
        # de /sportmodestate + brazo_slam adelante con su rumbo), con la hora de llegada. FAST-LIO usa sus INCREMENTOS
        # entre barridos como base del movimiento y el lidar corrige despacio (como la app de Unitree)
        from nav_msgs.msg import Odometry as _Odom
        self._Odom = _Odom
        self.pub_odom_u = self.create_publisher(_Odom, "/go2/odom_unitree", 50)
        # 05/11: /go2/congelar (Bool): el perro esta ECHADO / sentado o se esta levantando (altura del cuerpo de Unitree baja)
        # -> FAST-LIO congela la pose (el L1 en la cabeza baja e inclina y el encaje se iba 1.3 m y 69 grados). Se suelta
        # con el cuerpo arriba de 'altura_de_pie' m durante 'de_pie_s' s
        self.altura_echado = float(P("altura_echado", 0.22).value)
        self.altura_de_pie = float(P("altura_de_pie", 0.27).value)
        self.de_pie_s = float(P("de_pie_s", 1.5).value)
        self.congelado = False
        self.t_alto = None
        self.t_pub_congelar = -1e9
        self.pub_congelar = self.create_publisher(Bool, "/go2/congelar", 10)
        self.pub_ac_imu = self.create_publisher(String, "/go2/autocalib_imu", 5)
        self.pub_ac_est = self.create_publisher(String, "/go2/autocalib_estado", 5)
        self.aporte_slam = False
        self.n_imu_corr = 0
        self.t_guardado = None
        self.cambio_sin_guardar = False
        self.efectivos = None
        self.giro = None                     # 01/11 tarde (5): diagnostico de cada giro en el sitio (autocalib.GiroSitio)
        # 01/11 noche: 'autocalib_leer' = de donde se LEE la calibracion al arrancar (solo lectura). El reproceso arranca con la
        # del perro (sin esto, en una grabacion solo girando las patas nunca llegaban a FAST-LIO) y guarda en su carpeta
        self.ruta_leer = os.path.expanduser(str(P("autocalib_leer", "").value)) or self.ruta_ac
        if self.autocalib:
            g = AC.leer(self.ruta_leer) or {}
            k0 = None
            if all(("escala_" + e) in g for e in "xyw"):
                k0 = {e: float(g["escala_" + e]) for e in "xyw"}
                if not all(0.4 <= v <= 3.0 for v in k0.values()):
                    k0 = None
            self.escala = AC.EscalaPatas(sensor_x=float(P("sensorOffsetX", 0.3).value), k0=k0)
            self.consenso = AC.ConsensoIMU()
            if hasattr(AC, "GiroSitio"):
                self.giro = AC.GiroSitio(sensor_x=self.escala.sx)
            a0 = g.get("atraso_cuerpo_s")
            if isinstance(a0, float) and abs(a0) <= self.atraso_max:
                self.corr_atraso = self.obj_atraso = a0
            self.get_logger().info("autocalibracion: %s" % (
                ("cargada de %s: escala patas adelante %.2f, lado %.2f, giro %.2f; atraso IMU cuerpo %.0f ms"
                 % (self.ruta_leer, k0["x"], k0["y"], k0["w"], 1000 * self.corr_atraso)) if k0 else
                "de cero (camina recto, de lado y gira: 'go2v2 autocalib' muestra como va)"))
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

    # ------------------------------------------------------------------ IMU del cuerpo
    def cb_low(self, datos, lf):
        llegada_mono = self.ahora()
        if lf and llegada_mono - self.t_low < 0.5:
            return                                        # llega el rapido: el lento no se usa
        if not lf:
            self.t_low = llegada_mono
        self.est["lf_lowstate" if lf else "lowstate"] += 1
        d = PT.leer_lowstate(bytes(datos) if not isinstance(datos, (bytes, bytearray)) else datos)
        if d is None:
            self.est["malos"] += 1
            return
        if d["tick"] is not None and d["tick"] == self.ult_tick:
            self.est["repetidos"] += 1
            return
        self.ult_tick = d["tick"]
        llegada = self.get_clock().now().nanoseconds * 1e-9
        sello = None if d["tick"] is None else self.reloj.hora(llegada, d["tick"])
        fuente = "tick"
        if sello is None:
            sello = self.reloj_llegada.hora(llegada)
            fuente = "llegada"
        # 31/10: el atraso medido de la IMU del cuerpo respecto del L1 (autocalibracion), corregido de a poco
        sello += self.corr_atraso
        if sello <= self.ult_sello:
            sello = self.ult_sello + 1e-5                 # nunca para atras (FAST-LIO borra su cola si pasa)
        self.ult_sello = sello
        self.fuente_hora = fuente
        g, a = d["giro"], d["acel"]
        t = llegada_mono
        self.q.imu(t, g, a)
        self.golpe.imu(t, g, a, d["rpy"])
        self.cruce.cuerpo(sello, g)
        if self.publicar_imu:
            m = Imu()
            m.header.stamp.sec, m.header.stamp.nanosec = int(sello), int((sello % 1.0) * 1e9)
            m.header.frame_id = "imu_cuerpo"
            m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = (float(v) for v in g)
            m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = (float(v) for v in a)
            m.orientation.w = 1.0
            m.orientation_covariance[0] = -1.0            # sin orientacion (FAST-LIO no la usa)
            self.pub_imu.publish(m)
            self.est["imu_pub"] += 1
        q = self.q.quieto
        ok = self.golpe.ok(t)
        if q != self.quieto_prev or ok != self.ok_prev:   # el cambio sale YA (no espera el timer)
            self.publicar_banderas()

    def cb_l1(self, m):
        st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        self.cruce.l1(st, (m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z))

    def cb_sport(self, m):
        t = self.ahora()
        if t - self.ult_sport < 0.015:
            return
        self.ult_sport = t
        self.est["sport"] += 1
        self.q.deporte(t, m.velocity, m.yaw_speed, m.foot_force)
        try:
            h = float(m.body_height)
            if math.isfinite(h) and h > 0.0:
                antes = self.congelado
                if h < self.altura_echado:
                    self.congelado, self.t_alto = True, None
                elif self.congelado:
                    if h > self.altura_de_pie:
                        self.t_alto = t if self.t_alto is None else self.t_alto
                        if t - self.t_alto >= self.de_pie_s:
                            self.congelado = False
                    else:
                        self.t_alto = None
                if self.congelado != antes or t - self.t_pub_congelar > 0.1:
                    self.pub_congelar.publish(Bool(data=self.congelado))
                    self.t_pub_congelar = t
                if self.congelado != antes:
                    self.get_logger().info("altura del cuerpo %.2f m: %s" % (
                        h, "ECHADO -> pose del SLAM congelada" if self.congelado else "de pie -> pose del SLAM libre"))
        except (TypeError, AttributeError, ValueError):
            pass
        try:
            yaw = float(m.imu_state.rpy[2])
            px, py, pz = float(m.position[0]), float(m.position[1]), float(m.position[2])
            if all(math.isfinite(c) for c in (yaw, px, py, pz)):
                o = self._Odom()
                o.header.stamp = self.get_clock().now().to_msg()
                o.header.frame_id = "odom_unitree"
                o.child_frame_id = "l1"
                o.pose.pose.position.x = px + self.brazo_slam * math.cos(yaw)
                o.pose.pose.position.y = py + self.brazo_slam * math.sin(yaw)
                o.pose.pose.position.z = pz
                o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
                self.pub_odom_u.publish(o)
        except (TypeError, IndexError, AttributeError, ValueError):
            pass
        if self.publicar_vel:
            v = PT.vel_cuerpo(m.velocity, m.imu_state.quaternion)
            if v is not None:
                ahora = self.get_clock().now()
                wz = float(m.yaw_speed)
                vx, vy = float(v[0]), float(v[1])
                # girando en el sitio segun las patas (centro del cuerpo casi quieto): ver mapa_al_girar
                if abs(wz) > 0.3 and math.hypot(vx, vy) < 0.15:
                    self.t_sitio = ahora.nanoseconds * 1e-9
                if self.giro is not None:
                    tg = ahora.nanoseconds * 1e-9
                    self.giro.patas(tg, vx, vy, wz)
                    try:
                        self.giro.unitree(tg, float(m.position[0]), float(m.position[1]), float(m.imu_state.rpy[2]))
                    except (TypeError, IndexError, AttributeError, ValueError):
                        pass
                cruda = (vx, vy, wz)
                if self.escala is not None:
                    self.escala.patas(ahora.nanoseconds * 1e-9, vx, vy, wz)      # CRUDA (la escala se mide con esta)
                    if self.escala.confiable("x"):
                        vx, vy, wz = self.escala.corregir(vx, vy, wz)
                out = TwistStamped()
                out.header.stamp = ahora.to_msg()   # hora de llegada (linea de tiempo de la nube)
                out.header.frame_id = "imu_cuerpo"
                out.twist.linear.x, out.twist.linear.y, out.twist.linear.z = vx, vy, float(v[2])
                out.twist.angular.z = wz
                self.pub_vel.publish(out)
                # 31/10: a FAST-LIO solo calibrada y si coincide con el SLAM (si resbala, lo empujan o lo levantan: no)
                # (de lado: solo con su escala medida, o si casi no va de lado)
                frenando = self.frenada is not None and self.frenada.activa(t)
                if frenando and self.aporte_slam:
                    self.n_frenada_cortadas += 1
                if self.patas_siempre:
                    vx, vy, wz = cruda                   # 04/11 noche: cruda (escala 1, medida) y siempre
                if (self.patas_siempre and not frenando) or \
                        (self.aporte_slam and not frenando and (self.escala.confiable("y") or abs(float(v[1])) < 0.08
                                                                or self.en_sitio)):
                    # FAST-LIO estima la velocidad de SU IMU: con imu:=l1 esta 'brazo_slam' m delante del centro y al
                    # girar se mueve de costado brazo x giro (las patas dan la del centro)
                    s = TwistStamped()
                    s.header = out.header
                    s.twist.linear.x, s.twist.linear.y, s.twist.linear.z = vx, vy + self.brazo_slam * wz, float(v[2])
                    s.twist.angular.z = wz
                    self.pub_vel_slam.publish(s)
                self.vel_ult = (vx, vy, float(v[2]))

    # ------------------------------------------------------------------ autocalibracion (31/10)
    def cb_odom(self, m):
        st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        o = m.pose.pose.orientation
        yaw = float(np.arctan2(2.0 * (o.w * o.z + o.x * o.y), 1.0 - 2.0 * (o.y * o.y + o.z * o.z)))
        p = m.pose.pose.position
        self.escala.slam(st, float(p.x), float(p.y), yaw)
        if self.giro is not None:
            self.giro.slam(st, float(p.x), float(p.y), yaw)

    def cb_fastlio(self, m):
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        if "efectivos" in d:
            self.efectivos = d["efectivos"]
            self.escala.calidad(self.get_clock().now().nanoseconds * 1e-9, float(d["efectivos"]))

    def paso_autocalib(self):
        t = self.get_clock().now().nanoseconds * 1e-9
        e = self.escala
        n_antes = e.muestras
        e.paso(t)
        if e.muestras != n_antes:
            self.cambio_sin_guardar = True
        # aporte al SLAM: escala confiable y las patas (corregidas) coinciden con el SLAM ahora
        if not e.confiable("x"):
            self.aporte_slam = False
        else:
            vs = e._vel_slam(t - 0.55, t - 0.15)
            V = [v for v in e.vels if t - 0.55 <= v[0] <= t - 0.15]
            if vs is None or len(V) < 3:
                self.aporte_slam = True          # sin SLAM nuevo (un hueco): justo ahi sirven las patas
            else:
                vp = np.mean(np.array(V)[:, 1:], 0)
                kx, ky, _ = e.corregir(vp[0], vp[1], 0.0)
                antes = self.aporte_slam
                # 01/11 tarde (5): GIRANDO EN EL SITIO (las patas: casi sin trasladarse) las patas mandan. Para eso existen
                # en FAST-LIO (30/10: con poca pared a la vista el lidar no ve que el centro no se mueve y el giro inventa
                # traslacion). El corte de abajo (31/10, para resbalones caminando) las sacaba justo ahi: el SLAM empezaba a
                # correrse, dejaba de coincidir con las patas y se quedaba sin lo unico que lo sostenia ('las patas no
                # coinciden con el SLAM' en cada giro). Un empujon igual las corta (/go2/mapa_ok, el golpe).
                era_sitio = self.en_sitio
                girando = abs(float(vp[2])) > 0.3 and math.hypot(vp[0], vp[1]) < 0.15
                self.en_sitio = self.patas_al_girar and girando
                if self.en_sitio:
                    if not e.acuerdo(t, (vs[0], vs[1]), (kx, ky)):
                        self.n_giro_protegido += 1          # aca antes se cortaban
                    self.aporte_slam = True
                else:
                    if era_sitio:
                        e.desacuerdo_desde = None           # termino el giro: se vuelve a mirar desde cero
                    self.aporte_slam = e.acuerdo(t, (vs[0], vs[1]), (kx, ky))
                if antes and not self.aporte_slam and not self.patas_siempre:
                    self.get_logger().warn("las patas no coinciden con el SLAM (resbala? lo empujaron?): FAST-LIO deja de "
                                           "usarlas hasta que vuelvan a coincidir", throttle_duration_sec=10.0)
        if self.patas_siempre:
            self.aporte_slam = True                 # (lo de arriba queda solo para el diagnostico)
        # 01/11 tarde (5): cada giro en el sitio deja una linea con lo que hizo el SLAM contra las patas y la IMU del cuerpo
        if self.giro is not None:
            self.giro.aporte(t, self.aporte_slam)
            rg = self.giro.paso(t, (self.cruce.resultado or {}).get("escala_giro"))
            if rg is not None:
                self.get_logger().warn(rg["texto"])
        # atraso de la IMU del cuerpo: hacia el objetivo a 5 ms/s
        dt = 0.2 if self.t_atraso is None else min(max(t - self.t_atraso, 0.0), 1.0)
        self.t_atraso = t
        d = self.obj_atraso - self.corr_atraso
        if abs(d) > 1e-6:
            self.corr_atraso += max(-0.005 * dt, min(0.005 * dt, d))
            if abs(self.obj_atraso - self.corr_atraso) < 1e-4:
                self.corr_atraso = self.obj_atraso
                self.cruce.a, self.cruce.b = [], []     # la medida siguiente, con los sellos ya corregidos
        # guardar cada 30 s si hubo algo nuevo y confiable
        if self.cambio_sin_guardar and (self.t_guardado is None or t - self.t_guardado > 30.0) and \
                (any(e.n[k] >= e.n_conf[k] for k in e.EJES) or self.consenso.n_buenas > 0):
            self.guardar_autocalib(t)

    def guardar_autocalib(self, t):
        e = self.escala
        d = {}
        viejo = AC.leer(self.ruta_ac) or {}
        for k in e.EJES:
            if e.n[k] >= e.n_conf[k]:
                d["escala_" + k] = e.k[k]
                d["escala_%s_rms" % k] = e.rms(k) or 0.0
            elif ("escala_" + k) in viejo:
                d["escala_" + k] = viejo["escala_" + k]
            else:
                d["escala_" + k] = 1.0
        d["atraso_cuerpo_s"] = self.obj_atraso
        d["fecha"] = time.strftime("%Y-%m-%d_%H:%M:%S")
        try:
            AC.guardar(self.ruta_ac, d, "go2_patas: autocalibracion en vivo (31/10). Se carga al lanzar. Borrar = de cero\n"
                                        "escala_*: velocidad de verdad = escala x la de Unitree (x adelante, y de lado, w giro)")
            self.t_guardado = t
            self.cambio_sin_guardar = False
        except OSError as ex:
            self.get_logger().error("no pude guardar %s: %s" % (self.ruta_ac, ex), throttle_duration_sec=60.0)

    def autocalib_imu(self, r):
        """La medida de CruceIMU (cada 10 s): rotacion -> go2_sensores; atraso -> los sellos de la IMU del cuerpo."""
        R, atraso = self.consenso.medida(r)
        if R is not None:
            self.n_imu_corr += 1
            self.pub_ac_imu.publish(String(data=json.dumps({"R": [float(v) for v in R.ravel()], "n": self.n_imu_corr})))
            self.cruce.a, self.cruce.b = [], []         # la proxima medida, con la IMU del L1 ya corregida
            self.cambio_sin_guardar = True
        if atraso is not None and r is not None and r.get("correlacion", 0) > 0.9 and abs(atraso) > 0.002:
            obj = self.obj_atraso + max(-0.03, min(0.03, 0.7 * atraso))
            self.obj_atraso = max(-self.atraso_max, min(self.atraso_max, obj))
            self.cambio_sin_guardar = True

    def estado_autocalib(self):
        if self.escala is None:
            return
        r = self.cruce.resultado or {}
        d = {"escala": self.escala.estado(), "aporte_slam": self.aporte_slam, "efectivos": self.efectivos,
             "descartadas": self.escala.descartadas, "ventanas": self.escala.muestras,
             "giro_en_sitio_sin_corte": self.n_giro_protegido,
             "cargada": self.escala.cargada,
             "imu": {"motivo": self.consenso.motivo, "buenas": self.consenso.n_buenas, "malas": self.consenso.n_malas,
                     "correcciones": self.n_imu_corr, "rot_grados": r.get("rot_grados"),
                     "excitacion": r.get("excitacion"), "correlacion": r.get("correlacion"),
                     "atraso_ms": r.get("atraso_ms")},
             "atraso_cuerpo_ms": round(1000 * self.corr_atraso, 1), "atraso_objetivo_ms": round(1000 * self.obj_atraso, 1),
             "giro_sitio": None if self.giro is None or self.giro.ultimo is None else
             {k: v for k, v in self.giro.ultimo.items() if k != "texto"},
             "guardado_hace_s": None if self.t_guardado is None else
             round(self.get_clock().now().nanoseconds * 1e-9 - self.t_guardado, 0),
             "archivo": self.ruta_ac}
        self.pub_ac_est.publish(String(data=json.dumps(d)))

    def cb_orden(self, m):
        if m.header.identity.api_id in (1003, 1001, 1005):   # StopMove, Damp, StandDown: para el perro
            if self.frenada is not None:
                self.frenada.parar(self.ahora())
            return
        if m.header.identity.api_id != 1008:              # solo Move cuenta como "caminar"
            return
        try:
            p = json.loads(m.parameter)
            vx, vy, wz = float(p.get("x", 0)), float(p.get("y", 0)), float(p.get("z", 0))
            self.q.orden(self.ahora(), vx, vy, wz)
            if self.frenada is not None:
                self.frenada.orden(self.ahora(), vx, vy, wz)
        except (ValueError, TypeError, AttributeError):
            pass

    # ------------------------------------------------------------------ salidas
    def publicar_banderas(self):
        t = self.ahora()
        if self.q.g_lp is None:
            return
        self.q.evaluar(t)
        q, ok = bool(self.q.quieto), bool(self.golpe.ok(t))
        motivo = self.golpe.motivo
        if ok and self.mapa_pausado_por_giro():
            ok, motivo = False, "girando en el sitio"    # estas nubes no van al mapa (se ubica contra el de antes)
        self.pub_quieto.publish(Bool(data=q))
        self.pub_ok.publish(Bool(data=ok))
        if self.ok_prev is not None and ok != self.ok_prev and not ok and motivo != "girando en el sitio":
            self.get_logger().warn("MAPA en pausa: %s (esas nubes no se agregan al mapa)" % motivo)
        self.quieto_prev, self.ok_prev = q, ok

    def mapa_pausado_por_giro(self):
        """mapa_al_girar:=false y girando en el sitio (o hace menos de 0.6 s)."""
        return not self.mapa_al_girar and self.get_clock().now().nanoseconds * 1e-9 - self.t_sitio < 0.6

    def estado(self):
        e = dict(self.est)
        e.update({"quieto": self.q.quieto, "motivo": self.q.motivo, "mapa_ok": self.golpe.ok(self.ahora()),
                  "golpe": self.golpe.motivo, "hora": getattr(self, "fuente_hora", None),
                  "tick_valido": self.reloj.valido(), "pies_parado": self.q.base_pies,
                  "vel_cuerpo": None if self.vel_ult is None else [round(float(c), 3) for c in self.vel_ult],
                  "frenadas": None if self.frenada is None else {
                      "n": self.frenada.n, "ahora": self.frenada.activa(self.ahora()),
                      "ultima": self.frenada.motivo, "vel_cortadas": self.n_frenada_cortadas}})
        if self.ahora() - self.t_cruce > 10.0:
            self.t_cruce = self.ahora()
            try:
                r = self.cruce.calcular(self.get_clock().now().nanoseconds * 1e-9)
            except (ValueError, np.linalg.LinAlgError):
                r = None
            if self.autocalib and abs(self.obj_atraso - self.corr_atraso) < 1e-4:
                self.autocalib_imu(r)
            if r is not None:
                # 31/10: /utlidar/transformed_raw_imu ya viene girada al cuerpo (go2_sensores): la rotacion tiene que dar ~0
                if r["correlacion"] > 0.9 and r["rot_grados"] > 8.0:
                    self.get_logger().warn("la IMU del L1 (ya girada al cuerpo) NO coincide con la del cuerpo: %.0f grados (eje %s). "
                                           "FAST-LIO la usa (imu:=l1): mandale esto a Claude" % (r["rot_grados"], r["eje"]),
                                           throttle_duration_sec=60.0)
                else:
                    self.get_logger().info("IMU del L1 contra la del cuerpo: atraso %.0f ms, rotacion %.0f grados (eje %s), "
                                           "el L1 mide el giro %+.1f %%" % (r["atraso_ms"], r["rot_grados"], r["eje"],
                                                                         100 * (1.0 / r.get("escala_giro", 1.0) - 1.0)),
                                           throttle_duration_sec=60.0)
        e["imu_l1_vs_cuerpo"] = None if self.cruce.resultado is None else \
            {k: v for k, v in self.cruce.resultado.items() if k != "R"}
        self.estado_autocalib()
        if e["lowstate"] == 0 and e["lf_lowstate"] == 0:
            self.get_logger().warn("no llega /lowstate: sin IMU del cuerpo FAST-LIO no arranca (cable? DDS?)",
                                   throttle_duration_sec=10.0)
        elif e["hora"] == "llegada":
            self.get_logger().warn("el 'tick' de /lowstate no sirve: la IMU del cuerpo va con la hora de llegada "
                                   "(un poco de temblor)", throttle_duration_sec=60.0)
        self.pub_est.publish(String(data=json.dumps(e)))
        for k in ("lowstate", "lf_lowstate", "malos", "imu_pub", "repetidos", "sport"):
            self.est[k] = 0


def main():
    rclpy.init()
    n = NodoPatas()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
