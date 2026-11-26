"""go2_patas: la IMU del cuerpo y las patas del Go2 para el SLAM (logica en patas.py, probada sin ROS).

Entradas:  /lowstate (unitree_go/LowState, 500 Hz; /lf/lowstate de respaldo): IMU del cuerpo, tick del MCU, pies
           /sportmodestate (y /lf/sportmodestate): velocidad y giro segun las patas de Unitree, fuerza de los pies
           /api/sport/request: las ordenes que le manda el guardian (Move distinto de cero = no esta quieto)
           /utlidar/transformed_raw_imu: la IMU del L1 (solo para el diagnostico de atraso y rotacion)
Salidas:   /go2/imu_cuerpo (sensor_msgs/Imu, 500 Hz, en la linea de tiempo de la nube): la IMU REAL para FAST-LIO
           /go2/quieto (std_msgs/Bool): las patas dicen que el perro esta quieto -> FAST-LIO pone la velocidad en 0
           /go2/mapa_ok (std_msgs/Bool): False durante un golpe / caida / levantado -> esas nubes no van al mapa
           /go2/vel_patas (geometry_msgs/TwistStamped, ~50 Hz): 30/10 noche, la velocidad segun las patas de Unitree en los
               EJES DEL CUERPO (/sportmodestate la da en su marco de odometria). FAST-LIO la usa caminando y girando:
               en un pasillo el lidar no ve el avance a lo largo (pruebas/sim_giro_fastlio.py --mundo pasillo)
           /go2/patas_estado (JSON 1 Hz)
"""
import json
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
        if self.publicar_vel:
            v = PT.vel_cuerpo(m.velocity, m.imu_state.quaternion)
            if v is not None:
                out = TwistStamped()
                out.header.stamp = self.get_clock().now().to_msg()   # hora de llegada (linea de tiempo de la nube)
                out.header.frame_id = "imu_cuerpo"
                out.twist.linear.x, out.twist.linear.y, out.twist.linear.z = (float(c) for c in v)
                out.twist.angular.z = float(m.yaw_speed)
                self.pub_vel.publish(out)
                self.vel_ult = v

    def cb_orden(self, m):
        if m.header.identity.api_id != 1008:              # solo Move cuenta como "caminar"
            return
        try:
            p = json.loads(m.parameter)
            self.q.orden(self.ahora(), float(p.get("x", 0)), float(p.get("y", 0)), float(p.get("z", 0)))
        except (ValueError, TypeError, AttributeError):
            pass

    # ------------------------------------------------------------------ salidas
    def publicar_banderas(self):
        t = self.ahora()
        if self.q.g_lp is None:
            return
        self.q.evaluar(t)
        q, ok = bool(self.q.quieto), bool(self.golpe.ok(t))
        self.pub_quieto.publish(Bool(data=q))
        self.pub_ok.publish(Bool(data=ok))
        if self.ok_prev is not None and ok != self.ok_prev and not ok:
            self.get_logger().warn("MAPA en pausa: %s (esas nubes no se agregan al mapa)" % self.golpe.motivo)
        self.quieto_prev, self.ok_prev = q, ok

    def estado(self):
        e = dict(self.est)
        e.update({"quieto": self.q.quieto, "motivo": self.q.motivo, "mapa_ok": self.golpe.ok(self.ahora()),
                  "golpe": self.golpe.motivo, "hora": getattr(self, "fuente_hora", None),
                  "tick_valido": self.reloj.valido(), "pies_parado": self.q.base_pies,
                  "vel_cuerpo": None if self.vel_ult is None else [round(float(c), 3) for c in self.vel_ult]})
        if self.ahora() - self.t_cruce > 10.0:
            self.t_cruce = self.ahora()
            try:
                r = self.cruce.calcular(self.get_clock().now().nanoseconds * 1e-9)
            except (ValueError, np.linalg.LinAlgError):
                r = None
            if r is not None:
                # 31/10: /utlidar/transformed_raw_imu ya viene girada al cuerpo (go2_sensores): la rotacion tiene que dar ~0
                if r["correlacion"] > 0.9 and r["rot_grados"] > 8.0:
                    self.get_logger().warn("la IMU del L1 (ya girada al cuerpo) NO coincide con la del cuerpo: %.0f grados (eje %s). "
                                           "FAST-LIO la usa (imu:=l1): mandale esto a Claude" % (r["rot_grados"], r["eje"]),
                                           throttle_duration_sec=60.0)
                else:
                    self.get_logger().info("IMU del L1 contra la del cuerpo: atraso %.0f ms, rotacion %.0f grados (eje %s)"
                                           % (r["atraso_ms"], r["rot_grados"], r["eje"]), throttle_duration_sec=60.0)
        e["imu_l1_vs_cuerpo"] = self.cruce.resultado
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
