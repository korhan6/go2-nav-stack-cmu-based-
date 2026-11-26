"""go2_escaleras: sube las escaleras de frente y las BAJA EN REVERSA (giro de 180 en el borde).
La logica esta en escaleras_logica.py (probada sin ROS).

Entradas: /go2/escalera (go2_terreno), /state_estimation, /lowstate o /lf/lowstate (roll/pitch del cuerpo),
          /cmd_vel (lo que quiere el planificador), /way_point (la meta local), /joy (palancas o gatillos =
          cancelar; 'go2v2 parar' cancela; una meta nueva en RViz cancela salvo a mitad de escalera)
Salidas:  /go2/cmd_escalera (TwistStamped: el guardian la usa EN LUGAR del planificador mientras dura la
          maniobra, con sus chequeos de datos), /go2/escalera_estado (JSON)
Servicios: /go2/bajar_escalera (baja la proxima bajada que vea, 15 s), /go2/escalera_cancelar
"""
import json
import math
import time

import rclpy
from geometry_msgs.msg import PointStamped, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Joy
from std_msgs.msg import String
from std_srvs.srv import Trigger

from . import gravedad as GR
from .escaleras_logica import Escaleras


def yaw_de_quat(o):
    return math.atan2(2.0 * (o.w * o.z + o.x * o.y), 1.0 - 2.0 * (o.y * o.y + o.z * o.z))


class NodoEscaleras(Node):
    def __init__(self):
        super().__init__("go2_escaleras")
        P = self.declare_parameter
        self.activo = bool(P("activo", True).value)
        self.e = Escaleras(v_baja=float(P("v_baja", 0.25).value), v_sube=float(P("v_sube", 0.35).value),
                           d_activa=float(P("d_activa", 1.2).value), d_giro=float(P("d_giro", 0.6).value),
                           asistir_subida=bool(P("asistir_subida", True).value),
                           roll_max_deg=float(P("roll_max", 22.0).value),
                           pitch_max_deg=float(P("pitch_max", 40.0).value),
                           sensor_x=float(P("sensor_x", 0.3).value),
                           # 09/11: bajadas / caidas solas si la ruta sigue del otro lado (false = solo otro piso / pedido)
                           auto_bajadas=bool(P("auto_bajadas", True).value))
        self.pub = self.create_publisher(TwistStamped, "/go2/cmd_escalera", 5)
        self.pub_est = self.create_publisher(String, "/go2/escalera_estado", 5)
        # 25/11: confirmar la bajada con la camara de la cara, inclinado (go2_aruco + go2_guardian). confirmar_camara:=false
        # = como antes
        self.e.confirmar = bool(P("confirmar_camara", True).value)
        self.pub_conf = self.create_publisher(String, "/go2/confirmar_bajada", 2)
        self.create_subscription(String, "/go2/bajada_veredicto", self.cb_veredicto, 5)
        self.odom = None
        self.stamp_odom = None
        self.create_subscription(String, "/go2/escalera", self.cb_escalera, 5)
        self.create_subscription(Odometry, "/state_estimation", self.cb_odom, qos_profile_sensor_data, raw=True)
        self.create_subscription(TwistStamped, "/cmd_vel", self.cb_cmd, 5)
        self.create_subscription(PointStamped, "/way_point", self.cb_meta, 5)
        # 09/11 tarde: la meta final de RViz (si esta del otro lado de una bajada / caida, la baja) y cuando llega
        self.create_subscription(PointStamped, "/goal_point", self.cb_meta_final, 5)
        self.create_subscription(String, "/go2/llegada", self.cb_llegada, 5)
        # 09/11: explorando (armando el mapa solo) no toca escaleras: un solo piso
        self.create_subscription(String, "/go2/metas_estado", self.cb_metas, 5)
        self.create_subscription(Joy, "/joy", self.cb_joy, 5)
        self.t_cuerpo = -1e9
        try:
            from unitree_go.msg import LowState
            for top in ("/lowstate", "/lf/lowstate"):
                self.create_subscription(LowState, top, self.cb_cuerpo, qos_profile_sensor_data, raw=True)
        except ImportError:
            self.get_logger().warn("sin unitree_go: no leo la inclinacion del cuerpo (los cortes por inclinacion "
                                   "no funcionan)")
        self.create_service(Trigger, "/go2/bajar_escalera", self.srv_bajar)
        self.create_service(Trigger, "/go2/escalera_cancelar", self.srv_cancelar)
        self.estado_prev = None
        self.create_timer(0.05, self.lazo)
        self.create_timer(0.5, self.publicar_estado)
        self.get_logger().info("go2_escaleras %s: sube de frente, baja en REVERSA (v %.2f m/s, giro a %.2f m del borde)"
                               % ("ACTIVO" if self.activo else "apagado", self.e.v_baja, self.e.d_giro))

    def ahora(self):
        return time.monotonic()

    def cb_escalera(self, m):
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        self.e.escalera(self.ahora(), d if d.get("tipo") else None)

    def cb_odom(self, m):
        self.odom = m

    def cb_veredicto(self, m):
        try:
            d = json.loads(m.data)
            self.e.veredicto(self.ahora(), int(d.get("id", -1)), str(d.get("veredicto")), str(d.get("motivo", "")))
        except (ValueError, AttributeError, TypeError):
            pass

    def cb_cuerpo(self, datos):
        t = self.ahora()
        if t - self.t_cuerpo < 0.02:
            return
        r = GR.imu_de_lowstate(bytes(datos) if not isinstance(datos, (bytes, bytearray)) else datos)
        if r is not None:
            self.t_cuerpo = t
            self.e.inclinacion(t, r[1][0], r[1][1])

    def cb_cmd(self, m):
        self.e.plan(self.ahora(), m.twist.linear.x, m.twist.linear.y, m.twist.angular.z)

    def cb_meta(self, m):
        self.e.meta(self.ahora(), m.point.x, m.point.y, m.point.z)

    def cb_meta_final(self, m):
        self.e.meta_final(self.ahora(), m.point.x, m.point.y, m.point.z)

    def cb_metas(self, m):
        try:
            ex = bool(json.loads(m.data).get("explorando"))
        except (ValueError, AttributeError):
            return
        if ex != getattr(self.e, "explorando", False):
            self.get_logger().warn("escaleras: %s" % ("EXPLORANDO -> no subo ni bajo escaleras solo (un solo piso)" if ex
                                                     else "termino la exploracion: escaleras como siempre"))
        self.e.explorando = ex

    def cb_llegada(self, m):
        try:
            if json.loads(m.data).get("llego") and self.e.estado == "libre":
                self.e.meta_final(self.ahora(), None, None, None)
        except (ValueError, AttributeError):
            pass

    def cb_joy(self, m):
        """Igual que el guardian: sticks (ejes 0,1,3,4) o gatillos apretados = manda la persona. Los
        gatillos L2/R2 (ejes 2 y 5) valen 1.0 sueltos: no cuentan."""
        t = self.ahora()
        fr = m.header.frame_id
        ejes = list(m.axes)
        if fr == "teclado":
            if any(abs(a) > 0.05 for i, a in enumerate(ejes) if i in (0, 3, 4)):
                self.e.manual(t)
            return
        if fr == "go2v2":                       # 'go2v2 parar / ir ...': orden explicita
            self.e.cancelar(t, "orden de go2v2", inhibir=3.0)
            return
        if fr in ("goalpoint_tool", "waypoint_tool", "teleop_panel"):
            # meta nueva en RViz: corta si esta quieto o acomodandose; a mitad de escalera termina primero
            if self.e.estado in ("parar", "acercar", "girar", "alinear"):
                self.e.cancelar(t, "meta nueva", inhibir=1.0)
            return
        palancas = any(abs(a) > 0.12 for i, a in enumerate(ejes) if i in (0, 1, 3, 4))
        gatillos = any(i < len(ejes) and ejes[i] < -0.1 for i in (2, 5))
        if palancas or gatillos:
            self.e.manual(t)

    def srv_bajar(self, _req, res):
        self.e.pedir_bajar(self.ahora(), 30.0)      # 09/11: 15 -> 30 s (tambien vale para subir: 'go2v2 subir-escalera')
        res.success = True
        res.message = "bajo / subo la proxima escalera que vea (30 s)"
        return res

    def srv_cancelar(self, _req, res):
        self.e.cancelar(self.ahora(), "cancelado por servicio", inhibir=3.0)
        res.success = True
        res.message = "maniobra de escalera cancelada"
        return res

    def leer_pose(self):
        m, self.odom = self.odom, None
        if m is None:
            return
        if isinstance(m, (bytes, bytearray)):
            from rclpy.serialization import deserialize_message
            m = deserialize_message(m, Odometry)
        p, o = m.pose.pose.position, m.pose.pose.orientation
        self.stamp_odom = m.header.stamp
        self.e.pose(self.ahora(), p.x, p.y, p.z, yaw_de_quat(o))

    def lazo(self):
        if not self.activo:
            return
        t = self.ahora()
        self.leer_pose()
        cmd = self.e.paso(t)
        if self.e.pedido_confirmar is not None:
            # 25/11: pedirle a go2_aruco que se incline y mire la bajada con la camara
            self.pub_conf.publish(String(data=json.dumps(self.e.pedido_confirmar)))
            self.e.pedido_confirmar = None
        for txt in self.e.avisos:
            self.get_logger().warn(txt)
        self.e.avisos = []
        if self.e.estado != self.estado_prev:
            self.publicar_estado()
            self.estado_prev = self.e.estado
        if cmd is None:
            return
        m = TwistStamped()
        if self.stamp_odom is not None:
            m.header.stamp = self.stamp_odom     # como el pathFollower: la hora de la odometria usada
        m.header.frame_id = "vehicle"
        m.twist.linear.x, m.twist.linear.y, m.twist.angular.z = (float(v) for v in cmd)
        self.pub.publish(m)

    def publicar_estado(self):
        self.pub_est.publish(String(data=json.dumps(self.e.resumen(self.ahora()))))


def main():
    rclpy.init()
    n = NodoEscaleras()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
