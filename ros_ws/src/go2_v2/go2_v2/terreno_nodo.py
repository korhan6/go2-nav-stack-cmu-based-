"""go2_terreno: mapa de terreno que entiende ESCALERAS (reemplaza al terrainAnalysis de CMU; ver terreno.py).

  /registered_scan_limpia (nube del mapa, sin fantasmas) + /state_estimation -> /terrain_map (como CMU:
  intensidad = altura sobre el piso), /go2/escalera (JSON: la escalera que tiene delante, o tipo null) y
  /go2/terreno_estado (JSON 1 Hz).
Borrar el mapa de terreno: /map_clearing (Float32, como CMU) o R1 del joystick (boton 5).
"""
import json
import math
import time

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Joy, PointCloud2, PointField
from std_msgs.msg import Float32, String

from .filtros import xyz_de_nube
from .terreno import Terreno

FLOAT32 = 7


def yaw_de_quat(o):
    return math.atan2(2.0 * (o.w * o.z + o.x * o.y), 1.0 - 2.0 * (o.y * o.y + o.z * o.z))


class NodoTerreno(Node):
    def __init__(self):
        super().__init__("go2_terreno")
        P = self.declare_parameter
        ancho = float(P("sin_datos_ancho", 0.6).value)      # (declarar cada parametro UNA vez: rclpy falla si se repite)
        self.t = Terreno(res=float(P("resolucion", 0.1).value), radio=float(P("radio", 4.0).value),
                         decaimiento=float(P("decaimiento", 2.0).value), voxel=float(P("voxel", 0.05).value),
                         cuantil=float(P("cuantil", 0.15).value), min_puntos=int(P("min_puntos", 2).value),
                         escalon_min=float(P("escalon_min", 0.08).value),
                         escalon_max=float(P("escalon_max", 0.22).value),
                         alto_max=float(P("alto_max", 1.5).value),
                         escalones_min=int(P("escalones_min", 2).value),
                         frente_x=(float(P("sin_datos_desde", 0.3).value), float(P("sin_datos_hasta", 1.0).value)),
                         frente_y=(-ancho, ancho),
                         sin_datos=bool(P("sin_datos", True).value),
                         sin_datos_min=int(P("sin_datos_min", 1).value),
                         escalon_min_escalera=float(P("escalon_min_escalera", 0.12).value),
                         confirmar=int(P("confirmar", 3).value),
                         ancho_escalera=float(P("ancho_escalera", 0.5).value),
                         sensor_x=float(P("sensor_x", 0.3).value),
                         apoyo=float(P("apoyo", 0.04).value), espejo=bool(P("espejo", True).value),
                         # 31/10: bordes sueltos fuera y bajadas dentro de la sombra del borde = reflejos (terreno.py)
                         borde_solo_min=int(P("borde_solo_min", 6).value), sombra=bool(P("sombra", True).value),
                         # 01/11: lo que el L1 no ve (costados, atras, pegado a la nariz) se recuerda hasta esto (s). 0 = antes
                         memoria_fuera=float(P("memoria_fuera", 10.0).value),
                         # 09/11: una CAIDA (el piso se termina y no hay nada / algo mas abajo) cuenta como bajada
                         caidas=bool(P("caidas", True).value), caida_hasta=float(P("caida_hasta", 1.2).value),
                         caida_ancho=float(P("caida_ancho", 0.4).value),
                         caida_max=float(P("caida_max", 0.65).value),
                         caida_sostener=float(P("caida_sostener", 1.5).value))
        self.descartadas = 0
        self.boton_borrar = int(P("boton_borrar", 5).value)
        self.pub = self.create_publisher(PointCloud2, "/terrain_map", 2)
        self.pub_esc = self.create_publisher(String, "/go2/escalera", 5)
        self.pub_est = self.create_publisher(String, "/go2/terreno_estado", 5)
        self.odom = None
        self.pose = None
        self.create_subscription(Odometry, "/state_estimation", self.cb_odom, qos_profile_sensor_data, raw=True)
        # la nube MAS NUEVA (si el calculo se atrasa se saltean nubes en vez de ir acumulando demora)
        self.create_subscription(PointCloud2, "/registered_scan", self.cb_nube,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST))
        self.create_subscription(Float32, "/map_clearing", self.cb_borrar, 5)
        self.create_subscription(Joy, "/joy", self.cb_joy, 5)
        # 30/10 noche: FAST-LIO puso la pose contra el mapa guardado: lo juntado (2 s) quedo en la pose vieja -> se borra
        self.create_subscription(String, "/go2/reubicado", self.cb_reubicado, 5)
        self.boton_prev = 0
        self.est = {"nubes": 0, "ms": 0.0, "escaleras": 0}
        self.ult_esc = None
        self.create_timer(1.0, self.estado)
        self.get_logger().info("go2_terreno listo: escalones de hasta %.0f cm se pisan, mas es borde; escalera = %d+ "
                               "escalones de %.0f+ cm (las bajadas las baja go2_escaleras en reversa)"
                               % (100 * self.t.esc_max, self.t.escalones_min, 100 * self.t.esc_det))

    def cb_odom(self, m):
        self.odom = m

    def leer_pose(self):
        m, self.odom = self.odom, None
        if m is not None:
            if isinstance(m, (bytes, bytearray)):
                from rclpy.serialization import deserialize_message
                m = deserialize_message(m, Odometry)
            p, o = m.pose.pose.position, m.pose.pose.orientation
            self.pose = (p.x, p.y, p.z, yaw_de_quat(o))
        return self.pose

    def cb_borrar(self, _m):
        self.t.borrar()
        self.get_logger().info("mapa de terreno borrado (/map_clearing)")

    def cb_reubicado(self, _m):
        self.t.borrar()
        self.get_logger().info("mapa de terreno borrado (el perro se reubico en el mapa guardado)")

    def cb_joy(self, m):
        b = m.buttons[self.boton_borrar] if len(m.buttons) > self.boton_borrar else 0
        if b and not self.boton_prev:
            self.t.borrar()
            self.get_logger().info("mapa de terreno borrado (R1)")
        self.boton_prev = b

    def cb_nube(self, m):
        pose = self.leer_pose()
        n = m.width * m.height
        if pose is None or n == 0:
            return
        campos = {f.name: f for f in m.fields}
        if not all(k in campos and campos[k].datatype == FLOAT32 for k in ("x", "y", "z")):
            return
        t0 = time.perf_counter()
        st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        xyz, _ = xyz_de_nube(m.data, n, m.point_step, [campos[c].offset for c in ("x", "y", "z")])
        self.t.agregar(st, xyz, pose[:2], pose=pose)
        pts, esc = self.t.calcular(st, *pose)
        out = PointCloud2()
        out.header.stamp = m.header.stamp
        out.header.frame_id = "map"
        out.height, out.width = 1, len(pts)
        out.fields = [PointField(name=k, offset=4 * i, datatype=FLOAT32, count=1)
                      for i, k in enumerate(("x", "y", "z", "intensity"))]
        out.is_bigendian = False
        out.point_step = 16
        out.row_step = 16 * len(pts)
        out.is_dense = True
        import array
        buf = array.array("B")
        buf.frombytes(np.ascontiguousarray(pts, np.float32).tobytes())
        out.data = buf
        self.pub.publish(out)
        d = dict(esc) if esc is not None else {"tipo": None}
        d["t"] = st
        self.pub_esc.publish(String(data=json.dumps(d)))
        if esc is not None and (self.ult_esc is None or self.ult_esc != esc["tipo"]):
            # 31/10: una vez cada 10 s como mucho (salian 3-5 por segundo y tapaban los avisos importantes)
            self.get_logger().info("escalera: %s a %.2f m (%d escalones de ~%.0f cm, ancho %.1f m)"
                                   % (esc["tipo"], esc["dist"], esc["escalones"], 100 * esc["escalon"], esc["ancho"]),
                                   throttle_duration_sec=10.0)
            self.est["escaleras"] += 1
        self.ult_esc = None if esc is None else esc["tipo"]
        if self.t.n_descartadas != self.descartadas:
            self.descartadas = self.t.n_descartadas
            self.get_logger().info("bajada descartada %s" % self.t.est.get("descartada", ""), throttle_duration_sec=15.0)
        self.est["nubes"] += 1
        self.est["ms"] = max(self.est["ms"], (time.perf_counter() - t0) * 1000.0)

    def estado(self):
        e = dict(self.est)
        e.update(self.t.est)
        e["ms"] = round(e["ms"], 1)
        self.pub_est.publish(String(data=json.dumps(e)))
        if e["ms"] > 80:
            self.get_logger().warn("el terreno tarda %.0f ms por nube (el L1 manda cada ~70-100 ms)" % e["ms"],
                                   throttle_duration_sec=10.0)
        self.est = {"nubes": 0, "ms": 0.0, "escaleras": self.est["escaleras"]}


def main():
    rclpy.init()
    n = NodoTerreno()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
