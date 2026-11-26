"""go2_mapa: arma el mapa 3D con lo que ve el lidar mientras el perro camina (manejado con el
teclado, el PS4 o navegando solo) y lo guarda.

  /registered_scan (Point-LIO, marco del mapa) -> voxeles de 5 cm
  /go2/mapa (PointCloud2, cada 3 s, version de 10 cm para que RViz no sufra)
  servicios: /go2/guardar_mapa -> ~/.go2_v2/mapas/mapa_FECHA.pcd (5 cm; CloudCompare, Open3D, PCL)
             /go2/borrar_mapa
  Ojo: el mapa se arma en el marco del SLAM, que empieza donde se prendio el perro.
  30/10 noche: al guardar tambien queda como mapa_ultimo.pcd: 'go2v2 lanzar mapa:=ultimo' lo carga en FAST-LIO (congelado) y
  go2_ubicar ubica al perro en el. Con 'cargar' (el launch lo pone) este nodo MUESTRA ese mapa y, con 'fijo', no le
  suma nada (lo que el perro ve de nuevo se ve en /registered_scan, no ensucia el mapa).

30/10: COMPUERTA. Antes se sumaba TODA nube para siempre: si el SLAM se corria (el empujon), el mapa quedaba
embarrado para siempre (la raya de la captura). Ahora una nube entra solo si el SLAM esta sano: go2_patas no avisa
un golpe/caida (/go2/mapa_ok) y el guardian no ve salto, deriva con el perro quieto, SLAM corrido o dudoso.
Resolucion: voxel de 5 cm (el L1 tiene ~2 cm de ruido: menos no agrega detalle, agrega ruido) y RViz a 5 cm.
LIMPIO: un voxel cuenta solo si se vio en 'min_vistas' nubes distintas (5): el ruido del L1 aparece una vez.
/go2/mapa_paredes: lo mismo sin el piso ni el techo (lo que muestra RViz: se ven las paredes, como los mapas de FAST-LIO).
"""
import json
import array
import datetime
import os

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField
from std_srvs.srv import Trigger

from .filtros import AcumuladorMapa, escribir_pcd, xyz_de_nube

FLOAT32 = 7


class Mapa(Node):
    def __init__(self):
        super().__init__("go2_mapa")
        P = self.declare_parameter
        self.m = AcumuladorMapa(tam=float(P("voxel", 0.05).value))
        self.tam_rviz = float(P("voxel_rviz", 0.05).value)
        self.min_vistas = int(P("min_vistas", 5).value)
        self.alto_cuerpo = float(P("alto_cuerpo", 0.32).value)    # m del piso al marco del L1 ('body') parado
        self.piso_desde = float(P("paredes_desde", 0.10).value)    # m sobre el piso: desde aca es pared
        self.techo_hasta = float(P("paredes_hasta", 1.90).value)
        self.pub_paredes = self.create_publisher(PointCloud2, "/go2/mapa_paredes", 1)
        self.odom = None
        from nav_msgs.msg import Odometry
        self.Odometry = Odometry
        self.create_subscription(Odometry, "/state_estimation", self.cb_odom, qos_profile_sensor_data, raw=True)
        self.compuerta = bool(P("compuerta", True).value)
        self.mapa_ok, self.t_mapa_ok = True, None
        self.guardian, self.t_guardian = {}, None
        self.n_salteadas = 0
        from std_msgs.msg import Bool, String
        self.create_subscription(Bool, "/go2/mapa_ok", self.cb_ok, 10)
        self.create_subscription(String, "/go2/guardian_estado", self.cb_guardian, 5)
        self.carpeta = os.path.expanduser(P("carpeta", "~/.go2_v2/mapas").value)
        self.cargado = None
        self.fijo = bool(P("fijo", True).value)
        cargar = os.path.expanduser(str(P("cargar", "").value))
        if cargar:
            try:
                from .localizar import leer_pcd
                self.cargado = leer_pcd(cargar).astype(np.float32)
                self.get_logger().warn("mapa guardado %s: %d puntos (%s)" % (cargar, len(self.cargado),
                                       "fijo: no se le suma nada" if self.fijo else "se le suma lo nuevo"))
            except (OSError, ValueError, KeyError) as e:
                self.get_logger().error("no pude leer el mapa %s: %s" % (cargar, e))
                self.fijo = False
        self.marco = "camera_init"
        self.pub = self.create_publisher(PointCloud2, "/go2/mapa", 1)
        # best effort: si este nodo se atrasa, no frena a Point-LIO
        self.create_subscription(PointCloud2, "/registered_scan", self.cb_nube, qos_profile_sensor_data)
        self.create_service(Trigger, "/go2/guardar_mapa", self.srv_guardar)
        self.create_service(Trigger, "/go2/borrar_mapa", self.srv_borrar)
        self.create_timer(1.0, self.m.consolidar)
        self.create_timer(float(P("publicar_cada", 3.0).value), self.publicar)
        self.get_logger().info("go2_mapa: armando el mapa (voxel %.2f m). Guardar: 'go2v2 mapa' o G en el teclado"
                               % self.m.tam)

    def ahora(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def cb_odom(self, m):
        self.odom = m

    def piso(self):
        """z del piso donde esta parado el perro (pose del SLAM - alto del cuerpo), o None."""
        m = self.odom
        if m is None:
            return None
        if isinstance(m, (bytes, bytearray)):
            from rclpy.serialization import deserialize_message
            m = deserialize_message(m, self.Odometry)
        return float(m.pose.pose.position.z) - self.alto_cuerpo

    def cb_ok(self, m):
        self.mapa_ok, self.t_mapa_ok = bool(m.data), self.ahora()

    def cb_guardian(self, m):
        try:
            self.guardian, self.t_guardian = json.loads(m.data), self.ahora()
        except ValueError:
            pass

    def sano(self):
        if not self.compuerta:
            return True
        t = self.ahora()
        if self.t_mapa_ok is not None and t - self.t_mapa_ok < 1.0 and not self.mapa_ok:
            return False
        g = self.guardian
        if self.t_guardian is not None and t - self.t_guardian < 2.0 and \
                any(g.get(k) for k in ("salto", "deriva", "slam_corrido", "slam_dudoso", "incoherente")):
            return False
        return True

    def cb_nube(self, m):
        if self.cargado is not None and self.fijo:
            return
        if not self.sano():
            self.n_salteadas += 1
            if self.n_salteadas in (1, 100) or self.n_salteadas % 1000 == 0:
                self.get_logger().warn("mapa: nube salteada (golpe / SLAM dudoso): %d hasta ahora" % self.n_salteadas)
            return
        n = m.width * m.height
        campos = {f.name: f for f in m.fields}
        if n == 0 or not all(k in campos and campos[k].datatype == FLOAT32 for k in ("x", "y", "z")):
            return
        self.marco = m.header.frame_id or self.marco
        xyz, _ = xyz_de_nube(m.data, n, m.point_step, [campos[c].offset for c in ("x", "y", "z")])
        self.m.agregar(xyz)

    def todo(self, **kw):
        xyz = self.m.puntos(**kw)
        if self.cargado is not None:
            xyz = np.vstack([self.cargado, xyz]) if len(xyz) else self.cargado
        return xyz

    def publicar(self):
        xyz = self.todo(tam_salida=self.tam_rviz, min_vistas=self.min_vistas)
        if len(xyz) == 0:
            return
        self.pub.publish(self.nube(xyz))
        z0 = self.piso()
        if z0 is not None:
            k = (xyz[:, 2] > z0 + self.piso_desde) & (xyz[:, 2] < z0 + self.techo_hasta)
            self.pub_paredes.publish(self.nube(xyz[k]))

    def nube(self, xyz):
        out = PointCloud2()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = self.marco
        out.height, out.width = 1, len(xyz)
        out.fields = [PointField(name=c, offset=4 * i, datatype=FLOAT32, count=1) for i, c in enumerate("xyz")]
        out.is_bigendian = False
        out.point_step = 12
        out.row_step = 12 * len(xyz)
        out.is_dense = True
        buf = array.array("B")
        buf.frombytes(np.ascontiguousarray(xyz, np.float32).tobytes())
        out.data = buf
        return out

    def srv_guardar(self, _req, res):
        xyz = self.todo(min_vistas=self.min_vistas)
        if len(xyz) == 0:
            res.success, res.message = False, "el mapa esta vacio (llega /registered_scan?)"
            return res
        os.makedirs(self.carpeta, exist_ok=True)
        ruta = os.path.join(self.carpeta, "mapa_%s.pcd" % datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
        n = escribir_pcd(ruta, xyz)
        import shutil
        shutil.copy(ruta, os.path.join(self.carpeta, "mapa_ultimo.pcd"))
        res.success, res.message = True, "%d puntos -> %s (y mapa_ultimo.pcd)" % (n, ruta)
        self.get_logger().info("mapa guardado: " + res.message)
        return res

    def srv_borrar(self, _req, res):
        self.m.borrar()
        res.success, res.message = True, "mapa borrado"
        return res


def main():
    rclpy.init()
    n = Mapa()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
