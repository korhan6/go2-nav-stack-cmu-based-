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
31/10 tarde: ... o si se vio y su CELDA de 15 cm se vio en 'min_vistas_celda' nubes (6). El L1 casi no ve lejos (46 de 492
puntos por barrido a mas de 2 m): con solo min_vistas una pared a 3 m tardaba ~30 s en aparecer. Se publica cada 1.5 s.
/go2/mapa_paredes: lo mismo sin el piso ni el techo (lo que muestra RViz: se ven las paredes, como los mapas de FAST-LIO).
01/11: DESPEJAR. Antes el mapa solo sumaba: alguien que se paraba delante del perro quedaba en el mapa para siempre. Ahora lo
que los rayos del L1 atraviesan (se ve lo que hay DETRAS) en 2 nubes seguidas sin volver a verse se borra (~1-3 s de cerca).
Lo que el L1 no puede ver desde donde esta (atras, arriba, tapado) queda hasta que lo mire. despejar:=false: como antes.

31/10: SESION para el MAPA HD (sesion.py): cada nube de /registered_scan se guarda tambien CRUDA (marco del cuerpo + la pose
del SLAM del mismo instante) en ~/.go2_v2/sesiones/FECHA/. 'go2v2 mapa-hd' rehace el mapa desde ahi (cierra lazos, saca
reflejos y gente, lo deja nitido). Se guardan TODAS (tambien las que la compuerta no deja entrar: van marcadas). Sesion
nueva al borrar el mapa (slam-reset). Si aparece sesiones/ACTUAL/hd/mapa_hd.pcd (lo hizo 'go2v2 mapa-hd' con el perro
andando) se publica en /go2/mapa_hd (RViz: 'MapaHD'). grabar_sesion:=false lo apaga.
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
try:
    from . import sesion as SES          # 31/10 (si la imagen vieja no lo ve: el mapa anda igual, sin grabar la sesion)
except ImportError:
    SES = None

FLOAT32 = 7


class Mapa(Node):
    def __init__(self):
        super().__init__("go2_mapa")
        P = self.declare_parameter
        # 31/10 tarde: + celdas de 15 cm (ver filtros.AcumuladorMapa): las paredes aparecen al primer barrido, no a los 25 s
        self.m = AcumuladorMapa(tam=float(P("voxel", 0.05).value), celda=float(P("celda", 0.15).value))
        self.tam_rviz = float(P("voxel_rviz", 0.05).value)
        self.min_vistas = int(P("min_vistas", 5).value)
        self.min_celda = int(P("min_vistas_celda", 6).value)       # 0 = como antes (solo min_vistas)
        self.alto_cuerpo = float(P("alto_cuerpo", 0.32).value)    # m del piso al marco del L1 ('body') parado
        self.piso_desde = float(P("paredes_desde", 0.10).value)    # m sobre el piso: desde aca es pared
        self.techo_hasta = float(P("paredes_hasta", 1.90).value)
        self.pub_paredes = self.create_publisher(PointCloud2, "/go2/mapa_paredes", 1)
        self.odom = None
        from nav_msgs.msg import Odometry
        self.Odometry = Odometry
        self.create_subscription(Odometry, "/state_estimation", self.cb_odom, qos_profile_sensor_data, raw=True)
        self.compuerta = bool(P("compuerta", True).value)
        # 01/11: lo que se fue (una persona que se paro delante) se BORRA del mapa (filtros.AcumuladorMapa.despejar)
        self.despejar = bool(P("despejar", True).value)
        self.despejar_fallas = int(P("despejar_fallas", 2).value)
        self.n_despejados = 0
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
        # 31/10: la sesion cruda para el mapa HD
        self.grab = None
        self.emparejar = SES.Emparejador() if SES is not None else None
        grabar = bool(P("grabar_sesion", True).value)
        if grabar and SES is None:
            self.get_logger().warn("no encuentro go2_v2/sesion.py: sin sesion para el mapa HD ('go2v2 instalar')")
        elif grabar:
            try:
                self.grab = SES.GrabadorSesion(
                    P("sesiones", "~/.go2_v2/sesiones").value, max_gb=float(P("sesiones_max_gb", 4.0).value),
                    log=self.get_logger().info, motivo="lanzar",
                    extra={"alto_cuerpo": self.alto_cuerpo, "mapa_cargado": cargar or "", "fijo": bool(self.fijo)})
            except OSError as e:
                self.get_logger().error("no puedo grabar la sesion para el mapa HD: %s" % e)
        self.hd_mtime = None
        qos_hd = None
        try:
            from rclpy.qos import QoSProfile, DurabilityPolicy
            qos_hd = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        except ImportError:
            qos_hd = 1
        self.pub_hd = self.create_publisher(PointCloud2, "/go2/mapa_hd", qos_hd)
        self.create_timer(5.0, self.revisar_hd)
        self.create_timer(1.0, self.m.consolidar)
        self.create_timer(float(P("publicar_cada", 1.5).value), self.publicar)
        self.get_logger().info("go2_mapa: armando el mapa (voxel %.2f m). Guardar: 'go2v2 mapa' o G en el teclado"
                               % self.m.tam)

    def ahora(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def cb_odom(self, m):
        self.odom = m
        if self.grab is None:
            return
        try:
            if isinstance(m, (bytes, bytearray)):
                from rclpy.serialization import deserialize_message
                m = deserialize_message(m, self.Odometry)
            p, q = m.pose.pose.position, m.pose.pose.orientation
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            self._grabar(self.emparejar.pose(t, (p.x, p.y, p.z), (q.x, q.y, q.z, q.w)))
        except Exception as e:      # noqa: BLE001  (grabar nunca tiene que tirar abajo el mapa)
            self.get_logger().warn("sesion HD: %s" % e, throttle_duration_sec=30.0)

    def _grabar(self, listos):
        for t, pos, quat, (xyz, inten, sano, marco) in listos:
            self.grab.agregar(t, pos, quat, xyz, inten, sano, marco)

    def _odom(self):
        m = self.odom
        if isinstance(m, (bytes, bytearray)):
            from rclpy.serialization import deserialize_message
            m = deserialize_message(m, self.Odometry)
        return m

    def piso(self):
        """z del piso donde esta parado el perro (pose del SLAM - alto del cuerpo), o None."""
        m = self._odom()
        if m is None:
            return None
        return float(m.pose.pose.position.z) - self.alto_cuerpo

    def origen(self):
        """(x, y, z) del L1 segun el SLAM (/state_estimation es la pose del L1), o None."""
        m = self._odom()
        try:
            p = m.pose.pose.position
            return (float(p.x), float(p.y), float(p.z))
        except (AttributeError, TypeError, ValueError):
            return None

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
        n = m.width * m.height
        campos = {f.name: f for f in m.fields}
        if n == 0 or not all(k in campos and campos[k].datatype == FLOAT32 for k in ("x", "y", "z")):
            return
        sano = self.sano()
        xyz, crudo = xyz_de_nube(m.data, n, m.point_step, [campos[c].offset for c in ("x", "y", "z")])
        if self.grab is not None:
            try:
                inten = None
                ci = campos.get("intensity")
                if ci is not None and ci.datatype == FLOAT32:
                    inten = np.ascontiguousarray(crudo[:, ci.offset:ci.offset + 4]).view(np.float32)[:, 0]
                t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
                self._grabar(self.emparejar.nube(t, (xyz.copy(), inten, sano, m.header.frame_id)))
            except Exception as e:      # noqa: BLE001
                self.get_logger().warn("sesion HD: %s" % e, throttle_duration_sec=30.0)
        if self.cargado is not None and self.fijo:
            return
        if not sano:
            self.n_salteadas += 1
            if self.n_salteadas in (1, 100) or self.n_salteadas % 1000 == 0:
                self.get_logger().warn("mapa: nube salteada (golpe / SLAM dudoso): %d hasta ahora" % self.n_salteadas)
            return
        self.marco = m.header.frame_id or self.marco
        self.m.agregar(xyz)
        if self.despejar:
            # 01/11: "me le pare al frente, y cuando me quite, me seguia viendo ahi": el mapa solo sumaba. Ahora lo que los
            # rayos del L1 de AHORA atraviesan (2 nubes sin volver a verse) se borra; lo que no ve (atras, arriba) queda
            o = self.origen()
            if o is not None:
                try:
                    # el piso: el de la nube a menos de 1 m (echado, el L1 esta mas abajo y 'pose - alto_cuerpo' daria bajo)
                    d2 = (xyz[:, 0] - o[0]) ** 2 + (xyz[:, 1] - o[1]) ** 2
                    zc = xyz[(d2 < 1.0) & (xyz[:, 2] < o[2] - 0.05), 2]
                    piso = float(np.percentile(zc, 40)) if len(zc) > 20 else o[2] - self.alto_cuerpo
                    self.n_despejados += self.m.despejar(xyz, o, piso, fallas_max=self.despejar_fallas)
                except Exception as e:      # noqa: BLE001  (despejar nunca tiene que tirar abajo el mapa)
                    self.get_logger().warn("mapa: despejar: %s" % e, throttle_duration_sec=30.0)

    def todo(self, **kw):
        xyz = self.m.puntos(**kw)
        if self.cargado is not None:
            xyz = np.vstack([self.cargado, xyz]) if len(xyz) else self.cargado
        return xyz

    def publicar(self):
        xyz = self.todo(tam_salida=self.tam_rviz, min_vistas=self.min_vistas, min_celda=self.min_celda)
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
        xyz = self.todo(min_vistas=self.min_vistas, min_celda=self.min_celda)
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
        if self.grab is not None:
            try:
                self.grab.nueva("borrar_mapa")      # el SLAM empieza de cero: otro marco, otra sesion
                self.emparejar = SES.Emparejador()
                self.hd_mtime = None
            except OSError as e:
                self.get_logger().error("sesion HD: %s" % e)
        res.success, res.message = True, "mapa borrado"
        return res

    def revisar_hd(self):
        """Si 'go2v2 mapa-hd' termino el mapa HD de ESTA sesion, mostrarlo en RViz (/go2/mapa_hd, mismo marco)."""
        if self.grab is None or not self.grab.carpeta:
            return
        ruta = os.path.join(self.grab.carpeta, "hd", "mapa_hd_rviz.pcd")       # sin techo
        try:
            mt = os.path.getmtime(ruta)
        except OSError:
            return
        if mt == self.hd_mtime:
            return
        self.hd_mtime = mt
        try:
            from .localizar import leer_pcd
            xyz = leer_pcd(ruta).astype(np.float32)
            self.pub_hd.publish(self.nube(xyz))
            self.get_logger().info("mapa HD en RViz (/go2/mapa_hd): %d puntos" % len(xyz))
        except (OSError, ValueError, KeyError) as e:
            self.get_logger().warn("no pude leer el mapa HD %s: %s" % (ruta, e))


def main():
    rclpy.init()
    n = Mapa()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        if n.grab is not None:
            n.grab.cerrar()
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
