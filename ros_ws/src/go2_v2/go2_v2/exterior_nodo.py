"""Nodo ROS 2 del modo exterior: navegación al aire libre.

Detecta caminos por rugosidad del suelo (LiDAR) y genera metas de exploración
sobre el camino detectado.  Opcionalmente usa GPS para elegir dirección.

Uso:
  go2v2 lanzar exterior:=true                   # lanza con el nodo exterior
  ros2 service call /go2/mapear std_srvs/srv/Trigger   # empezar a mapear
  ros2 service call /go2/exterior_parar std_srvs/srv/Trigger  # parar

Suscripciones:
  /terrain_map_go2  PointCloud2     terreno (el que ya usa planlocal)
  /state_estimation Odometry        pose del robot
  /go2/gps          NavSatFix       GPS (opcional, si no hay no pasa nada)

Publicaciones:
  /goal_point        PointStamped   meta de exploración → go2_metas la lee y ruta
  /terrain_map       PointCloud2    puntos sintéticos COD_FUERA_CAMINO para ruta.py
  /go2/superficie    PointCloud2    clasificación para RViz (intensity: 0=camino 1=pasable 2=dificil)
  /go2/exterior_estado  String      estado JSON

Servicios:
  /go2/mapear            Trigger    empezar exploración
  /go2/exterior_parar    Trigger    parar exploración
"""
import json
import struct
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy

from sensor_msgs.msg import PointCloud2, PointField, NavSatFix
from geometry_msgs.msg import PointStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from std_srvs.srv import Trigger

from go2_v2.exterior_logica import (
    SuperficieExterior, ExploradorCamino, GPSLocal,
    CAMINO, PASABLE, DIFICIL, DESCONOCIDO, COD_FUERA_CAMINO
)

QOS_SENSOR = QoSProfile(
    reliability=QoSReliabilityPolicy.BEST_EFFORT,
    history=QoSHistoryPolicy.KEEP_LAST, depth=2)
QOS_RELIABLE = QoSProfile(
    reliability=QoSReliabilityPolicy.RELIABLE,
    history=QoSHistoryPolicy.KEEP_LAST, depth=5)


def _pc2_a_numpy(msg):
    """PointCloud2 → (n, 4) float32 [x, y, z, intensity]."""
    n = msg.width * msg.height
    if n == 0:
        return None
    step = msg.point_step
    buf = bytes(msg.data)
    # buscar offsets de x, y, z, intensity
    off = {}
    for f in msg.fields:
        off[f.name] = f.offset
    if not {'x', 'y', 'z', 'intensity'} <= off.keys():
        return None
    arr = np.zeros((n, 4), np.float32)
    for i in range(n):
        base = i * step
        arr[i, 0] = struct.unpack_from('<f', buf, base + off['x'])[0]
        arr[i, 1] = struct.unpack_from('<f', buf, base + off['y'])[0]
        arr[i, 2] = struct.unpack_from('<f', buf, base + off['z'])[0]
        arr[i, 3] = struct.unpack_from('<f', buf, base + off['intensity'])[0]
    return arr


def _numpy_a_pc2(pts, frame_id, stamp):
    """(n, 4) float32 [x, y, z, intensity] → PointCloud2."""
    msg = PointCloud2()
    msg.header.frame_id = frame_id
    msg.header.stamp = stamp
    n = len(pts) if pts is not None else 0
    msg.height = 1
    msg.width = n
    msg.fields = [
        PointField(name='x',         offset=0,  datatype=PointField.FLOAT32, count=1),
        PointField(name='y',         offset=4,  datatype=PointField.FLOAT32, count=1),
        PointField(name='z',         offset=8,  datatype=PointField.FLOAT32, count=1),
        PointField(name='intensity', offset=12, datatype=PointField.FLOAT32, count=1),
    ]
    msg.point_step = 16
    msg.row_step = 16 * n
    msg.is_dense = True
    msg.is_bigendian = False
    if n > 0:
        msg.data = pts.astype(np.float32).tobytes()
    else:
        msg.data = b''
    return msg


class NodoExterior(Node):

    def __init__(self):
        super().__init__('go2_exterior')

        # parámetros
        self.declare_parameter('rug_camino', 0.015)
        self.declare_parameter('rug_pasable', 0.04)
        self.declare_parameter('dist_meta', 4.0)
        self.declare_parameter('activo', False)      # empezar mapeando al lanzar
        self.declare_parameter('periodo', 0.25)       # s entre análisis
        self.declare_parameter('radio_costos', 10.0)  # m: radio para publicar costos

        rug_cam = self.get_parameter('rug_camino').value
        rug_pas = self.get_parameter('rug_pasable').value
        dist_m  = self.get_parameter('dist_meta').value
        activo  = self.get_parameter('activo').value
        periodo = self.get_parameter('periodo').value
        self.radio_costos = self.get_parameter('radio_costos').value

        # lógica
        self.sup = SuperficieExterior(rug_camino=rug_cam, rug_pasable=rug_pas)
        self.exp = ExploradorCamino(dist_meta=dist_m)
        self.gps = GPSLocal()
        if activo:
            self.exp.iniciar()

        # estado del robot
        self.rx = self.ry = self.ryaw = 0.0
        self.tiene_pose = False
        self.terreno_pts = None   # última nube de terreno (n, 4)

        # suscripciones
        self.create_subscription(
            PointCloud2, '/terrain_map_go2', self._cb_terreno, QOS_SENSOR)
        self.create_subscription(
            Odometry, '/state_estimation', self._cb_pose, QOS_SENSOR)
        self.create_subscription(
            NavSatFix, '/go2/gps', self._cb_gps, QOS_SENSOR)

        # publicaciones
        self.pub_goal   = self.create_publisher(PointStamped, '/goal_point', QOS_RELIABLE)
        self.pub_sup    = self.create_publisher(PointCloud2,  '/go2/superficie', QOS_SENSOR)
        self.pub_costos = self.create_publisher(PointCloud2,  '/terrain_map', QOS_SENSOR)
        self.pub_estado = self.create_publisher(String,       '/go2/exterior_estado', QOS_RELIABLE)

        # servicios
        self.create_service(Trigger, '/go2/mapear',         self._srv_mapear)
        self.create_service(Trigger, '/go2/exterior_parar', self._srv_parar)

        # timer
        self.create_timer(periodo, self._tick)

        self.get_logger().info(
            f'Exterior listo  rug_camino={rug_cam:.3f}  rug_pasable={rug_pas:.3f}  '
            f'dist_meta={dist_m:.1f}  activo={activo}')

    # ── callbacks ─────────────────────────────────────────────────────────

    def _cb_terreno(self, msg):
        pts = _pc2_a_numpy(msg)
        if pts is not None:
            self.terreno_pts = pts

    def _cb_pose(self, msg):
        p = msg.pose.pose
        self.rx = p.position.x
        self.ry = p.position.y
        # yaw de cuaternión
        q = p.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.ryaw = np.arctan2(siny, cosy)
        self.tiene_pose = True

    def _cb_gps(self, msg):
        if not self.tiene_pose:
            return
        if msg.status.status < 0:
            return  # sin fix
        self.gps.fix(msg.latitude, msg.longitude, self.rx, self.ry)

    # ── servicios ─────────────────────────────────────────────────────────

    def _srv_mapear(self, req, resp):
        self.exp.iniciar()
        resp.success = True
        resp.message = 'Exploración exterior iniciada'
        self.get_logger().info('▶ Mapear exterior')
        return resp

    def _srv_parar(self, req, resp):
        self.exp.parar()
        resp.success = True
        resp.message = 'Exploración exterior detenida'
        self.get_logger().info('⏹ Exterior parado')
        return resp

    # ── ciclo principal ───────────────────────────────────────────────────

    def _tick(self):
        pts = self.terreno_pts
        if pts is None or not self.tiene_pose:
            return

        # 1. actualizar rugosidad
        self.sup.actualizar(pts)

        # 2. generar meta de exploración
        gps_b = None
        if self.gps.calibrado and self.gps.ultima_lat is not None:
            # bearing hacia el último fix (no ideal, pero sirve de guía general)
            gps_b = self.gps.bearing(
                self.rx, self.ry, self.gps.ultima_lat, self.gps.ultima_lon)

        meta = self.exp.paso(self.rx, self.ry, self.ryaw, self.sup, gps_b)

        now = self.get_clock().now().to_msg()

        # 3. publicar meta si hay
        if meta is not None:
            gp = PointStamped()
            gp.header.frame_id = 'map'
            gp.header.stamp = now
            gp.point.x = meta[0]
            gp.point.y = meta[1]
            gp.point.z = 0.0
            self.pub_goal.publish(gp)

        # 4. publicar clasificación para RViz
        self._pub_superficie(now)

        # 5. publicar costos sintéticos a terrain_map para ruta.py
        self._pub_costos(now)

        # 6. publicar estado
        estado = {
            'modo': 'mapeando' if self.exp.activo else 'apagado',
            'terminado': self.exp.terminado,
            'gps_calibrado': self.gps.calibrado,
            'meta': list(meta) if meta else None,
            'n_camino': int((self.sup.tipo == CAMINO).sum()),
            'n_pasable': int((self.sup.tipo == PASABLE).sum()),
            'n_dificil': int((self.sup.tipo == DIFICIL).sum()),
        }
        msg_e = String()
        msg_e.data = json.dumps(estado)
        self.pub_estado.publish(msg_e)

    def _pub_superficie(self, stamp):
        """Publica la clasificación como PointCloud2 para RViz."""
        # solo celdas clasificadas
        mask = self.sup.tipo != DESCONOCIDO
        ii, jj = np.where(mask)
        if len(ii) == 0:
            return
        xx = (ii - self.sup.half + 0.5) * self.sup.res
        yy = (jj - self.sup.half + 0.5) * self.sup.res
        zz = np.zeros(len(ii), np.float32)
        inten = self.sup.tipo[mask].astype(np.float32)
        pts = np.column_stack((xx, yy, zz, inten)).astype(np.float32)
        self.pub_sup.publish(_numpy_a_pc2(pts, 'map', stamp))

    def _pub_costos(self, stamp):
        """Publica puntos sintéticos COD_FUERA_CAMINO en /terrain_map.

        ruta.py los reconoce y le sube el costo a esas celdas.
        Solo publica si la exploración está activa.
        """
        if not self.exp.activo:
            return
        xy = self.sup.celdas_fuera_camino(self.rx, self.ry, self.radio_costos)
        if len(xy) == 0:
            return
        n = len(xy)
        zz = np.zeros(n, np.float32)
        inten = np.full(n, COD_FUERA_CAMINO, np.float32)
        pts = np.column_stack((xy[:, 0], xy[:, 1], zz, inten)).astype(np.float32)
        self.pub_costos.publish(_numpy_a_pc2(pts, 'map', stamp))


def main(args=None):
    rclpy.init(args=args)
    nodo = NodoExterior()
    try:
        rclpy.spin(nodo)
    except KeyboardInterrupt:
        pass
    finally:
        nodo.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
