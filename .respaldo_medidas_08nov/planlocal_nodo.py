"""go2_planlocal: el planificador local propio (planlocal.py) en ROS 2.

Reemplaza al localPlanner de CMU cuando planificador_local:=propio (por defecto). Lo sigue el pathFollower
de CMU, que NO tiene timeout: sigue el ultimo /path hasta el final. Por eso este nodo SIEMPRE publica algo
(10 Hz) mientras haya way_point: el camino elegido, ya cortado en la meta, o un camino de UN punto (= parar,
como hace el localPlanner de CMU) si no hay camino libre, si llego, o si la pose o el terreno estan viejos.

Suscripciones:
    /terrain_map_go2    sensor_msgs/PointCloud2    terreno (intensity = altura sobre el piso; 1.3 bajada,
                                                   1.4 borde, 1.5 sin datos)
    /state_estimation   nav_msgs/Odometry          pose del L1 (Point-LIO)
    /way_point          geometry_msgs/PointStamped de go2_metas (al llegar = el centro del perro)
    /go2/ruta           nav_msgs/Path              ruta de A* (go2_metas)
Publicaciones:
    /path               nav_msgs/Path              marco 'vehicle' (centro del cuerpo)
    /go2/holgura        std_msgs/Float32           holgura del cuerpo [m] -> guardian (pasillo = lento)
    /go2/planlocal_estado std_msgs/String          JSON: motivo, holgura, largo, giro, ms
"""
import json
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Float32, String

from go2_v2 import planlocal as PL
from go2_v2.planlocal import PlanLocal, obstaculos_de_terreno

QOS_SENSOR = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE, depth=1)
QOS_RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE, depth=5)


def _pc2_a_numpy(msg):
    """PointCloud2 (x, y, z, intensity float32) -> (n, 4) float32, sin loops de Python."""
    n = msg.width * msg.height
    if n == 0:
        return np.zeros((0, 4), np.float32)
    campos = {f.name: f.offset for f in msg.fields}
    if not all(c in campos for c in ('x', 'y', 'z', 'intensity')):
        return None
    raw = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    if len(raw) < n * msg.point_step:
        return None
    raw = raw[:n * msg.point_step].reshape(n, msg.point_step)
    out = np.empty((n, 4), np.float32)
    for i, c in enumerate(('x', 'y', 'z', 'intensity')):
        o = campos[c]
        out[:, i] = raw[:, o:o + 4].copy().view(np.float32).ravel()
    return out


class NodoPlanLocal(Node):
    def __init__(self):
        super().__init__('go2_planlocal')
        P = self.declare_parameter
        self.periodo = float(P('periodo', 0.1).value)
        self.altura_obs = float(P('altura_obstaculo', 0.3).value)
        self.altura_max = float(P('altura_max', 0.8).value)
        self.altura_baja = float(P('altura_baja', 0.18).value)
        self.cerca_bajo = float(P('cerca_bajo', 0.8).value)
        self.min_vecinos = int(P('min_vecinos', 3).value)      # 30/10: un punto suelto del L1 no es pared
        self.max_edad_pose = float(P('max_edad_pose', 0.5).value)
        self.max_edad_terreno = float(P('max_edad_terreno', 1.0).value)
        self.args_plan = dict(holgura_min=float(P('holgura_min', 0.05).value),
                              res_campo=float(P('res_campo', 0.04).value),
                              lado_campo=float(P('lado_campo', 4.8).value),
                              sensor_x=float(P('sensorOffsetX', 0.3).value),
                              llegada=float(P('llegada', 0.25).value),
                              # 01/11 (3): pasos justos: sin camino con holgura_min, prueba con esta (lento). 0 = no
                              holgura_angosta=float(P('holgura_angosta', 0.03).value))
        # 01/11: OMNI (planlocal.py): el rumbo lo pone go2_guardian (/go2/rumbo) y el pathFollower omni solo traslada;
        # dirDiffThre_omni tiene que ser el MISMO de ese pathFollower (el launch pasa los dos): la prediccion es lo que hace
        PL.configurar_omni(bool(P('omni', False).value), float(P('dirDiffThre_omni', PL.PF_DIR_OMNI).value))
        self.cuerpo_antes = (PL.R_CIRCULO, PL.CIRC_X[0], -PL.CIRC_X[2])
        self.plan = PlanLocal(**self.args_plan)
        self.vmax = float(P('maxSpeed', 1.0).value)      # el del pathFollower (para predecir lo que va a hacer)
        self.pose = None          # (x, y, yaw) del L1
        self.hist = []            # [(t, cx, cy, yaw)] del centro, ~0.3 s: velocidad de ahora
        self.t_pose = -1e9
        self.terreno = None       # (n, 4)
        self.t_terreno = -1e9
        self.wp = None
        self.ruta = None
        self.create_subscription(PointCloud2, '/terrain_map_go2', self.cb_terreno, QOS_SENSOR)
        self.create_subscription(Odometry, '/state_estimation', self.cb_odom, QOS_SENSOR)
        self.create_subscription(PointStamped, '/way_point', self.cb_way, QOS_RELIABLE)
        self.create_subscription(Path, '/go2/ruta', self.cb_ruta, QOS_RELIABLE)
        self.pub_path = self.create_publisher(Path, '/path', 5)
        self.pub_holgura = self.create_publisher(Float32, '/go2/holgura', 5)
        self.pub_estado = self.create_publisher(String, '/go2/planlocal_estado', 5)
        self.pub_rumbo = self.create_publisher(Float32, '/go2/rumbo', 5)
        self.create_timer(self.periodo, self.ciclo)
        # 31/10 noche: el cuerpo MEDIDO ('go2v2 calibrar-ancho', huella.py): los 3 circulos salen de ahi y se actualizan
        # solos si se vuelve a calibrar. usar_huella:=false = el de antes (0.165 m, centros a +-0.185)
        self.vigia_huella = None
        if bool(P('usar_huella', True).value):
            try:
                from go2_v2 import huella as HU
                self.vigia_huella = HU.Vigia()
                self.revisar_huella()
                self.create_timer(3.0, self.revisar_huella)
            except ImportError:
                self.get_logger().warn('no encuentro go2_v2/huella.py: cuerpo de antes (go2v2 instalar)')
        self.motivo_prev = None
        self.get_logger().info('go2_planlocal listo: 3 circulos, holgura_min %.2f m, camino cortado en la meta, '
                               'para (camino de 1 punto) si no hay camino. %s' % (
                                   self.plan.holgura_min, 'OMNI: esquiva de costado (dirDiffThre omni %.2f)' % PL.PF_DIR_OMNI
                                   if PL.MODO_OMNI else 'sin omni'))

    def ahora(self):
        return time.monotonic()

    def revisar_huella(self):
        p = self.vigia_huella.cambio()
        if p is None:
            return
        if p:
            PL.poner_cuerpo(p['planlocal_r'], p['planlocal_d_frente'], p['planlocal_d_atras'])
        else:
            PL.poner_cuerpo(*self.cuerpo_antes)
        self.plan = PlanLocal(**self.args_plan)      # precalcula los caminos con el cuerpo nuevo
        self.get_logger().info('cuerpo: circulos de %.1f cm, centros a +%.1f / -%.1f cm%s' % (
            100 * PL.R_CIRCULO, 100 * PL.CIRC_X[0], -100 * PL.CIRC_X[2],
            (' (huella: %s)' % p['_texto']) if p else ' (sin huella: el de antes)'))

    def cb_terreno(self, m):
        p = _pc2_a_numpy(m)
        if p is not None:
            self.terreno = p
            self.t_terreno = self.ahora()

    def cb_odom(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.pose = (p.x, p.y, yaw)
        t = self.ahora()
        self.t_pose = t
        if not self.hist or t - self.hist[-1][0] >= 0.02:
            sx = self.plan.sensor_x
            self.hist.append((t, p.x - sx * math.cos(yaw), p.y - sx * math.sin(yaw), yaw))
            self.hist = [h for h in self.hist if t - h[0] <= 0.3]

    def velocidad(self):
        """(avance m/s, giro rad/s) del centro del cuerpo en los ultimos ~0.15-0.3 s (0, 0 si no hay datos)."""
        if len(self.hist) < 2 or self.hist[-1][0] - self.hist[0][0] < 0.1:
            return 0.0, 0.0
        t0, x0, y0, a0 = self.hist[0]
        t1, x1, y1, a1 = self.hist[-1]
        dt = t1 - t0
        v = ((x1 - x0) * math.cos(a1) + (y1 - y0) * math.sin(a1)) / dt
        w = math.atan2(math.sin(a1 - a0), math.cos(a1 - a0)) / dt
        return max(-1.5, min(1.5, v)), max(-2.0, min(2.0, w))

    def cb_way(self, m):
        self.wp = (m.point.x, m.point.y)

    def cb_ruta(self, m):
        if len(m.poses) < 2:
            self.ruta = None
        else:
            self.ruta = np.array([[p.pose.position.x, p.pose.position.y] for p in m.poses], np.float64)

    def ciclo(self):
        # 30/10 noche: SIN META TAMBIEN se publica 'parar' (camino de un punto). El pathFollower de CMU no publica NADA
        # en /cmd_vel hasta recibir su primer /path (pathInit), ni siquiera en modo manual: recien lanzado, sin meta,
        # el control PS4 y el teclado no movian al perro (solo acostar/levantar, que van directo al guardian).
        if self.wp is None or self.pose is None:
            self.publicar(None, {"motivo": "sin_meta" if self.wp is None else "sin_pose", "holgura": 0.0})
            return
        t = self.ahora()
        t0 = time.perf_counter()
        if t - self.t_pose > self.max_edad_pose:
            self.publicar(None, {"motivo": "sin_pose", "holgura": 0.0})
            return
        if self.terreno is None or t - self.t_terreno > self.max_edad_terreno:
            self.publicar(None, {"motivo": "sin_terreno", "holgura": 0.0})
            return
        x, y, yaw = self.pose
        sx = self.plan.sensor_x
        cx, cy = x - sx * math.cos(yaw), y - sx * math.sin(yaw)
        obs = obstaculos_de_terreno(self.terreno, cx, cy, self.altura_obs, self.altura_max, self.altura_baja,
                                    self.cerca_bajo, self.min_vecinos)
        v0, w0 = self.velocidad()
        r = self.plan.calcular(x, y, yaw, obs, self.wp[0], self.wp[1], self.ruta, v0=v0, w0=w0, vmax=self.vmax)
        r["ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        self.publicar(r["camino"] if r["valido"] else None, r)

    def publicar(self, camino, r):
        """camino (k, 3) en 'vehicle' o None = parar (camino de UN punto en el origen, como CMU)."""
        msg = Path()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'vehicle'
        filas = np.zeros((1, 3)) if camino is None else camino
        poses = []
        for xx, yy, a in filas:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x, ps.pose.position.y = float(xx), float(yy)
            ps.pose.orientation.z, ps.pose.orientation.w = math.sin(a * 0.5), math.cos(a * 0.5)
            poses.append(ps)
        msg.poses = poses
        self.pub_path.publish(msg)
        if PL.MODO_OMNI:      # el rumbo para go2_guardian; NaN = ninguno (parado: que no gire)
            self.pub_rumbo.publish(Float32(data=float(r["rumbo"]) if camino is not None and "rumbo" in r else float("nan")))
        if r.get("motivo") not in ("sin_meta", "sin_pose"):   # sin meta no hay holgura que decir (frenaba al PS4)
            self.pub_holgura.publish(Float32(data=float(r.get("holgura", 0.0))))
        est = {k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v)
               for k, v in r.items() if k in ("motivo", "holgura", "largo", "giro", "puede_girar", "dist_meta", "ms",
                                               "giro_rumbo", "modo")}
        self.pub_estado.publish(String(data=json.dumps(est)))
        if r.get("motivo") != self.motivo_prev and r.get("motivo") in ("bloqueado", "sin_avance", "sin_pose",
                                                                      "sin_terreno"):
            self.get_logger().warn("planlocal: quieto (%s)" % r["motivo"])
        self.motivo_prev = r.get("motivo")


def main(args=None):
    rclpy.init(args=args)
    n = NodoPlanLocal()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
