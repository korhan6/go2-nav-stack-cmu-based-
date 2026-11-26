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
    /go2/planlocal_estado std_msgs/String          JSON: motivo, holgura, largo, giro, ms, v_tope, v_motivo
    /go2/v_tope         std_msgs/Float32           18/11 perfil de velocidad (perfil.py) -> guardian. NaN = sin perfil
"""
import json
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped, TwistStamped
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Bool, Float32, String

from go2_v2 import planlocal as PL
from go2_v2.planlocal import PlanLocal, obstaculos_de_terreno
from go2_v2 import perfil as PF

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
        # 10/11 noche: el tope de giro del pathFollower / guardian (launch giro_max): la prediccion tiene que usar el mismo
        gm = math.radians(float(P('giro_max_grados', 60.0).value))
        PL.PF_GIRO_MAX = gm
        PL.RUMBO_GIRO_MAX = min(PL.RUMBO_GIRO_MAX, gm)
        # 10/11 noche: dirDiffThre del pathFollower de siempre (launch dir_esquivar): esquiva en diagonal sin parar a girar
        PL.PF_DIR = float(P('dirDiffThre', PL.PF_DIR).value)
        self.cuerpo_antes = (PL.R_CIRCULO, PL.CIRC_X[0], -PL.CIRC_X[2])
        # 08/11: lo de antes (launch) para volver si se borra un valor de medidas_robot.py (huella.py)
        self.base_med = {'HOLGURA_MIN': self.args_plan['holgura_min'], 'HOLGURA_ANGOSTA': self.args_plan['holgura_angosta'],
                         'OMNI_HOLGURA_EXTRA': PL.OMNI_HOLGURA_EXTRA, 'PASILLO_LADO': PL.PASILLO_LADO,
                         'ALTURA_OBSTACULO': self.altura_obs, 'ALTURA_BAJA': self.altura_baja,
                         'CERCA_BAJO': self.cerca_bajo, 'OBSTACULO_MIN_VECINOS': self.min_vecinos}
        self.plan = PlanLocal(**self.args_plan)
        self.vmax = float(P('maxSpeed', 1.0).value)      # el del pathFollower (para predecir lo que va a hacer)
        # 18/11 PERFIL DE VELOCIDAD (perfil.py): rapido en recta libre y lejos de la meta, sube de a poco, frena con tiempo
        # ante algo adelante, en curvas, pasillos, puertas y cerca de un escalon vuelve a vel_base. perfil:=false = como antes
        self.perfil = None
        if bool(P('perfil', False).value):
            self.perfil = PF.Perfil(vel_max=float(P('vel_max', 0.8).value), v_base=float(P('vel_base', 0.4).value),
                                    v_esquiva=float(P('vel_esquiva', 0.6).value), a_sube=float(P('acel_sube', 0.25).value),
                                    a_meta=float(P('acel_meta', 0.15).value), a_freno=float(P('acel_freno', 0.5).value),
                                    giro_max=gm, d_escalon=float(P('d_escalon', 2.5).value),
                                    alcance=float(P('alcance', 6.0).value),
                                    exigir_visto=bool(P('exigir_visto', True).value))
        self.pub_vtope = self.create_publisher(Float32, '/go2/v_tope', 5)
        # 19/11 noche: la velocidad maxima en vivo (la cruceta del PS4, go2_guardian): nunca mas que el maxSpeed del launch
        self.create_subscription(Float32, '/go2/vel_max', self.cb_vel_max, 2)
        self.pose = None          # (x, y, yaw) del L1
        self.hist = []            # [(t, cx, cy, yaw)] del centro, ~0.3 s: velocidad de ahora
        self.t_pose = -1e9
        self.terreno = None       # (n, 4)
        self.t_terreno = -1e9
        self.t_girando = -1e9      # 19/11: /go2/girando (go2_patas)
        self.wp = None
        self.ruta = None
        self.create_subscription(PointCloud2, '/terrain_map_go2', self.cb_terreno, QOS_SENSOR)
        self.create_subscription(Odometry, '/state_estimation', self.cb_odom, QOS_SENSOR)
        self.create_subscription(PointStamped, '/way_point', self.cb_way, QOS_RELIABLE)
        # 25/11 tarde: meta NUEVA (RViz) -> se olvida el compromiso de direccion / giro del planlocal (es para UNA meta)
        self.create_subscription(PointStamped, '/goal_point', self.cb_meta_nueva, QOS_RELIABLE)
        self.create_subscription(Path, '/go2/ruta', self.cb_ruta, QOS_RELIABLE)
        self.create_subscription(Bool, '/go2/girando', self.cb_girando, 10)     # 19/11
        self.pub_path = self.create_publisher(Path, '/path', 5)
        self.pub_holgura = self.create_publisher(Float32, '/go2/holgura', 5)
        self.pub_estado = self.create_publisher(String, '/go2/planlocal_estado', 5)
        self.pub_rumbo = self.create_publisher(Float32, '/go2/rumbo', 5)
        # 10/11: LUGAR PARA GIRAR (planlocal.buscar_lugar_giro). Trabado 'trabado_s' s (el centro se movio menos de 12 cm y el
        # rumbo menos de 45 grados) con meta: camina DERECHO adelante o en REVERSA (sin girar, a 'lugar_v' m/s, por
        # /go2/cmd_acople: el guardian aplica el freno de cercania tambien para atras) hasta donde el giro cabe holgado.
        self.lugar_on = bool(P('lugar_giro', True).value)
        self.lugar_v = float(P('lugar_v', 0.2).value)
        self.trabado_s = float(P('trabado_s', 5.0).value)
        self.pub_aco = self.create_publisher(TwistStamped, '/go2/cmd_acople', 5)
        self.maniobra = None      # dict: d, x0, y0, t0, t_avance, giro
        # 25/11: mientras go2_aruco maneja un puesto (docking / escalera / salir) NO hay maniobra de 'lugar para girar': el
        # 25/11 16:11 el docking fallo dentro de la caja, la meta (el punto del docking) seguia y esto lo llevo 25 cm en
        # reversa por /go2/cmd_acople
        self.aruco_ocupado = False
        self.t_aruco_libre = -1e9
        self.create_subscription(String, '/go2/aruco', self.cb_aruco, 5)
        self.t_calma = -1e9       # sin buscar lugar hasta aca
        self.hist_trabado = []    # [(t, cx, cy, yaw)] ~trabado_s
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
        if self.perfil is not None:
            self.get_logger().info('PERFIL de velocidad: hasta %.2f m/s en recta libre (sube %.2f m/s2), esquivando %.2f, '
                                   'pasillos / curvas / escalones %.2f' % (self.perfil.vel_max, self.perfil.a_sube,
                                                                           self.perfil.v_esquiva, self.perfil.v_base))

    def ahora(self):
        return time.monotonic()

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
        if p.get('_cuerpo'):
            PL.poner_cuerpo(p['planlocal_r'], p['planlocal_d_frente'], p['planlocal_d_atras'])
        else:
            PL.poner_cuerpo(*self.cuerpo_antes)
        # 08/11: margenes de medidas_robot.py (None = lo del launch)
        med = p.get('_medidas', {})
        v = lambda k: med.get(k, self.base_med[k])
        self.args_plan['holgura_min'] = float(v('HOLGURA_MIN'))
        self.args_plan['holgura_angosta'] = float(v('HOLGURA_ANGOSTA'))
        PL.OMNI_HOLGURA_EXTRA = float(v('OMNI_HOLGURA_EXTRA'))
        PL.PASILLO_LADO = float(v('PASILLO_LADO'))
        self.altura_obs = float(v('ALTURA_OBSTACULO'))
        self.altura_baja = float(v('ALTURA_BAJA'))
        self.cerca_bajo = float(v('CERCA_BAJO'))
        self.min_vecinos = int(v('OBSTACULO_MIN_VECINOS'))
        self.plan = PlanLocal(**self.args_plan)      # precalcula los caminos con el cuerpo nuevo
        self.get_logger().info('cuerpo: circulos de %.1f cm, centros a +%.1f / -%.1f cm%s; holgura %.1f cm (angosta %.1f), '
                               'obstaculo desde %.2f m, %d vecinos' % (
            100 * PL.R_CIRCULO, 100 * PL.CIRC_X[0], -100 * PL.CIRC_X[2],
            (' (%s)' % p['_texto']) if p.get('_cuerpo') else ' (sin huella: el de antes)',
            100 * self.args_plan['holgura_min'], 100 * self.args_plan['holgura_angosta'], self.altura_obs, self.min_vecinos))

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
        return max(-3.5, min(3.5, v)), max(-2.0, min(2.0, w))      # 18/11: hasta 2.5 m/s con el perfil

    def cb_meta_nueva(self, _m):
        p = getattr(self, "plan", None)
        if p is not None:
            p.dir_ant, p.dir_ciclos, p.giro_ciclos, p.giro_signo, p.ultimo = None, 0, 0, 0, None

    def cb_way(self, m):
        nuevo = (m.point.x, m.point.y)
        if self.wp is None or math.hypot(nuevo[0] - self.wp[0], nuevo[1] - self.wp[1]) > 0.3:
            self.hist_trabado = []
        self.wp = nuevo

    # ------------------------------------------------------------------ 10/11: lugar para girar
    def _trabado(self, t, cx, cy, yaw, motivo):
        """True si hace trabado_s s que el centro no se mueve 12 cm ni el rumbo 45 grados (con meta, sin llegar)."""
        if motivo in ("en_meta", "sin_meta", "sin_pose", "sin_terreno"):
            self.hist_trabado = []
            return False
        self.hist_trabado.append((t, cx, cy, yaw))
        self.hist_trabado = [h for h in self.hist_trabado if t - h[0] <= self.trabado_s + 0.5]
        if t - self.hist_trabado[0][0] < self.trabado_s:
            return False
        xs = np.array([h[1] for h in self.hist_trabado])
        ys = np.array([h[2] for h in self.hist_trabado])
        se_movio = np.hypot(xs - cx, ys - cy).max() > 0.12
        a0 = self.hist_trabado[0][3]
        giro = abs(math.atan2(math.sin(yaw - a0), math.cos(yaw - a0)))
        return not se_movio and giro < math.radians(45.0)

    def _orden_aco(self, vx):
        m = TwistStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = 'vehicle'
        m.twist.linear.x = float(vx)
        self.pub_aco.publish(m)

    def _seguir_maniobra(self, t, cx, cy):
        """True mientras la maniobra sigue (ya publico la orden)."""
        mv = self.maniobra
        hecho = math.hypot(cx - mv["x0"], cy - mv["y0"])
        if hecho > mv["mejor"] + 0.02:
            mv["mejor"], mv["t_avance"] = hecho, t
        fin = None
        if hecho >= abs(mv["d"]) - 0.03:
            fin = "llego al lugar (%.2f m): ahora gira" % hecho
        elif t - mv["t_avance"] > 2.5:
            fin = "no avanza (freno?) tras %.2f m" % hecho
        elif t - mv["t0"] > abs(mv["d"]) / max(self.lugar_v, 0.05) * 2.0 + 3.0:
            fin = "tiempo agotado tras %.2f m" % hecho
        if fin:
            self._orden_aco(0.0)
            self.get_logger().warn("lugar para girar: %s" % fin)
            self.maniobra = None
            self.t_calma = t + 6.0
            self.hist_trabado = []
            self.plan.giro_ciclos = 0
            return False
        self._orden_aco(math.copysign(self.lugar_v, mv["d"]))
        return True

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
            if self.maniobra is not None:
                self._orden_aco(0.0)
                self.maniobra = None
            self.publicar(None, {"motivo": "sin_meta" if self.wp is None else "sin_pose", "holgura": 0.0})
            return
        t = self.ahora()
        t0 = time.perf_counter()
        if t - self.t_pose > self.max_edad_pose:
            self.publicar(None, {"motivo": "sin_pose", "holgura": 0.0})
            return
        # 19/11: girando en el sitio FAST-LIO (go2.girar_quieto) no publica nube y el terreno no se renueva: el ultimo sigue
        # valiendo (el centro no se mueve, el mapa esta en el marco del mapa) hasta 8 s. Antes: 'quieto (sin_terreno)' a
        # mitad de cada giro largo (19/11 14:36, 6 veces)
        lim_t = self.max_edad_terreno
        if t - self.t_girando < 0.6:
            lim_t = max(lim_t, 8.0)
        if self.terreno is None or t - self.t_terreno > lim_t:
            self.publicar(None, {"motivo": "sin_terreno", "holgura": 0.0})
            return
        x, y, yaw = self.pose
        sx = self.plan.sensor_x
        cx, cy = x - sx * math.cos(yaw), y - sx * math.sin(yaw)
        obs = obstaculos_de_terreno(self.terreno, cx, cy, self.altura_obs, self.altura_max, self.altura_baja,
                                    self.cerca_bajo, self.min_vecinos)
        if self.maniobra is not None and not self.aruco_ocupado:
            if self._seguir_maniobra(t, cx, cy):
                mv = self.maniobra
                self.publicar(None, {"motivo": "lugar_giro", "holgura": 0.0, "giro": mv["giro"],
                                     "largo": mv["d"], "modo": "reversa" if mv["d"] < 0 else "adelante"})
                return
        v0, w0 = self.velocidad()
        # 18/11: con el perfil, el pathFollower va hasta vel_max pero el guardian lo deja en el tope de ahora: predecir con ese
        vpred = self.vmax if self.perfil is None else min(self.vmax, max(self.perfil.v, abs(v0)))
        r = self.plan.calcular(x, y, yaw, obs, self.wp[0], self.wp[1], self.ruta, v0=v0, w0=w0, vmax=vpred)
        if self.perfil is not None:
            self.aplicar_perfil(t, r, obs, x, y, yaw, cx, cy)
        if self.lugar_on and t >= self.t_calma and not self.aruco_ocupado and \
                time.monotonic() - self.t_aruco_libre > 10.0 and self._trabado(t, cx, cy, yaw, r.get("motivo")):
            L = None
            try:
                L = self.plan.buscar_lugar_giro(x, y, yaw, obs, self.wp[0], self.wp[1], self.ruta)
            except Exception as e:  # noqa: BLE001
                self.get_logger().error("buscar_lugar_giro: %s" % e)
            if L is not None and abs(L["d"]) >= 0.08:
                self.maniobra = dict(d=L["d"], x0=cx, y0=cy, t0=t, t_avance=t, mejor=0.0, giro=L["giro"])
                self.get_logger().warn("TRABADO %.0f s sin poder girar: voy %s %.2f m derecho a un lugar donde el giro de %.0f "
                                       "grados cabe (holgura %.0f cm) y giro ahi" % (
                                           self.trabado_s, "en REVERSA" if L["d"] < 0 else "ADELANTE", abs(L["d"]),
                                           L["giro"], 100 * L["holgura"]))
                self._seguir_maniobra(t, cx, cy)
                self.publicar(None, {"motivo": "lugar_giro", "holgura": float(r.get("holgura", 0.0)),
                                     "giro": L["giro"], "largo": L["d"],
                                     "modo": "reversa" if L["d"] < 0 else "adelante"})
                return
            self.t_calma = t + 5.0
            self.hist_trabado = []
            self.get_logger().warn("TRABADO %.0f s: no encuentro lugar para girar a menos de %.1f m (derecho adelante ni atras)"
                                   % (self.trabado_s, PL.GIRO_LUGAR_MAX))
        r["ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        self.publicar(r["camino"] if r["valido"] else None, r)

    def cb_vel_max(self, m):
        if self.perfil is None:
            return
        v = min(float(m.data), self.vmax)
        if abs(v - self.perfil.vel_max) > 1e-3:
            self.perfil.vel_max = v
            self.get_logger().info("velocidad maxima (cruceta): %.2f m/s" % v)

    def cb_aruco(self, m):
        try:
            ec = (json.loads(m.data) or {}).get("en_curso")
        except (ValueError, AttributeError):
            return
        ocupado = bool(ec) and (ec or {}).get("fase") not in (None, "ir")
        if self.aruco_ocupado and not ocupado:
            self.t_aruco_libre = time.monotonic()
        self.aruco_ocupado = ocupado
        if ocupado and self.maniobra is not None:
            self.maniobra = None
            self.get_logger().warn("lugar para girar: cancelado (go2_aruco maneja el puesto)")

    def cb_girando(self, m):
        """19/11: go2_patas dice que gira en el sitio (FAST-LIO no publica nube mientras tanto: el terreno no se renueva)."""
        if m.data:
            self.t_girando = self.ahora()

    def aplicar_perfil(self, t, r, obs, x, y, yaw, cx, cy):
        """18/11: el tope de velocidad de este ciclo (perfil.py) -> r['v_tope'], r['v_motivo']."""
        try:
            v, mot = PF.del_plan(self.perfil, t, r, obs, self.terreno, self.ruta, self.wp, cx, cy, yaw,
                                 PL.R_CIRCULO + 0.05, PL.CIRC_X[0] + PL.R_CIRCULO, PL.LARGO_MAX)
        except Exception as e:  # noqa: BLE001  un error aca nunca puede dejar al perro sin planificador: tope de siempre
            self.get_logger().error("perfil de velocidad: %s: %s (sin perfil este ciclo)" % (type(e).__name__, e))
            self.perfil.reiniciar()
            v, mot = float("nan"), "error"
        r["v_tope"], r["v_motivo"] = v, mot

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
        if self.perfil is not None:       # 18/11: NaN (sin camino, sin meta...) = el guardian usa su tope de siempre
            vt = r.get("v_tope") if camino is not None else None
            if camino is None:
                self.perfil.reiniciar()
            self.pub_vtope.publish(Float32(data=float(vt) if vt is not None else float("nan")))
        if r.get("motivo") not in ("sin_meta", "sin_pose"):   # sin meta no hay holgura que decir (frenaba al PS4)
            self.pub_holgura.publish(Float32(data=float(r.get("holgura", 0.0))))
        est = {k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v)
               for k, v in r.items() if k in ("motivo", "holgura", "largo", "giro", "puede_girar", "dist_meta", "ms",
                                               "giro_rumbo", "modo", "v_tope", "v_motivo")}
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
