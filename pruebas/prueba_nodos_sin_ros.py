"""Corre los NODOS de go2_v2 (sensores, guardian, herramientas) con un ROS de mentira: atrapa errores
de tipeo, atributos mal escritos y flujos rotos sin tener ROS instalado.
python3 v2/pruebas/prueba_nodos_sin_ros.py"""
import json
import math
import os
import sys
import types

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "..", "ros_ws", "src", "go2_v2"))


# ---------------------------------------------------------------- ROS de mentira
class Msg(object):
    """Mensaje generico: cualquier atributo anidado existe (header.stamp.sec = ...)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        v = Msg()
        self.__dict__[k] = v
        return v


def tipo(nombre):
    return type(nombre, (Msg,), {})


class Reloj(object):
    t = 1000.0                    # hora de la "laptop" (s)

    @classmethod
    def now(cls):
        return types.SimpleNamespace(nanoseconds=int(cls.t * 1e9), to_msg=lambda: Msg(sec=int(cls.t), nanosec=0))


class Pub(object):
    def __init__(self, topico):
        self.topico = topico
        self.salida = []

    def publish(self, m):
        self.salida.append(m)

    def get_subscription_count(self):
        return 1


class Logger(object):
    """01/11 noche: como el de rclpy, una MISMA linea del codigo no puede loguear con niveles distintos ('Logger severity
    cannot be changed between calls': go2_aruco se moria al terminar el docking justo antes de acostarlo)."""

    def __init__(self):
        self.lineas = []
        self.sitios = {}

    def _log(self, nivel):
        def f(txt, **_kw):
            fr = sys._getframe(1)
            sitio = (fr.f_code.co_filename, fr.f_code.co_name, fr.f_lineno)
            n = "warn" if nivel == "warning" else nivel
            if self.sitios.setdefault(sitio, n) != n:
                raise ValueError("Logger severity cannot be changed between calls. (%s:%d %s)" % (
                    os.path.basename(sitio[0]), sitio[2], sitio[1]))
            self.lineas.append((nivel, txt))
        return f

    def __getattr__(self, k):
        if k in ("info", "warn", "warning", "error", "debug"):
            return self._log(k)
        raise AttributeError(k)


class Node(object):
    def __init__(self, nombre):
        self.nombre = nombre
        self.pubs = {}
        self.subs = {}
        self.timers = []
        self.servicios = {}
        self.params = {}
        self._logger = Logger()

    def declare_parameter(self, k, v, *_desc):
        # como rclpy: declarar dos veces el mismo parametro es un error (27/10: go2_terreno se caia por eso)
        declarados = self.__dict__.setdefault("_declarados", set())
        if k in declarados:
            raise RuntimeError("parametro declarado dos veces: %s" % k)
        declarados.add(k)
        return types.SimpleNamespace(value=self.params.get(k, v))

    def create_publisher(self, _t, topico, _qos):
        p = Pub(topico)
        self.pubs[topico] = p
        return p

    def create_subscription(self, _t, topico, cb, _qos, **kw):
        self.subs[topico] = cb
        return None

    def create_timer(self, periodo, cb, **_kw):
        self.timers.append((periodo, cb))

    def create_service(self, _t, nombre, cb, **_kw):
        self.servicios[nombre] = cb

    def create_client(self, _t, nombre, **_kw):
        llamadas = []
        return types.SimpleNamespace(nombre=nombre, llamadas=llamadas, service_is_ready=lambda: True,
                                     call_async=lambda r: llamadas.append(r))

    def get_logger(self):
        return self._logger

    def get_clock(self):
        return Reloj

    def destroy_node(self):
        pass


def instalar_ros_falso():
    m = {}
    for nombre in ("rclpy", "rclpy.node", "rclpy.qos", "rclpy.callback_groups", "rclpy.executors",
                   "sensor_msgs", "sensor_msgs.msg", "std_msgs", "std_msgs.msg", "std_srvs", "std_srvs.srv",
                   "geometry_msgs", "geometry_msgs.msg", "nav_msgs", "nav_msgs.msg", "unitree_api",
                   "unitree_api.msg", "unitree_go", "unitree_go.msg", "rclpy.serialization"):
        m[nombre] = types.ModuleType(nombre)
        sys.modules[nombre] = m[nombre]
    m["rclpy.node"].Node = Node
    q = m["rclpy.qos"]
    q.QoSProfile = lambda **kw: kw
    q.HistoryPolicy = types.SimpleNamespace(KEEP_LAST=1)
    q.ReliabilityPolicy = types.SimpleNamespace(BEST_EFFORT=2, RELIABLE=1)
    q.DurabilityPolicy = types.SimpleNamespace(VOLATILE=2, TRANSIENT_LOCAL=1)
    q.qos_profile_sensor_data = {}
    m["rclpy.callback_groups"].MutuallyExclusiveCallbackGroup = object
    m["rclpy.executors"].MultiThreadedExecutor = object
    for mod, tipos in (("sensor_msgs.msg", ("Imu", "PointCloud2", "PointField", "Joy", "JointState")),
                       ("std_msgs.msg", ("String", "Int8", "Bool", "Empty", "Float32")), ("std_srvs.srv", ("Trigger",)),
                       ("geometry_msgs.msg", ("TwistStamped", "PointStamped", "PoseStamped", "Vector3Stamped")),
                       ("nav_msgs.msg", ("Odometry", "Path")), ("unitree_api.msg", ("Request", "Response")),
                       ("unitree_go.msg", ("LowState", "SportModeState"))):
        for t in tipos:
            setattr(m[mod], t, tipo(t))
    m["rclpy.serialization"].deserialize_message = lambda d, t: d
    m["std_msgs.msg"].Float32 = tipo("Float32")
    m["rclpy"].init = lambda *a, **k: None
    m["rclpy"].ok = lambda: True
    m["rclpy"].try_shutdown = lambda: None
    m["rclpy"].spin_once = lambda *a, **k: None


instalar_ros_falso()
from go2_v2 import guardian as G  # noqa: E402
from go2_v2 import sensores as S  # noqa: E402
from go2_v2.guardian_logica import API_MOVE, API_STANDDOWN, API_STOPMOVE, BOTON  # noqa: E402


class Mono(object):
    t = 0.0


def mono():
    return Mono.t


def nube_l1(st_perro, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    dt = np.dtype({"names": ["x", "y", "z", "intensity", "ring", "time"],
                   "formats": [np.float32] * 4 + [np.uint16, np.float32],
                   "offsets": [0, 4, 8, 12, 16, 20], "itemsize": 32})
    a = np.zeros(n, dt)
    a["x"], a["y"], a["z"] = (rng.uniform(-3, 3, n) for _ in range(3))
    a["time"] = np.linspace(0, 0.09, n)
    m = Msg()
    m.header.stamp.sec, m.header.stamp.nanosec = int(st_perro), int(round((st_perro % 1) * 1e9))
    m.height, m.width, m.point_step, m.row_step = 1, n, 32, 32 * n
    m.is_bigendian, m.is_dense = False, True
    m.fields = [Msg(name=k, offset=o, datatype=7 if k != "ring" else 4, count=1)
                for k, o in zip(dt.names, [0, 4, 8, 12, 16, 20])]
    import array
    b = array.array("B")
    b.frombytes(a.tobytes())
    m.data = b
    return m


ACEL_L1 = [(0.1, 0.0, -9.8)]           # lo que mide el acelerometro del L1 (crudo); probar_sensores lo cambia


def imu(st_perro, giro=(0.01, 0.02, 0.03)):
    m = Msg()
    m.header.stamp.sec, m.header.stamp.nanosec = int(st_perro), int(round((st_perro % 1) * 1e9))
    m.orientation.x, m.orientation.y, m.orientation.z, m.orientation.w = 0.0, 0.0, 0.0, 1.0
    m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = giro
    m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = ACEL_L1[0]
    return m


def lowstate(roll, pitch, yaw=0.3):
    """Bytes CDR de unitree_go/LowState con la IMU del cuerpo (lo que lee go2_v2/gravedad.py)."""
    import struct
    from go2_v2 import transformacion as T
    x, y, z, w = T.quat_desde_euler(roll, pitch, yaw)
    b = bytearray(300)
    struct.pack_into("<4f", b, 28, w, x, y, z)
    struct.pack_into("<3f", b, 68, roll, pitch, yaw)
    return bytes(b)


def correr_sensores(n, segundos, cuerpo=True, perro0=500.0, k0=0):
    nube, cb_imu = n.subs["/utlidar/cloud"], n.subs["/utlidar/imu"]
    desfase_real = 3.5                     # el perro va 3.5 s atrasado
    perro = perro0
    for k in range(k0, k0 + int(segundos / 0.004)):   # IMU a 250 Hz, nube a 10 Hz
        perro += 0.004
        Reloj.t = perro + desfase_real + 0.002 + (0.05 if k % 7 == 0 else 0.0)   # latencias variables
        Mono.t = k * 0.004
        if cuerpo and k % 2 == 0:
            n.subs["/lowstate"](lowstate(0.05, -0.03))
        cb_imu(imu(perro))
        if k % 25 == 0:
            nube(nube_l1(perro - 0.1, seed=k))
    return perro, desfase_real


def probar_sensores():
    S.time.monotonic = mono
    from go2_v2 import transformacion as T
    # 1) NIVELADO (por defecto), con la IMU del cuerpo: Point-LIO recibe la gravedad
    n = S.Sensores()
    # el L1 mide la gravedad como la ve montado (su rotacion) MAS un sesgo que la inclina ~6.5 grados (lo del 31/10 13:28)
    A = np.stack([T.imu_ejes_cmu(e) for e in np.eye(3)], 1)              # crudo -> ejes de CMU (lineal)
    up = T.arriba_de_rpy(0.05, -0.03)
    a_body = 9.81 * up + np.array([1.1, 0.2, 0.0])
    ACEL_L1[0] = tuple(np.linalg.solve(A, n.calib["rot_imu"].T @ a_body))
    # (sensores reusa el mensaje para Point-LIO despues de publicarlo: rclpy ya lo serializo; aca se copia al publicar)
    acel_raw = []
    n.pubs["/utlidar/transformed_raw_imu"].publish = lambda m: acel_raw.append(
        np.array([m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z]))
    assert "/lowstate" in n.subs and "/lf/lowstate" in n.subs
    perro, desfase_real = correr_sensores(n, 1.2)
    # perro quieto: la IMU no sale hasta medir el sesgo del giro (~1.5 s quieto)
    assert not n.pubs["/utlidar/transformed_imu"].salida and not n.sesgo.listo()
    perro, desfase_real = correr_sensores(n, 1.6, perro0=perro, k0=300)
    assert n.sesgo.listo()
    g = n.pubs["/utlidar/transformed_imu"].salida[-1].angular_velocity
    assert math.sqrt(g.x ** 2 + g.y ** 2 + g.z ** 2) < 0.01, (g.x, g.y, g.z)     # el sesgo del L1 quieto, restado
    pub_nube = n.pubs["/utlidar/transformed_cloud"].salida
    pub_imu = n.pubs["/utlidar/transformed_imu"].salida
    assert n.desfase_ns is not None
    assert abs(n.desfase_ns * 1e-9 - (desfase_real + 0.002)) < 1e-6, n.desfase_ns   # el minimo, no la 1a
    assert pub_imu and pub_nube, (len(pub_imu), len(pub_nube))
    assert n.grav.estado == "go2", n.grav.estado
    a = pub_imu[-1].linear_acceleration
    v = np.array([a.x, a.y, a.z])
    # modo 'inicio' (por defecto): la DIRECCION de la gravedad, con modulo minimo (dinamica como CMU)
    assert abs(np.linalg.norm(v) - S.EPS) < 1e-9 and T.angulo(v, T.arriba_de_rpy(0.05, -0.03)) < 0.01, v
    # 31/10 13:50: la IMU que va a FAST-LIO (raw) sale con la vertical de la IMU del CUERPO (el sesgo del acelerometro
    # del L1 medido en el rato quieto del arranque): si no, FAST-LIO arranca inclinado y el mapa sale torcido
    vr = acel_raw[-1]
    sin_corr = n.calib["rot_imu"] @ T.imu_ejes_cmu(ACEL_L1[0])
    assert n.sesgo_acel.motivo == "corregido", n.sesgo_acel.estado()
    assert T.angulo(vr, T.arriba_de_rpy(0.05, -0.03)) < 0.2, (vr, T.angulo(vr, T.arriba_de_rpy(0.05, -0.03)))
    assert abs(np.linalg.norm(vr) - np.linalg.norm(sin_corr)) < 1e-6
    # 31/10 tarde: /go2/arriba = la vertical de la IMU del cuerpo en ejes 'body', con la hora de la laptop (FAST-LIO go2.arriba)
    arr = n.pubs["/go2/arriba"].salida
    assert len(arr) > 100 and arr[-1].header.frame_id == "body"
    ua = np.array([arr[-1].vector.x, arr[-1].vector.y, arr[-1].vector.z])
    assert T.angulo(ua, n.calib["rot_cuerpo"] @ T.arriba_de_rpy(0.05, -0.03)) < 1e-6 and abs(np.linalg.norm(ua) - 1) < 1e-9
    assert abs(arr[-1].header.stamp.sec - int(Reloj.t)) <= 1
    print("sensores: acelerometro del L1 corregido %.1f grados -> %.2f contra la IMU del cuerpo" % (
        T.angulo(sin_corr, T.arriba_de_rpy(0.05, -0.03)), T.angulo(vr, T.arriba_de_rpy(0.05, -0.03))))
    ACEL_L1[0] = (0.1, 0.0, -9.8)
    # sellos crecientes y en hora de la laptop
    sts = [m.header.stamp.sec + m.header.stamp.nanosec * 1e-9 for m in pub_imu]
    assert all(b > a for a, b in zip(sts, sts[1:]))
    assert abs(sts[-1] - (perro + desfase_real + 0.002)) < 1e-3
    c = pub_nube[-1]
    assert c.header.frame_id == "body" and len(c.data) == c.width * c.point_step and c.width > 0
    # IMU repetida o atrasada: se descarta
    antes = len(pub_imu)
    n.subs["/utlidar/imu"](imu(perro))
    n.subs["/utlidar/imu"](imu(perro - 0.5))
    assert len(pub_imu) == antes
    # el reloj del perro salta (reiniciado): error en el log
    Reloj.t += 0.004
    n.subs["/utlidar/imu"](imu(10.0))
    assert any(niv == "error" and "SALTO" in t for niv, t in n.get_logger().lineas)
    # inclinacion del mapa: con la pose del SLAM nivelada con la gravedad -> ~0
    from go2_v2 import transformacion as T2
    od = Msg()
    q = T2.quat_desde_euler(0.05, -0.03, 0.3)
    od.pose.pose.orientation.x, od.pose.pose.orientation.y, od.pose.pose.orientation.z, od.pose.pose.orientation.w = q
    n.subs["/state_estimation"](od)
    for _, cb in n.timers:
        cb()
    est = json.loads(n.pubs["/go2/sensores_estado"].salida[-1].data)
    assert est["desfase_s"] is not None and est["nivel"]["fuente"] == "go2", est
    assert est["nivel"]["mapa_inclinado"] < 0.5, est["nivel"]
    print("sensores nivelado: desfase %.3f s, %d nubes, %d imu, gravedad del cuerpo, mapa %.1f grados" % (
        n.desfase_ns * 1e-9, len(pub_nube), len(pub_imu), est["nivel"]["mapa_inclinado"]))
    # 2) sin /lowstate: retiene la IMU hasta 'espera_cuerpo_s' y despues usa el acelerometro del L1
    Reloj.t = 1000.0
    n2 = S.Sensores()
    correr_sensores(n2, 2.0, cuerpo=False)
    assert not n2.pubs["/utlidar/transformed_imu"].salida, "no tiene que publicar IMU sin saber la gravedad"
    correr_sensores(n2, 4.0, cuerpo=False, perro0=502.0, k0=500)
    assert n2.grav.estado == "l1" and n2.pubs["/utlidar/transformed_imu"].salida
    a = n2.pubs["/utlidar/transformed_imu"].salida[-1].linear_acceleration
    assert abs(math.sqrt(a.x ** 2 + a.y ** 2 + a.z ** 2) - S.EPS) < 1e-9, (a.x, a.y, a.z)
    print("sensores sin /lowstate: espera 3 s y sigue con la vertical del acelerometro del L1")
    # 3) nivelar:=false -> como CMU (aceleracion en cero)
    Reloj.t = 1000.0
    orig = Node.__init__

    def init(self, nombre):
        orig(self, nombre)
        self.params = {"nivelar": False}
    Node.__init__ = init
    try:
        n3 = S.Sensores()
    finally:
        Node.__init__ = orig
    correr_sensores(n3, 1.2, cuerpo=False)
    a = n3.pubs["/utlidar/transformed_imu"].salida[-1].linear_acceleration
    assert (a.x, a.y, a.z) == (0.0, 0.0, 0.0) and n3.grav is None
    print("sensores nivelar:=false: como CMU (aceleracion en cero)")


def probar_guardian():
    G.time.monotonic = mono
    Mono.t = 100.0
    Reloj.t = 2000.0
    n = G.NodoGuardian()
    req = n.pubs["/api/sport/request"].salida
    assert req and req[0].header.identity.api_id == API_STOPMOVE           # StopMove al arrancar
    lazo = [cb for p, cb in n.timers if abs(p - 0.02) < 1e-9][0]

    def cmd(vx, edad=0.1):
        m = Msg()
        st = Reloj.t - edad
        m.header.stamp.sec, m.header.stamp.nanosec = int(st), int(round((st % 1) * 1e9))
        m.twist.linear.x, m.twist.linear.y, m.twist.angular.z = vx, 0.0, 0.0
        n.subs["/cmd_vel"](m)

    def correr(seg, vx=None, terreno=True):
        for _ in range(int(round(seg / 0.02))):
            Mono.t += 0.02
            Reloj.t += 0.02
            if terreno:
                n.subs["/terrain_map"](b"\x00")
                n.subs["/registered_scan"](b"\x00")
            if vx is not None:
                cmd(vx)
            lazo()

    del req[:]
    correr(1.0, vx=0.5)                       # con suavizado llega a 0.5 m/s en ~0.6 s (rampa)
    apis = [r.header.identity.api_id for r in req]
    assert apis.count(API_MOVE) >= 40, apis
    assert json.loads(req[0].parameter)["x"] < 0.05                     # arranca suave
    assert json.loads(req[-1].parameter) == {"x": 0.5, "y": 0.0, "z": 0.0}
    # el planificador se calla -> StopMove
    del req[:]
    correr(0.6)
    assert API_STOPMOVE in [r.header.identity.api_id for r in req]
    # el control CONECTADO pero quieto (joy_node manda 20 Hz igual) NO borra un freno de seguridad
    n.g.vueltas = "da vueltas (prueba)"
    quieto = Msg()
    quieto.header.frame_id = "joy"
    quieto.axes = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    quieto.buttons = [0] * 13
    for _ in range(5):
        n.subs["/joy"](quieto)
    assert n.g.vueltas is not None
    mueve = Msg()
    mueve.header.frame_id = "joy"
    mueve.axes = [0.0, 0.6, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0]
    mueve.buttons = [0] * 13
    n.subs["/joy"](mueve)                                   # moverlo si: es una orden nueva
    assert n.g.vueltas is None
    n.subs["/joy"](quieto)
    # /go2/llegada de go2_metas llega al guardian
    ll = Msg()
    ll.data = json.dumps({"d": 0.3, "llego": True})
    n.subs["/go2/llegada"](ll)
    assert n.g.meta_llego and abs(n.g.meta_dist - 0.3) < 1e-9
    ll.data = json.dumps({"d": None, "llego": False})
    n.subs["/go2/llegada"](ll)
    assert not n.g.meta_llego
    # joy de RViz / go2v2: ignorado; joy del control: SHARE + CRUZ = acostar
    j = Msg()
    j.header.frame_id = "goalpoint_tool"
    j.buttons = [0] * 13
    j.buttons[BOTON["share"]] = 1
    j.buttons[BOTON["cruz"]] = 1
    j.axes = [0.0] * 8
    n.subs["/joy"](j)
    assert not n.g.acostado
    j.header.frame_id = "joy"
    j.buttons = [0] * 13
    j.buttons[BOTON["share"]] = 1
    n.subs["/joy"](j)
    j2 = Msg()
    j2.header.frame_id = "joy"
    j2.axes = [0.0] * 8
    j2.buttons = list(j.buttons)
    j2.buttons[BOTON["cruz"]] = 1
    n.subs["/joy"](j2)
    assert n.g.acostado
    del req[:]
    correr(1.0, vx=0.5)
    apis = [r.header.identity.api_id for r in req]
    assert API_STANDDOWN in apis and API_MOVE not in apis, apis
    # /stop a CMU mientras esta acostado
    assert n.pubs["/stop"].salida and n.pubs["/stop"].salida[-1].data == 15
    # servicio levantar
    res = n.servicios["/go2/levantar"](None, Msg())
    assert res.success and not n.g.acostado
    assert n.servicios["/go2/slam_reiniciado"](None, Msg()).success
    correr(3.5, vx=0.5)
    assert n.pubs["/stop"].salida[-1].data == 0
    for p, cb in n.timers:
        if p != 0.02:
            cb()
    est = json.loads(n.pubs["/go2/guardian_estado"].salida[-1].data)
    assert "parado_por" in est and "edad_odom_s" in est and "lidar_hace_s" in est
    # sin nube del lidar (Point-LIO solo con IMU): no camina aunque el terreno siga llegando
    for _ in range(40):
        Mono.t += 0.02
        Reloj.t += 0.02
        n.subs["/terrain_map"](b"\x00")
        cmd(0.5)
        lazo()
    del req[:]
    for _ in range(10):
        Mono.t += 0.02
        Reloj.t += 0.02
        n.subs["/terrain_map"](b"\x00")
        cmd(0.5)
        lazo()
    assert API_MOVE not in [r.header.identity.api_id for r in req], "camina sin lidar"
    assert "lidar" in (n.g.motivo_parada or "")
    # FRENO DE CERCANIA: el nodo pasa el mapa de terreno al marco del cuerpo (perro en (5, 2) mirando a +y)
    import array
    n.pose_lidar = (5.0, 2.0, math.pi / 2)                      # centro del cuerpo: (5.0, 1.7)
    pts = np.array([[5.0, 2.2, 0.0, 0.5],                       # 0.5 m delante del centro, 50 cm de alto: SI
                    [5.0, 2.2, 0.0, 0.1],                       # muy bajo: no
                    [5.0, 2.3, 0.0, 1.5],                       # 'pared sin datos' de CMU: no
                    [5.0, 3.9, 0.0, 0.5]], np.float32)          # a 2.2 m: no
    t = Msg()
    t.width, t.height, t.point_step = len(pts), 1, 16
    t.fields = [Msg(name=k, offset=o) for k, o in zip(("x", "y", "z", "intensity"), (0, 4, 8, 12))]
    b = array.array("B")
    b.frombytes(pts.tobytes())
    t.data = b
    n.terreno_raw = t
    n.revisar_cerca()
    o = n.g.obs_cuerpo
    assert o.shape == (1, 2) and abs(o[0, 0] - 0.5) < 1e-5 and abs(o[0, 1]) < 1e-5, o
    # 30/10: el freno tambien mira la nube del L1 en el CUERPO (sin SLAM ni zona ciega): piso de la misma nube,
    # puntos sueltos (fantasmas del domo) fuera
    piso = [[x, y, -0.25] for x in np.arange(-0.2, 0.9, 0.05) for y in np.arange(-0.6, 0.6, 0.05)]
    pared = [[0.25, y, z] for y in np.arange(-0.3, 0.3, 0.02) for z in np.arange(-0.25, 0.12, 0.02)]
    suelto = [[0.1, 0.4, 0.1]]
    nb = np.array(piso + pared + suelto, np.float32)
    c = Msg()
    c.width, c.height, c.point_step = len(nb), 1, 12
    c.fields = [Msg(name=k, offset=o) for k, o in zip(("x", "y", "z"), (0, 4, 8))]
    b2 = array.array("B")
    b2.frombytes(nb.tobytes())
    c.data = b2
    n.cb_scan(c)
    o = n._obstaculos_nube(0.25)
    assert len(o) and np.all(np.abs(o[:, 0] - 0.55) < 0.02), o          # la pared 0.55 m delante del centro
    assert abs(n.piso_nube + 0.25) < 0.02, n.piso_nube
    n.revisar_cerca()                                                    # mapa + nube juntos al guardian
    assert len(n.g.obs_cuerpo) > 1
    print("guardian: Move/StopMove, joy ajenos ignorados, acostar/levantar, /stop a CMU, freno, estado %s" % sorted(est))


def probar_herramientas(tmp):
    from go2_v2 import herramientas as H
    H.ARCHIVO = os.path.join(tmp, "puntos.yaml")
    H.time.monotonic = mono
    creados = []
    orig = H.Herramientas.__init__

    def init(self):
        orig(self)
        creados.append(self)
        o = Msg()
        o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = 1.5, -2.0, 0.3
        o.pose.pose.orientation.x = o.pose.pose.orientation.y = o.pose.pose.orientation.z = 0.0
        o.pose.pose.orientation.w = 1.0
        o.header.stamp.sec, o.header.stamp.nanosec = int(Reloj.t), 0
        self.subs["/state_estimation"](o)
    H.Herramientas.__init__ = init

    def girar(self, seg, hasta=None):
        Mono.t += seg
        return hasta() if hasta else False
    H.Herramientas.girar = girar
    sys.argv = ["x", "guardar", "cocina"]
    assert H.main() == 0
    assert H.leer_puntos() == {"cocina": (1.5, -2.0)}
    assert H.leer_rumbos() == {"cocina": 0.0}              # 01/11 tarde (3): tambien hacia donde miraba
    sys.argv = ["x", "ir", "cocina"]
    assert H.main() == 0
    n = creados[-1]
    g = n.pubs["/goal_point"].salida
    assert g and g[-1].point.x == 1.5 and g[-1].header.frame_id == "map"
    assert n.pubs["/joy"].salida[-1].axes[2] == -1.0 and n.pubs["/joy"].salida[-1].header.frame_id == "go2v2"
    sys.argv = ["x", "ir", "3", "4"]
    assert H.main() == 0
    sys.argv = ["x", "ir", "nada"]
    assert H.main() == 1
    sys.argv = ["x", "parar"]
    assert H.main() == 0
    assert creados[-1].pubs["/joy"].salida[-1].axes[2] == 0.0
    sys.argv = ["x", "borrar", "cocina"]
    assert H.main() == 0 and H.leer_puntos() == {}
    print("herramientas: guardar / ir NOMBRE / ir X Y / parar / borrar")


def probar_fantasmas_y_mapa(tmp):
    from go2_v2 import fantasmas as F
    from go2_v2 import mapa as MP
    n = F.Fantasmas()
    sal = n.pubs["/registered_scan_limpia"].salida
    # sin odometria todavia: pasa todo tal cual
    nube = nube_l1(10.0, n=500, seed=1)
    n.subs["/registered_scan"](nube)
    assert sal[-1] is nube
    odo = Msg()
    odo.pose.pose.position.x, odo.pose.pose.position.y, odo.pose.pose.position.z = 0.0, 0.0, 0.4
    n.subs["/state_estimation"](odo)
    rng = np.random.default_rng(3)
    for k in range(6):
        m = nube_l1(10.0 + 0.1 * k, n=500, seed=1)              # lo mismo cada vez: es "real"
        a = np.frombuffer(bytes(m.data), np.uint8).reshape(500, 32).copy()
        fant = rng.uniform(0.5, 1.5, (1, 3)).astype(np.float32)
        a[-1, 0:12] = fant.view(np.uint8)                       # el ultimo punto: un fantasma suelto
        import array
        b = array.array("B")
        b.frombytes(a.tobytes())
        m.data = b
        n.subs["/registered_scan"](m)
    out = sal[-1]
    assert out.width < 500 and len(out.data) == out.width * out.point_step, out.width
    assert out.header is m.header and out.fields is m.fields
    for _, cb in n.timers:
        cb()
    est = json.loads(n.pubs["/go2/fantasmas_estado"].salida[-1].data)
    assert est["fantasmas"] >= 1 and est["activo"]

    home = os.environ.get("HOME")
    os.environ["HOME"] = tmp               # la sesion del mapa HD se graba en ~/.go2_v2/sesiones
    try:
        mp = MP.Mapa()
    finally:
        os.environ["HOME"] = home
    mp.carpeta = tmp
    for k in range(6):
        mp.subs["/registered_scan"](nube_l1(5.0 + k, n=300, seed=0))     # lo mismo visto en 6 nubes: queda
    mp.subs["/registered_scan"](nube_l1(9.0, n=300, seed=7))             # visto una sola vez: no
    od = Msg()
    od.pose = Msg()
    od.pose.pose = Msg()
    od.pose.pose.position = Msg()
    od.pose.pose.position.z = 0.0
    mp.subs["/state_estimation"](od)
    for _, cb in mp.timers:
        cb()
    pm = mp.pubs["/go2/mapa"].salida[-1]
    assert pm.width > 0 and len(pm.data) == 12 * pm.width
    assert len(mp.m.puntos()) > len(mp.m.puntos(min_vistas=5))
    pp = mp.pubs["/go2/mapa_paredes"].salida[-1]
    assert pp.width <= pm.width
    res = mp.servicios["/go2/guardar_mapa"](None, Msg())
    assert res.success and os.path.exists(res.message.split("-> ")[1].split(" (")[0]), res.message
    assert os.path.exists(os.path.join(os.path.dirname(res.message.split("-> ")[1].split(" (")[0]), "mapa_ultimo.pcd"))
    # 31/10 SESION para el mapa HD: nube + pose del SLAM con la misma marca -> se guarda en el marco del cuerpo
    ses0 = mp.grab.carpeta
    assert ses0.startswith(tmp) and os.path.exists(os.path.join(ses0, "info.json")), ses0
    for k in range(40):
        st = 20.0 + 0.1 * k
        o = Msg()
        o.header.stamp.sec, o.header.stamp.nanosec = int(st), int(round((st % 1) * 1e9))
        o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = 1.0 + 0.01 * k, 2.0, 0.3
        o.pose.pose.orientation.x, o.pose.pose.orientation.y = 0.0, 0.0
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(0.25), math.cos(0.25)    # 30 grados
        nb = nube_l1(st, n=200, seed=k)
        if k % 2:
            mp.subs["/registered_scan"](nb)
            mp.subs["/state_estimation"](o)
        else:
            mp.subs["/state_estimation"](o)
            mp.subs["/registered_scan"](nb)
    mp.grab.cerrar()
    from go2_v2 import sesion as SES
    S = SES.leer_sesion(ses0)
    assert len(S["t"]) == 40, len(S["t"])
    a0 = np.frombuffer(bytes(nube_l1(20.0, n=200, seed=0).data), np.uint8).reshape(200, 32)
    xyz0 = np.ascontiguousarray(a0[:, :12]).view(np.float32).reshape(200, 3).astype(np.float64)
    vuelta = SES.nube(S, 0) @ S["R"][0].T + S["pos"][0]             # cuerpo -> mapa otra vez
    assert np.abs(vuelta - xyz0).max() < 0.002, np.abs(vuelta - xyz0).max()
    res = mp.servicios["/go2/borrar_mapa"](None, Msg())
    assert mp.grab.carpeta != ses0 and os.path.exists(os.path.join(ses0, "trozo_00000.npz"))
    # el mapa HD de la sesion actual aparece -> se publica en /go2/mapa_hd
    os.makedirs(os.path.join(mp.grab.carpeta, "hd"))
    from go2_v2.filtros import escribir_pcd
    escribir_pcd(os.path.join(mp.grab.carpeta, "hd", "mapa_hd_rviz.pcd"), xyz0)
    mp.revisar_hd()
    assert mp.pubs["/go2/mapa_hd"].salida[-1].width == 200
    mp.revisar_hd()
    assert len(mp.pubs["/go2/mapa_hd"].salida) == 1                    # no lo vuelve a mandar si no cambio
    res = mp.servicios["/go2/guardar_mapa"](None, Msg())
    assert not res.success
    # CALIBRACION guardada ('go2v2 calibrar-fantasmas'): la toma al arrancar y al recargar
    arch = os.path.join(tmp, "fantasmas.yaml")
    n.archivo = arch
    assert not n.cargar_calibracion() and n.f.min_puntos == 2             # sin calibracion: lo del launch
    with open(arch, "w") as f:
        f.write("# prueba\nventana: 0.75\nmin_puntos: 3\nguarda_real: 0.99\nquita_fantasmas: 0.98\n")
    res = n.servicios["/go2/fantasmas_recargar"](None, Msg())
    assert res.success and n.f.min_puntos == 3 and n.f.ventana == 0.75, res.message
    for _, cb in n.timers:
        cb()
    est2 = json.loads(n.pubs["/go2/fantasmas_estado"].salida[-1].data)
    assert est2["calibrado"] and est2["min_puntos"] == 3
    with open(arch, "w") as f:
        f.write("esto: [no es yaml valido")
    assert not n.cargar_calibracion() and n.f.min_puntos == 3                # archivo roto: no se cae
    print("fantasmas: %d fantasmas sacados, nube intacta, calibracion; mapa: publica, guarda .pcd, borra" % est["fantasmas"])


def probar_modelo():
    from go2_v2 import modelo as M
    M.time.monotonic = mono
    Mono.t = 50.0
    n = M.Modelo()
    pub = n.pubs["/joint_states"].salida
    for _, cb in n.timers:
        cb()
    assert pub and pub[-1].position == M.DE_PIE and len(pub[-1].name) == 12   # sin perro: de pie
    # con el perro (si unitree_go existe se suscribe; aca se simula el callback)
    low = Msg()
    low.motor_state = [Msg(q=0.1 * (i + 1)) for i in range(20)]
    Mono.t += 0.1
    n.cb_low(low)
    assert abs(pub[-1].position[11] - 1.2) < 1e-9
    print("modelo: de pie sin datos, angulos reales con /lf/lowstate")


def probar_terreno_y_escaleras():
    """go2_terreno (nube del mapa -> /terrain_map + /go2/escalera) y go2_escaleras (-> /go2/cmd_escalera)."""
    import array
    import importlib
    TN = importlib.import_module("go2_v2.terreno_nodo")
    EN = importlib.import_module("go2_v2.escaleras")
    EN.time.monotonic = mono
    n = TN.NodoTerreno()
    # nube del mapa: piso + escalera que baja a 0.6 m del centro del cuerpo (L1 en x = 0.3, 36 cm de alto), solo lo
    # que el L1 ve de verdad (31/10: el borde tapa el comienzo de cada escalon; con el borde a 1 m, todos)
    from prueba_terreno import visibles
    xs, ys = np.meshgrid(np.arange(-1.5, 0.6, 0.04), np.arange(-1.2, 1.2, 0.04))
    pts = [np.c_[xs.ravel(), ys.ravel(), np.zeros(xs.size)]]
    for k in range(1, 6):
        xa = 0.6 + 0.28 * (k - 1)
        xs, ys = np.meshgrid(np.arange(xa, xa + 0.28, 0.04), np.arange(-0.6, 0.6, 0.04))
        pts.append(np.c_[xs.ravel(), ys.ravel(), np.full(xs.size, -0.17 * k)])
    p = visibles(np.concatenate(pts), (0.3, 0.0, 0.36)).astype(np.float32)
    m = Msg()
    m.header.stamp.sec, m.header.stamp.nanosec = 100, 0
    m.height, m.width, m.point_step = 1, len(p), 12
    m.fields = [Msg(name=k, offset=o, datatype=7, count=1) for k, o in (("x", 0), ("y", 4), ("z", 8))]
    b = array.array("B")
    b.frombytes(p.tobytes())
    m.data = b
    od = Msg()
    od.pose.pose.position.x, od.pose.pose.position.y, od.pose.pose.position.z = 0.3, 0.0, 0.36
    od.pose.pose.orientation.x = od.pose.pose.orientation.y = od.pose.pose.orientation.z = 0.0
    od.pose.pose.orientation.w = 1.0
    for k in range(3):                      # la escalera vale vista en 3 nubes seguidas
        m.header.stamp.sec, m.header.stamp.nanosec = 100, k * 100_000_000
        n.subs["/state_estimation"](od)
        n.subs["/registered_scan"](m)
    tm = n.pubs["/terrain_map"].salida[-1]
    assert tm.header.frame_id == "map" and tm.point_step == 16 and tm.width > 0
    esc = json.loads(n.pubs["/go2/escalera"].salida[-1].data)
    assert esc["tipo"] == "bajada", esc
    for _, cb in n.timers:
        cb()
    est = json.loads(n.pubs["/go2/terreno_estado"].salida[-1].data)
    assert est["nubes"] == 3 and "bordes" in est and est["escaleras"] == 1, est
    # go2_escaleras: con la bajada a la vista y un pedido de bajar, arranca la maniobra
    Mono.t = 500.0
    e = EN.NodoEscaleras()
    e.subs["/state_estimation"](od)
    from std_msgs.msg import String
    e.subs["/go2/escalera"](String(data=json.dumps(esc)))
    res = e.servicios["/go2/bajar_escalera"](None, Msg())
    assert res.success
    for _, cb in e.timers:
        cb()
    assert e.e.estado == "acercar", e.e.estado
    assert e.pubs["/go2/cmd_escalera"].salida, "tiene que mandar la orden de la maniobra"
    # el joystick del PS4 quieto (gatillos sueltos = 1.0) NO cancela; un stick si
    quieto = Msg(axes=[0.0, 0.0, 1.0, 0.0, 0.0, 1.0], buttons=[0] * 11)
    quieto.header.frame_id = ""
    e.subs["/joy"](quieto)
    assert e.e.estado == "acercar"
    stick = Msg(axes=[0.0, 0.5, 1.0, 0.0, 0.0, 1.0], buttons=[0] * 11)
    stick.header.frame_id = ""
    e.subs["/joy"](stick)
    assert e.e.estado == "libre" and "palancas" in e.e.motivo
    print("terreno: /terrain_map + bajada a %.2f m; escaleras: arranca con /go2/bajar_escalera, un stick la corta"
          % esc["dist"])


def probar_planlocal():
    """30/10: go2_planlocal SIEMPRE le da algo al pathFollower de CMU (que sigue el ultimo camino hasta el final si
    no le llega otro): el camino cortado en la meta, o un camino de UN punto (= parar) si no hay camino, si llego o
    si la pose / el terreno estan viejos."""
    import array
    from go2_v2 import planlocal_nodo as PN
    PN.time.monotonic = mono
    Mono.t = 500.0
    n = PN.NodoPlanLocal()
    ciclo = n.timers[0][1]
    salida = n.pubs["/path"].salida

    def odom(x, y, yaw):
        m = Msg()
        m.pose.pose.position.x, m.pose.pose.position.y = x, y
        m.pose.pose.orientation.x = m.pose.pose.orientation.y = 0.0
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        n.subs["/state_estimation"](m)

    def terreno(pts):
        pts = np.asarray(pts, np.float32).reshape(-1, 4)
        t = Msg()
        t.width, t.height, t.point_step = len(pts), 1, 16
        t.fields = [Msg(name=k, offset=o) for k, o in zip(("x", "y", "z", "intensity"), (0, 4, 8, 12))]
        b = array.array("B")
        b.frombytes(pts.tobytes())
        t.data = b
        n.subs["/terrain_map_go2"](t)

    def way(x, y):
        m = Msg()
        m.point.x, m.point.y = x, y
        n.subs["/way_point"](m)

    piso = [[x, y, 0.0, 0.01] for x in np.arange(-1, 3, 0.2) for y in np.arange(-1, 1, 0.2)]
    odom(0.3, 0.0, 0.0)                          # L1 en (0.3, 0): centro del cuerpo en (0, 0)
    terreno(piso)
    ciclo()
    # sin meta: 'parar' igual (sin ningun /path el pathFollower de CMU no publica /cmd_vel ni en manual: el PS4 no movia)
    assert len(salida[-1].poses) == 1 and \
        json.loads(n.pubs["/go2/planlocal_estado"].salida[-1].data)["motivo"] == "sin_meta"
    way(3.0, 0.0)
    ciclo()
    p = salida[-1].poses
    assert len(p) > 10 and abs(p[-1].pose.position.x - 1.6) < 0.05 and abs(p[-1].pose.position.y) < 0.05, \
        [(q.pose.position.x, q.pose.position.y) for q in p[-3:]]
    way(0.8, 0.0)                                # meta a 0.8 m del centro: el camino termina en la meta
    ciclo()
    p = salida[-1].poses
    assert 0.7 < p[-1].pose.position.x <= 0.8 + 1e-6, p[-1].pose.position.x
    way(0.05, 0.02)                              # metas al llegar: way_point = el centro -> parar
    ciclo()
    assert len(salida[-1].poses) == 1 and json.loads(n.pubs["/go2/planlocal_estado"].salida[-1].data)["motivo"] == "en_meta"
    # callejon sin salida (pared a 0.6 m delante y paredes a los costados) con la meta detras: no hay camino que
    # acerque -> parar (antes: no publicaba nada y el pathFollower seguia el ultimo camino contra la pared)
    pared = [[0.6, y, 0.0, 0.5] for y in np.arange(-0.45, 0.45, 0.03)]
    pared += [[x, s * 0.42, 0.0, 0.5] for x in np.arange(-1.0, 0.6, 0.03) for s in (-1, 1)]
    terreno(piso + pared)
    way(3.0, 0.0)
    ciclo()
    est = json.loads(n.pubs["/go2/planlocal_estado"].salida[-1].data)
    assert len(salida[-1].poses) == 1 and est["motivo"] in ("bloqueado", "sin_avance"), est
    # terreno viejo (> 1 s): parar
    terreno(piso)
    ciclo()
    assert len(salida[-1].poses) > 1
    Mono.t += 1.5
    odom(0.3, 0.0, 0.0)
    ciclo()
    assert len(salida[-1].poses) == 1 and json.loads(n.pubs["/go2/planlocal_estado"].salida[-1].data)["motivo"] == "sin_terreno"
    print("planlocal: camino cortado en la meta, parar al llegar / bloqueado / terreno viejo / sin meta")


def probar_huella(tmp):
    """31/10 noche: 'go2v2 calibrar-ancho' guarda ~/.go2_v2/huella.yaml y go2_planlocal / go2_guardian lo toman solos (al
    lanzar y cada 3 s); si lo borran, vuelven a lo de antes."""
    from go2_v2 import huella as HU
    from go2_v2 import planlocal as PL
    from go2_v2 import planlocal_nodo as PN
    ruta_antes = HU.RUTA
    HU.RUTA = os.path.join(tmp, "huella.yaml")
    try:
        cuerpo0 = (PL.R_CIRCULO, PL.CIRC_X.copy())
        HU.guardar({"medio_ancho": 0.18, "frente": 0.40, "atras": 0.34, "puerta_min": 0.55})
        pl = PN.NodoPlanLocal()
        assert abs(PL.R_CIRCULO - 0.18) < 1e-6 and np.allclose(PL.CIRC_X, [0.22, 0.0, -0.16], atol=1e-6), PL.CIRC_X
        G.time.monotonic = mono
        g = G.NodoGuardian()
        assert abs(g.g.freno["ancho"] - 0.36) < 1e-6 and abs(g.g.freno["largo"] - 0.80) < 1e-6, g.g.freno
        os.remove(HU.RUTA)                                   # borrado: lo de antes
        pl.revisar_huella()
        g.revisar_huella()
        assert abs(PL.R_CIRCULO - cuerpo0[0]) < 1e-9 and np.allclose(PL.CIRC_X, cuerpo0[1])
        assert abs(g.g.freno["ancho"] - 0.36) < 1e-6 and abs(g.g.freno["largo"] - 0.70) < 1e-6, g.g.freno
        print("huella: planlocal (circulos 18 cm, +22/-16) y guardian (freno 80 x 36) la toman; borrada, lo de antes")
    finally:
        HU.RUTA = ruta_antes


if __name__ == "__main__":
    import tempfile
    probar_planlocal()
    with tempfile.TemporaryDirectory() as d:
        probar_huella(d)
    probar_modelo()
    probar_sensores()
    probar_terreno_y_escaleras()
    probar_guardian()
    with tempfile.TemporaryDirectory() as d:
        probar_herramientas(d)
    with tempfile.TemporaryDirectory() as d:
        probar_fantasmas_y_mapa(d)
    print("OK nodos")
