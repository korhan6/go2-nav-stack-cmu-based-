"""Simulacion del EMPUJON con FAST-LIO de verdad (necesita ROS 2 y fastlio_mapping compilado: dentro del Docker,
'go2v2 shell' y: python3 /ws/src/go2_v2/../../pruebas/sim_empujon_fastlio.py, o desde la carpeta montada).

Arma un mundo (un PASILLO: a lo largo del pasillo el lidar no ve nada que le diga cuanto avanzo, lo peor para un
SLAM) y un L1 simulado sobre un Go2 simulado: parado, a los 6 s un EMPUJON de 35 cm y 8 grados, y despues QUIETO.
Publica lo mismo que el perro real (/utlidar/transformed_cloud, /go2/imu_cuerpo, /go2/quieto), lanza fastlio_mapping
con config/fastlio_l1.yaml y mide cuanto se corre la pose DESPUES del empujon, con el perro quieto.

  python3 sim_empujon_fastlio.py                  # los 3 casos
  python3 sim_empujon_fastlio.py --caso zupt      # uno solo: zupt | sin_zupt | imu_falsa
  python3 sim_empujon_fastlio.py --via-patas      # la IMU sale como /lowstate (bytes del Go2) y la convierte go2_patas,
                                                  # que tambien decide 'quieto' solo: el camino completo del perro real

imu_falsa = lo que recibia Point-LIO con CMU/go2_sensores: la aceleracion reemplazada por la gravedad (sin la
aceleracion real del empujon).
"""
import argparse
import math
import os
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(AQUI, "..", "ros_ws", "src", "go2_v2", "config", "fastlio_l1.yaml")

T_IMU = np.array([-0.02557, 0.0, 0.04232])      # IMU del cuerpo en 'base' (URDF)
T_BODY = np.array([0.28945, 0.0, 0.0])          # 'body' (la nube) en 'base'
G = 9.81
T_EMPUJON, DUR_EMPUJON, DX_EMPUJON, DYAW_EMPUJON = 6.0, 0.6, 0.35, math.radians(8.0)
T_FIN = 20.0


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rot_rp(r, p):
    cr, sr, cp, sp = math.cos(r), math.sin(r), math.cos(p), math.sin(p)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return Ry @ Rx


def suave(u):
    u = min(max(u, 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * u)


def pose_base(t):
    """(posicion, R) del 'base' en el mundo. Parado con un balanceo chico; empujon; quieto."""
    u = (t - T_EMPUJON) / DUR_EMPUJON
    x = DX_EMPUJON * suave(u)
    yaw = DYAW_EMPUJON * suave(u)
    # el balanceo crece suave con el empujon y se apaga despues (sin saltos: la IMU simulada sale de derivar esto)
    amort = 1.0 + 3.0 * suave(u) * (math.exp(-(t - T_EMPUJON - DUR_EMPUJON) / 0.5) if u > 1 else 1.0)
    roll = math.radians(0.4) * amort * math.sin(2 * math.pi * 1.3 * t)
    pitch = math.radians(0.3) * amort * math.sin(2 * math.pi * 1.7 * t + 1.0)
    return np.array([x, 0.0, 0.0]), rot_z(yaw) @ rot_rp(roll, pitch)


def quieto_real(t):
    return t < T_EMPUJON - 0.02 or t > T_EMPUJON + DUR_EMPUJON + 0.8


def imu(t, falsa, rng):
    h = 1e-3
    p = [pose_base(t + k * h) for k in (-1, 0, 1)]
    R = p[1][1]
    pi = [pp + RR @ T_IMU for pp, RR in p]
    a_mundo = (pi[2] - 2 * pi[1] + pi[0]) / (h * h)
    W = (p[2][1] @ p[0][1].T - p[0][1] @ p[2][1].T) / (4 * h)       # ~ skew(w_mundo)
    w_mundo = np.array([W[2, 1], W[0, 2], W[1, 0]])
    giro = R.T @ w_mundo + np.array([0.002, -0.001, 0.0015]) + rng.normal(0, 0.01, 3)
    if falsa:
        acel = R.T @ np.array([0.0, 0.0, G])                        # solo la gravedad: sin el empujon
    else:
        acel = R.T @ (a_mundo + np.array([0.0, 0.0, G])) + rng.normal(0, 0.3, 3)
    return giro, acel


class Mundo(object):
    """'pasillo': paredes en y = +-0.8, piso y techo; a lo largo de x no hay NADA (el lidar no ve cuanto avanza: lo
    peor para un SLAM). 'sala': una pieza de 6 x 5 m (el lidar ve todo)."""
    PASILLO = [(np.array([0, 1.0, 0]), 0.8), (np.array([0, -1.0, 0]), 0.8),
               (np.array([0, 0, -1.0]), 0.33), (np.array([0, 0, 1.0]), 2.0)]
    SALA = PASILLO[2:] + [(np.array([1.0, 0, 0]), 3.0), (np.array([-1.0, 0, 0]), 3.0),
                          (np.array([0, 1.0, 0]), 2.5), (np.array([0, -1.0, 0]), 2.5)]

    def __init__(self, tipo="pasillo"):
        self.PLANOS = self.SALA if tipo == "sala" else self.PASILLO

    def rayos(self, o, d):
        r = np.full(len(d), np.inf)
        for n, dist in self.PLANOS:
            den = d @ n
            num = dist - o @ n
            t = np.where(den > 1e-6, num / np.where(den > 1e-6, den, 1.0), np.inf)
            r = np.minimum(r, np.where(t > 0.05, t, np.inf))
        return r


def nube(t0, mundo, rng, n=2000, dur=0.1):
    tau = np.sort(rng.uniform(0, dur, n))
    az = rng.uniform(-math.pi, math.pi, n)
    el = rng.uniform(math.radians(-75), math.radians(45), n)
    d_body = np.c_[np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]
    pts = np.zeros((n, 3))
    ok = np.zeros(n, bool)
    for i in range(0, n, 100):                                      # pose cada 5 ms
        sl = slice(i, i + 100)
        p, R = pose_base(t0 + tau[i])
        o = p + R @ T_BODY
        r = mundo.rayos(o, d_body[sl] @ R.T)
        r = r + rng.normal(0, 0.015, len(r))
        ok[sl] = np.isfinite(r) & (r < 29.0) & (r > 0.35)
        pts[sl] = d_body[sl] * np.where(np.isfinite(r), r, 0.0)[:, None]
    return pts[ok].astype(np.float32), tau[ok].astype(np.float32)


def binario_fastlio():
    for raiz in os.environ.get("AMENT_PREFIX_PATH", "").split(os.pathsep):
        b = os.path.join(raiz, "lib", "fast_lio", "fastlio_mapping")
        if os.path.exists(b):
            return b
    sys.exit("no encuentro fastlio_mapping (source del workspace de ROS con FAST-LIO)")


def correr(caso, segundos=T_FIN, mundo_tipo="pasillo", via_patas=False):
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Imu, PointCloud2, PointField
    from std_msgs.msg import Bool

    falsa = caso == "imu_falsa"
    zupt = caso == "zupt"
    params = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    params.write("/**:\n  ros__parameters:\n    go2:\n      zupt: %s\n" % ("true" if zupt else "false"))
    params.close()
    patas = None
    if via_patas:
        env = dict(os.environ)
        env["PYTHONPATH"] = os.path.join(AQUI, "..", "ros_ws", "src", "go2_v2") + os.pathsep + env.get("PYTHONPATH", "")
        patas = subprocess.Popen([sys.executable, "-m", "go2_v2.patas_nodo"], env=env, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, preexec_fn=os.setsid)
    proc = subprocess.Popen([binario_fastlio(), "--ros-args", "--params-file", CONFIG,
                             "--params-file", params.name, "-r", "/Odometry:=/sim/odom", "-r", "/path:=/sim/path",
                             "-r", "/cloud_registered:=/sim/registered"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=os.setsid)
    rclpy.init()
    nodo = Node("sim_empujon")
    pub_n = nodo.create_publisher(PointCloud2, "/utlidar/transformed_cloud", qos_profile_sensor_data)
    if via_patas:
        from unitree_go.msg import LowState
        pub_low = nodo.create_publisher(LowState, "/lowstate", qos_profile_sensor_data)
        low = LowState()
        low.imu_state.quaternion = [1.0, 0.0, 0.0, 0.0]
        low.foot_force = [60, 60, 60, 60]
    else:
        pub_i = nodo.create_publisher(Imu, "/go2/imu_cuerpo", 200)
        pub_q = nodo.create_publisher(Bool, "/go2/quieto", 10)
    quietos = []
    nodo.create_subscription(Bool, "/go2/quieto", lambda m: quietos.append((time.monotonic(), m.data)), 50)
    poses = []
    nodo.create_subscription(Odometry, "/sim/odom", lambda m: poses.append(
        (time.monotonic(), m.pose.pose.position.x, m.pose.pose.position.y,
         math.atan2(2 * (m.pose.pose.orientation.w * m.pose.pose.orientation.z),
                    1 - 2 * m.pose.pose.orientation.z ** 2))), 50)
    campos = [PointField(name=k, offset=4 * i, datatype=7, count=1) for i, k in enumerate("xyz")] + \
             [PointField(name="intensity", offset=12, datatype=7, count=1),
              PointField(name="ring", offset=16, datatype=4, count=1),
              PointField(name="time", offset=20, datatype=7, count=1)]
    dt_rec = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4"), ("ring", "<u2"),
                       ("pad", "<u2"), ("time", "<f4")])
    rng = np.random.default_rng(1)
    mundo = Mundo(mundo_tipo)
    time.sleep(2.0)                      # que arranque fastlio_mapping
    t_base = time.time()
    ini = time.monotonic()
    k_imu, k_nube, k_q = 0, 0, 0

    def sello(t):
        s = t_base + t
        from builtin_interfaces.msg import Time
        return Time(sec=int(s), nanosec=int((s % 1) * 1e9))

    while True:
        t = time.monotonic() - ini
        if t > segundos:
            break
        while k_imu * 0.002 <= t:
            ti = k_imu * 0.002
            g, a = imu(ti, falsa, rng)
            if via_patas:
                low.imu_state.gyroscope = [float(v) for v in g]
                low.imu_state.accelerometer = [float(v) for v in a]
                low.tick = int(round(ti * 1000.0)) + 100000
                pub_low.publish(low)
                k_imu += 1
                continue
            m = Imu()
            m.header.stamp = sello(ti)
            m.header.frame_id = "imu_cuerpo"
            m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = (float(v) for v in g)
            m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = (float(v) for v in a)
            pub_i.publish(m)
            k_imu += 1
        if (k_nube + 1) * 0.1 <= t:                  # el barrido [k*0.1, (k+1)*0.1) ya termino
            t0 = k_nube * 0.1
            p, tau = nube(t0, mundo, rng)
            rec = np.zeros(len(p), dt_rec)
            rec["x"], rec["y"], rec["z"] = p[:, 0], p[:, 1], p[:, 2]
            rec["intensity"] = 50.0
            rec["time"] = tau
            m = PointCloud2()
            m.header.stamp = sello(t0)
            m.header.frame_id = "body"
            m.height, m.width = 1, len(p)
            m.fields = campos
            m.is_bigendian = False
            m.point_step = 24
            m.row_step = 24 * len(p)
            m.is_dense = True
            m.data = rec.tobytes()
            pub_n.publish(m)
            k_nube += 1
        if k_q * 0.05 <= t and not via_patas:
            pub_q.publish(Bool(data=bool(quieto_real(t))))
            k_q += 1
        rclpy.spin_once(nodo, timeout_sec=0.0005)
    os.killpg(os.getpgid(proc.pid), signal.SIGINT)
    proc.wait(timeout=10)
    if patas is not None:
        os.killpg(os.getpgid(patas.pid), signal.SIGINT)
        patas.wait(timeout=10)
    nodo.destroy_node()
    rclpy.shutdown()
    os.unlink(params.name)
    if not poses:
        return None
    P = np.array(poses)
    P[:, 0] -= ini
    if os.environ.get("SIM_VOLCAR"):
        np.savetxt(os.environ["SIM_VOLCAR"] + "_" + caso + ".txt", P, fmt="%.4f")
    fin_emp = T_EMPUJON + DUR_EMPUJON + 1.0
    antes = P[(P[:, 0] > 1.5) & (P[:, 0] < T_EMPUJON - 0.1)]
    despues = P[P[:, 0] > fin_emp]
    if len(despues) < 5 or len(antes) < 3:
        return None
    # cuanto se movio de verdad el L1 ('body') con el empujon
    real = DX_EMPUJON - T_BODY[0] * (1 - math.cos(DYAW_EMPUJON))
    medido = float(despues[-1, 1] - antes[-1, 1])

    def deriva(Q):
        return 100.0 * float(np.hypot(Q[-1, 1] - Q[0, 1], Q[-1, 2] - Q[0, 2])) / max(float(Q[-1, 0] - Q[0, 0]), 1e-3)
    return {"caso": caso, "mundo": mundo_tipo, "deriva_quieto_antes_cm_s": round(deriva(antes), 2),
            "deriva_quieto_despues_cm_s": round(deriva(despues), 2), "empujon_medido_m": round(medido, 3),
            "empujon_real_m": round(float(real), 3), "poses": len(P),
            "quieto_patas": None if not quietos else "%d%% del tiempo" % (100 * sum(q for _, q in quietos) / len(quietos))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caso", choices=["zupt", "sin_zupt", "imu_falsa"], default=None)
    ap.add_argument("--mundo", choices=["pasillo", "sala"], default="pasillo")
    ap.add_argument("--via-patas", action="store_true")
    a = ap.parse_args()
    casos = [a.caso] if a.caso else (["zupt"] if a.via_patas else ["zupt", "sin_zupt", "imu_falsa"])
    for c in casos:
        r = correr(c, mundo_tipo=a.mundo, via_patas=a.via_patas)
        print(r if r else {"caso": c, "error": "fastlio_mapping no publico pose"})
        sys.stdout.flush()


if __name__ == "__main__":
    main()
