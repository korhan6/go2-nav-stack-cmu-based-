"""31/10: HUECO SIN NUBE con FAST-LIO de verdad (necesita ROS 2 y fastlio_mapping: dentro del Docker, 'go2v2 shell').

En el perro: 'la nube del L1 no llega hace 1.3 s' y enseguida 'el SLAM salto 2.35 m en 3.4 s', con el perro QUIETO.
Cuando la nube vuelve, FAST-LIO integra la IMU sola todo el hueco de una vez; con un error de 0.3 m/s2 en el
acelerometro (1.7 grados de vertical) son ~1.4 m en 3 s. Con go2.hueco (el arreglo) la pose sigue a velocidad
constante (cero quieto, la de las patas caminando) y el giro con el giroscopio.

  python3 sim_hueco_fastlio.py                 # quieto y caminando, con y sin el arreglo
  python3 sim_hueco_fastlio.py --caso quieto --sin-arreglo
"""
import argparse
import math
import os
import signal
import subprocess
import sys
import time

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import sim_empujon_fastlio as SE  # noqa: E402

T_FIN = 16.0
H0, H1 = 6.0, 9.0                  # el hueco: 3 s sin nube
ERR_ACC = np.array([0.3, 0.15, 0.0])   # m/s2 de error del acelerometro (ejes del cuerpo) desde el hueco
CASO = {"modo": "quieto"}
X0, V, T_A, T_B = -1.2, 0.25, 4.0, 12.0


def x_real(t):
    if CASO["modo"] != "camina":
        return 0.0
    # arranca y frena suave (0.5 s), velocidad V en el medio
    def integral(u):
        return V * max(0.0, u)
    a = min(max(t, T_A), T_B)
    return X0 + integral(a - T_A)


def pose_base(t):
    if CASO["modo"] == "camina":
        # posicion suavizada (la derivada sin saltos)
        h = 0.25
        xs = [x_real(t + k * h / 4) for k in range(-4, 5)]
        x = float(np.mean(xs))
        roll = math.radians(0.6) * math.sin(2 * math.pi * 2.0 * t)
        pitch = math.radians(0.5) * math.sin(2 * math.pi * 2.0 * t + 1.0)
        return np.array([x, 0.0, 0.0]), SE.rot_rp(roll, pitch)
    roll = math.radians(0.4) * math.sin(2 * math.pi * 1.3 * t)
    pitch = math.radians(0.3) * math.sin(2 * math.pi * 1.7 * t + 1.0)
    return np.zeros(3), SE.rot_rp(roll, pitch)


def quieto_real(t):
    if CASO["modo"] == "camina":
        return t < T_A - 0.05 or t > T_B + 0.4
    return True


SE.pose_base = pose_base


def vel_patas(t, rng):
    h = 1e-3
    (p0, _), (p1, R), (p2, _) = (pose_base(t + k * h) for k in (-1, 0, 1))
    v = R.T @ ((p2 - p0) / (2 * h))
    return 1.06 * v + rng.normal(0, 0.03, 3)


def correr(caso, arreglo=True):
    import rclpy
    from builtin_interfaces.msg import Time
    from geometry_msgs.msg import TwistStamped
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Imu, PointCloud2, PointField
    from std_msgs.msg import Bool, String

    CASO["modo"] = caso
    proc = subprocess.Popen([SE.binario_fastlio(), "--ros-args", "--params-file", SE.CONFIG,
                             "-p", "go2.hueco:=%s" % ("true" if arreglo else "false"),
                             "-r", "/Odometry:=/sim/odom", "-r", "/path:=/sim/path", "-r", "/cloud_registered:=/sim/reg"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, preexec_fn=os.setsid, text=True)
    rclpy.init()
    nodo = Node("sim_hueco")
    pub_n = nodo.create_publisher(PointCloud2, "/utlidar/transformed_cloud", qos_profile_sensor_data)
    pub_i = nodo.create_publisher(Imu, "/go2/imu_cuerpo", 200)
    pub_q = nodo.create_publisher(Bool, "/go2/quieto", 10)
    pub_v = nodo.create_publisher(TwistStamped, "/go2/vel_patas", 50)
    poses, estados = [], []
    nodo.create_subscription(Odometry, "/sim/odom", lambda m: poses.append(
        (time.monotonic(), m.pose.pose.position.x, m.pose.pose.position.y,
         math.atan2(2 * m.pose.pose.orientation.w * m.pose.pose.orientation.z, 1 - 2 * m.pose.pose.orientation.z ** 2))),
        50)
    nodo.create_subscription(String, "/go2/fastlio_estado", lambda m: estados.append(m.data), 5)
    campos = [PointField(name=k, offset=4 * i, datatype=7, count=1) for i, k in enumerate("xyz")] + \
             [PointField(name="intensity", offset=12, datatype=7, count=1),
              PointField(name="ring", offset=16, datatype=4, count=1),
              PointField(name="time", offset=20, datatype=7, count=1)]
    dt_rec = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4"), ("ring", "<u2"),
                       ("pad", "<u2"), ("time", "<f4")])
    rng = np.random.default_rng(5)
    mundo = SE.Mundo("sala")
    time.sleep(2.0)
    t_base = time.time()
    ini = time.monotonic()
    k_imu = k_nube = k_q = k_v = 0

    def sello(t):
        s = t_base + t
        return Time(sec=int(s), nanosec=int((s % 1) * 1e9))

    while True:
        t = time.monotonic() - ini
        if t > T_FIN:
            break
        while k_imu * 0.002 <= t:
            ti = k_imu * 0.002
            g, a = SE.imu(ti, False, rng)
            if ti >= H0:
                a = a + ERR_ACC
            m = Imu()
            m.header.stamp = sello(ti)
            m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = (float(v) for v in g)
            m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = (float(v) for v in a)
            pub_i.publish(m)
            k_imu += 1
        if (k_nube + 1) * 0.1 <= t:
            t0 = k_nube * 0.1
            k_nube += 1
            if not (H0 <= t0 < H1):                     # el hueco: no llega nada
                p, tau = SE.nube(t0, mundo, rng)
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
        if k_v * 0.02 <= t:
            mv = TwistStamped()
            mv.header.stamp = sello(k_v * 0.02)
            mv.twist.linear.x, mv.twist.linear.y, mv.twist.linear.z = (float(v) for v in vel_patas(k_v * 0.02, rng))
            pub_v.publish(mv)
            k_v += 1
        if k_q * 0.05 <= t:
            pub_q.publish(Bool(data=bool(quieto_real(t))))
            k_q += 1
        rclpy.spin_once(nodo, timeout_sec=0.0005)
    os.killpg(os.getpgid(proc.pid), signal.SIGINT)
    salida = proc.communicate(timeout=10)[0]
    nodo.destroy_node()
    rclpy.shutdown()
    if not poses:
        print(salida[-2000:])
        return None
    P = np.array(poses)
    P[:, 0] -= ini
    cx = P[:, 1] - SE.T_BODY[0] * np.cos(P[:, 3])
    cy = P[:, 2] - SE.T_BODY[0] * np.sin(P[:, 3])
    antes = P[:, 0] < 3.5
    if antes.sum() < 3:
        antes = np.arange(len(P)) < 10
    ref = (cx[antes].mean() - x_real(1.75), cy[antes].mean())
    ex = cx - ref[0] - np.array([pose_base(t)[0][0] for t in P[:, 0]])
    ey = cy - ref[1]
    e = np.hypot(ex, ey)
    tras = (P[:, 0] > H1) & (P[:, 0] < H1 + 1.0)
    fin = P[:, 0] > T_FIN - 1.5
    avisos = [l for l in salida.splitlines() if "sin nube del L1" in l]
    r = {"caso": caso, "arreglo": arreglo,
         "error_al_volver_cm": round(100 * float(e[tras].max()), 1) if tras.any() else None,
         "error_max_cm": round(100 * float(e.max()), 1), "error_final_cm": round(100 * float(e[fin].mean()), 1),
         "aviso": avisos[-1].split("go2: ")[-1] if avisos else None}
    if estados:
        import json
        d = json.loads(estados[-1])
        r["huecos"], r["hueco_max_s"] = d.get("huecos"), d.get("hueco_max_s")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caso", choices=["quieto", "camina", "todos"], default="todos")
    ap.add_argument("--sin-arreglo", action="store_true")
    a = ap.parse_args()
    casos = ["quieto", "camina"] if a.caso == "todos" else [a.caso]
    arreglos = [False] if a.sin_arreglo else ([False, True] if a.caso == "todos" else [True])
    res = []
    for c in casos:
        for ar in arreglos:
            r = correr(c, ar)
            print(r)
            res.append(r)
            time.sleep(1.0)
    con = [r for r in res if r and r["arreglo"]]
    ok = bool(con) and all(r["error_al_volver_cm"] is not None and r["error_al_volver_cm"] < 25
                           and r["error_final_cm"] < 10 for r in con)
    print("OK sim hueco" if ok else "FALLO sim hueco")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
