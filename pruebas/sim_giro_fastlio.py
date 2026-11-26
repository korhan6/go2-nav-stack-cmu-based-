"""Simulacion del GIRO EN EL SITIO con FAST-LIO de verdad (como sim_empujon_fastlio.py; necesita ROS 2 y
fastlio_mapping). El perro gira 180 grados, vuelve, y se mide cuanto se corre el CENTRO del cuerpo (que no se mueve).

  python3 sim_giro_fastlio.py --atraso 0          # todo en hora
  python3 sim_giro_fastlio.py --atraso 30         # la nube (y la IMU del L1) con 30 ms de atraso contra la del cuerpo
  python3 sim_giro_fastlio.py --mundo pasillo            # en un pasillo (el lidar no ve el avance a lo largo)
  python3 sim_giro_fastlio.py --mundo pasillo --sin-vel  # sin la velocidad de las patas (/go2/vel_patas)
  python3 sim_giro_fastlio.py --mundo pasillo --montaje 0,3   # el L1 torcido 0 grados de rolido y 3 de cabeceo

30/10: con el perro real "solo con rotar el cuerpo se corre en el mapa". Primero se sospecho del atraso entre relojes
(la IMU del cuerpo y la nube del L1): en una pieza, hasta 60 ms dan menos de 2 cm.
30/10 noche: lo que SI lo explica (esta simulacion, FAST-LIO de verdad):
  pasillo, sin velocidad de las patas, L1 bien montado   -> la pose se va ~0.5 m durante el giro
  pasillo, sin velocidad de las patas, L1 torcido 3 grados -> 3 m  (en una pieza cerrada: < 1 cm)
En un pasillo (o con una sola pared a la vista) el lidar no ve el avance a lo largo; girando, el L1 torcido inventa ese
avance. Arreglos: la velocidad de las patas en FAST-LIO (/go2/vel_patas, go2_patas) y 'go2v2 calibrar-lidar' (el
montaje del L1 medido contra el piso y la gravedad).
--via-patas: la IMU sale como /lowstate y la convierte go2_patas (el camino completo del perro real).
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

T_GIRO1, T_GIRO2, DUR, ANG = 4.0, 9.0, 4.0, math.pi
T_FIN = 16.0
MOV = {"modo": "giro", "vel": True, "montaje": (0.0, 0.0)}


def pose_base(t):
    """El centro del cuerpo QUIETO en el origen; gira en el sitio 180 grados y vuelve ('giro'), o mueve el cuerpo con
    las patas quietas: rumbo +-20 grados y rolido/cabeceo +-8 ('cuerpo')."""
    if MOV["modo"] == "cuerpo":
        a = SE.suave((t - 3.0) / 1.0)
        yaw = math.radians(20) * a * math.sin(2 * math.pi * 0.4 * (t - 3.0))
        roll = math.radians(8) * a * math.sin(2 * math.pi * 0.3 * (t - 3.0))
        pitch = math.radians(8) * a * math.sin(2 * math.pi * 0.25 * (t - 3.0) + 0.7)
        if t > 13.0:
            f = 1.0 - SE.suave((t - 13.0) / 1.0)
            yaw, roll, pitch = yaw * f, roll * f, pitch * f
        return np.zeros(3), SE.rot_z(yaw) @ SE.rot_rp(roll, pitch)
    yaw = ANG * SE.suave((t - T_GIRO1) / DUR) - ANG * SE.suave((t - T_GIRO2) / DUR)
    roll = math.radians(0.4) * math.sin(2 * math.pi * 1.3 * t)
    pitch = math.radians(0.3) * math.sin(2 * math.pi * 1.7 * t + 1.0)
    return np.zeros(3), SE.rot_z(yaw) @ SE.rot_rp(roll, pitch)


def quieto_real(t):
    if MOV["modo"] == "cuerpo":
        return t < 2.95 or t > 14.3
    return t < T_GIRO1 - 0.02 or (T_GIRO1 + DUR + 0.3 < t < T_GIRO2 - 0.02) or t > T_GIRO2 + DUR + 0.3


SE.pose_base = pose_base


def vel_patas(t, rng):
    """La velocidad del 'base' en los ejes del cuerpo como la da /sportmodestate (llevada al cuerpo por go2_patas): la
    verdadera con 6% de error de escala y ruido de 3 cm/s."""
    h = 1e-3
    (p0, _), (p1, R), (p2, _) = (pose_base(t + k * h) for k in (-1, 0, 1))
    v = R.T @ ((p2 - p0) / (2 * h))
    return 1.06 * v + rng.normal(0, 0.03, 3)


def correr(atraso_ms, via_patas=False, mundo_tipo="sala"):
    import rclpy
    from geometry_msgs.msg import TwistStamped
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Imu, PointCloud2, PointField
    from std_msgs.msg import Bool, String

    atraso = atraso_ms / 1000.0
    patas = None
    if via_patas:
        env = dict(os.environ)
        env["PYTHONPATH"] = os.path.join(AQUI, "..", "ros_ws", "src", "go2_v2") + os.pathsep + env.get("PYTHONPATH", "")
        patas = subprocess.Popen([sys.executable, "-m", "go2_v2.patas_nodo"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=os.setsid)
    proc = subprocess.Popen([SE.binario_fastlio(), "--ros-args", "--params-file", SE.CONFIG,
                             "-r", "/Odometry:=/sim/odom", "-r", "/path:=/sim/path", "-r", "/cloud_registered:=/sim/reg"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=os.setsid)
    rclpy.init()
    nodo = Node("sim_giro")
    pub_n = nodo.create_publisher(PointCloud2, "/utlidar/transformed_cloud", qos_profile_sensor_data)
    pub_l1 = nodo.create_publisher(Imu, "/utlidar/transformed_raw_imu", 200)
    if via_patas:
        from unitree_go.msg import LowState
        pub_low = nodo.create_publisher(LowState, "/lowstate", qos_profile_sensor_data)
        low = LowState()
        low.imu_state.quaternion = [1.0, 0.0, 0.0, 0.0]
        low.foot_force = [60, 60, 60, 60]
    else:
        pub_i = nodo.create_publisher(Imu, "/go2/imu_cuerpo", 200)
        pub_q = nodo.create_publisher(Bool, "/go2/quieto", 10)
    poses, estados = [], []
    nodo.create_subscription(Odometry, "/sim/odom", lambda m: poses.append(
        (time.monotonic(), m.pose.pose.position.x, m.pose.pose.position.y,
         math.atan2(2 * m.pose.pose.orientation.w * m.pose.pose.orientation.z, 1 - 2 * m.pose.pose.orientation.z ** 2))),
        50)
    nodo.create_subscription(String, "/go2/patas_estado", lambda m: estados.append(m.data), 5)
    campos = [PointField(name=k, offset=4 * i, datatype=7, count=1) for i, k in enumerate("xyz")] + \
             [PointField(name="intensity", offset=12, datatype=7, count=1),
              PointField(name="ring", offset=16, datatype=4, count=1),
              PointField(name="time", offset=20, datatype=7, count=1)]
    dt_rec = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4"), ("ring", "<u2"),
                       ("pad", "<u2"), ("time", "<f4")])
    pub_v = nodo.create_publisher(TwistStamped, "/go2/vel_patas", 50)
    rng = np.random.default_rng(3)
    mundo = SE.Mundo(mundo_tipo)
    Rm = SE.rot_rp(math.radians(MOV["montaje"][0]), math.radians(MOV["montaje"][1]))   # L1 torcido (montaje)
    time.sleep(2.0)
    t_base = time.time()
    ini = time.monotonic()
    k_imu, k_nube, k_q, k_l1, k_v = 0, 0, 0, 0, 0
    from builtin_interfaces.msg import Time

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
            k_imu += 1
            if via_patas:
                low.imu_state.gyroscope = [float(v) for v in g]
                low.imu_state.accelerometer = [float(v) for v in a]
                low.tick = int(round(ti * 1000.0)) + 100000
                pub_low.publish(low)
            else:
                m = Imu()
                m.header.stamp = sello(ti)
                m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = (float(v) for v in g)
                m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = (float(v) for v in a)
                pub_i.publish(m)
            if k_imu % 2 == 0:                       # IMU del L1 (250 Hz), con el reloj de la NUBE (atrasado)
                k_l1 += 1
                m = Imu()
                m.header.stamp = sello(ti + atraso)
                m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = (float(v) for v in g)
                pub_l1.publish(m)
        if (k_nube + 1) * 0.1 <= t:
            t0 = k_nube * 0.1
            p, tau = SE.nube(t0, mundo, rng)
            p = (p.astype(np.float64) @ Rm).astype(np.float32)     # lo que sale con la transformacion nominal
            rec = np.zeros(len(p), dt_rec)
            rec["x"], rec["y"], rec["z"] = p[:, 0], p[:, 1], p[:, 2]
            rec["intensity"] = 50.0
            rec["time"] = tau
            m = PointCloud2()
            m.header.stamp = sello(t0 + atraso)      # el sello del L1 va 'atraso' tarde (driver del perro)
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
        if MOV["vel"] and not via_patas and k_v * 0.02 <= t:
            mv = TwistStamped()
            mv.header.stamp = sello(k_v * 0.02)
            mv.twist.linear.x, mv.twist.linear.y, mv.twist.linear.z = (float(v) for v in vel_patas(k_v * 0.02, rng))
            pub_v.publish(mv)
            k_v += 1
        if k_q * 0.05 <= t and not via_patas:
            pub_q.publish(Bool(data=bool(quieto_real(t))))
            k_q += 1
        rclpy.spin_once(nodo, timeout_sec=0.0005)
    for p_ in (proc, patas):
        if p_ is not None:
            os.killpg(os.getpgid(p_.pid), signal.SIGINT)
            p_.wait(timeout=10)
    nodo.destroy_node()
    rclpy.shutdown()
    if not poses:
        return None
    P = np.array(poses)
    P[:, 0] -= ini
    # el centro del cuerpo = pose del L1 - 0.28945 m hacia adelante (y el origen del mapa es la IMU: corrida 0.315)
    cx = P[:, 1] - SE.T_BODY[0] * np.cos(P[:, 3])
    cy = P[:, 2] - SE.T_BODY[0] * np.sin(P[:, 3])
    ref = (cx[P[:, 0] < 3.5].mean(), cy[P[:, 0] < 3.5].mean())
    d = np.hypot(cx - ref[0], cy - ref[1])
    fin = P[:, 0] > T_FIN - 1.5
    r = {"atraso_ms": atraso_ms, "via_patas": via_patas, "mov": MOV["modo"], "mundo": mundo_tipo,
         "vel_patas": MOV["vel"] and not via_patas, "montaje": MOV["montaje"],
         "centro_max_cm": round(100 * float(d.max()), 1), "centro_final_cm": round(100 * float(d[fin].mean()), 1),
         "rumbo_final_grados": round(math.degrees(float(np.mean(P[fin, 3]))), 1)}
    if estados:
        import json
        e = json.loads(estados[-1])
        r["patas_mide"] = e.get("imu_l1_vs_cuerpo")
        r["correccion_ms"] = e.get("correccion_atraso_ms")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--atraso", type=float, default=0.0, help="ms de atraso de la nube contra la IMU del cuerpo")
    ap.add_argument("--via-patas", action="store_true")
    ap.add_argument("--mov", choices=["giro", "cuerpo"], default="giro")
    ap.add_argument("--mundo", choices=["sala", "pasillo"], default="sala")
    ap.add_argument("--sin-vel", action="store_true", help="sin la velocidad de las patas")
    ap.add_argument("--montaje", default="0,0", help="rolido,cabeceo en grados: el L1 torcido respecto del nominal")
    a = ap.parse_args()
    MOV["modo"] = a.mov
    MOV["vel"] = not a.sin_vel
    MOV["montaje"] = tuple(float(v) for v in a.montaje.split(","))
    print(correr(a.atraso, a.via_patas, a.mundo))


if __name__ == "__main__":
    main()
