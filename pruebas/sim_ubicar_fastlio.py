"""30/10 noche: LOCALIZACION EN UN MAPA GUARDADO, de punta a punta con FAST-LIO de verdad (necesita ROS 2 y fastlio_mapping:
dentro del Docker, 'go2v2 shell').

  * la casa simulada (casa_sim.py) -> el mapa que guardaria go2_mapa (PCD);
  * FAST-LIO arranca con ese mapa CONGELADO y esperando la pose; go2_ubicar (el nodo de verdad) la busca mirando las
    paredes; el perro arranca LEJOS del origen del mapa y mirando para otro lado;
  * despues gira 120 grados en el sitio (con la velocidad de las patas) y se mide si la pose lo sigue;
  * despues lo "levantan y lo dejan en otra pieza" (secuestro): go2_ubicar avisa 'perdido' y con 'go2v2 ubicar'
    (el servicio /go2/ubicar) lo vuelve a encontrar.

  python3 sim_ubicar_fastlio.py
"""
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(AQUI, "..", "ros_ws", "src", "go2_v2"))
import casa_sim as C  # noqa: E402
import sim_empujon_fastlio as SE  # noqa: E402
from go2_v2.filtros import escribir_pcd  # noqa: E402

G = 9.81
INICIO = (6.4, 5.0, 1.9)          # pieza de arriba a la derecha, mirando ~110 grados (el mapa empezo en (0, 0, 0))
SECUESTRO = (2.2, 2.6, -0.4)      # la sala, en otra direccion


def main():
    import rclpy
    from geometry_msgs.msg import TwistStamped
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Imu, PointCloud2, PointField
    from std_msgs.msg import Bool, String
    from std_srvs.srv import Trigger
    from builtin_interfaces.msg import Time

    rng = np.random.default_rng(11)
    S = C.casa()
    carpeta = tempfile.mkdtemp()
    ruta = os.path.join(carpeta, "mapa.pcd")
    escribir_pcd(ruta, C.mapa(S, rng))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(AQUI, "..", "ros_ws", "src", "go2_v2") + os.pathsep + env.get("PYTHONPATH", "")
    fl = subprocess.Popen([SE.binario_fastlio(), "--ros-args", "--params-file", SE.CONFIG,
                           "-p", "go2.mapa_previo:=" + ruta, "-p", "go2.congelar_mapa:=true",
                           "-p", "go2.esperar_pose:=true", "-r", "/Odometry:=/state_estimation",
                           "-r", "/cloud_registered:=/registered_scan", "-r", "/path:=/sim/path"],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, preexec_fn=os.setsid, text=True)
    ub = subprocess.Popen([sys.executable, "-m", "go2_v2.ubicar_nodo", "--ros-args", "-p", "mapa:=" + ruta,
                           "-p", "pose_guardada:=" + os.path.join(carpeta, "pose.json")],
                          env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, preexec_fn=os.setsid, text=True)
    rclpy.init()
    nodo = Node("sim_ubicar")
    pub_n = nodo.create_publisher(PointCloud2, "/utlidar/transformed_cloud", qos_profile_sensor_data)
    pub_i = nodo.create_publisher(Imu, "/go2/imu_cuerpo", 200)
    pub_q = nodo.create_publisher(Bool, "/go2/quieto", 10)
    pub_v = nodo.create_publisher(TwistStamped, "/go2/vel_patas", 50)
    cli = nodo.create_client(Trigger, "/go2/ubicar")
    poses, estados, reub = [], [], []
    nodo.create_subscription(Odometry, "/state_estimation", lambda m: poses.append(
        (time.monotonic(), m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z,
         math.atan2(2 * m.pose.pose.orientation.w * m.pose.pose.orientation.z,
                    1 - 2 * m.pose.pose.orientation.z ** 2))), 50)
    nodo.create_subscription(String, "/go2/ubicar_estado", lambda m: estados.append(dict(json.loads(m.data), t=time.monotonic())), 5)
    nodo.create_subscription(String, "/go2/reubicado", lambda m: reub.append(json.loads(m.data)), 5)
    campos = [PointField(name=k, offset=4 * i, datatype=7, count=1) for i, k in enumerate("xyz")] + \
             [PointField(name="intensity", offset=12, datatype=7, count=1),
              PointField(name="ring", offset=16, datatype=4, count=1),
              PointField(name="time", offset=20, datatype=7, count=1)]
    dt_rec = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4"), ("ring", "<u2"),
                       ("pad", "<u2"), ("time", "<f4")])
    t_base = time.time()

    def sello(t):
        s = t_base + t
        return Time(sec=int(s), nanosec=int((s % 1) * 1e9))

    # guion: quieto en INICIO hasta 14 s; gira +120 grados de 14 a 18 s; quieto; a los 26 s SECUESTRO (aparece en
    # otro lado: lo levantaron); a los 33 s 'go2v2 ubicar'; fin a los 44 s
    T_GIRO, D_GIRO, A_GIRO, T_SEC, T_SRV, T_FIN = 14.0, 4.0, math.radians(120), 26.0, 33.0, 44.0

    def pose_real(t):
        if t >= T_SEC:
            return SECUESTRO, 0.0
        u = min(max((t - T_GIRO) / D_GIRO, 0.0), 1.0)
        a = A_GIRO * (0.5 - 0.5 * math.cos(math.pi * u))
        w = A_GIRO * 0.5 * math.pi / D_GIRO * math.sin(math.pi * u) if 0 < u < 1 else 0.0
        # gira alrededor del CENTRO del cuerpo (0.3 m detras del L1): el L1 describe un arco
        cx = INICIO[0] - 0.3 * math.cos(INICIO[2])
        cy = INICIO[1] - 0.3 * math.sin(INICIO[2])
        yaw = INICIO[2] + a
        return (cx + 0.3 * math.cos(yaw), cy + 0.3 * math.sin(yaw), yaw), w

    ini = time.monotonic()
    k_imu = k_n = k_q = 0
    llamado = False
    while True:
        t = time.monotonic() - ini
        if t > T_FIN:
            break
        while k_imu * 0.002 <= t:
            ti = k_imu * 0.002
            _, w = pose_real(ti)
            m = Imu()
            m.header.stamp = sello(ti)
            m.angular_velocity.x, m.angular_velocity.y = rng.normal(0, 0.01, 2)
            m.angular_velocity.z = w + 0.002 + rng.normal(0, 0.01)
            a = rng.normal(0, 0.2, 3)
            m.linear_acceleration.x, m.linear_acceleration.y = a[0], a[1]
            m.linear_acceleration.z = G + a[2]
            pub_i.publish(m)
            if k_imu % 10 == 0:
                mv = TwistStamped()
                mv.header.stamp = sello(ti)
                # el centro no se mueve: el IMU (2.6 cm detras del centro) casi nada
                mv.twist.linear.x, mv.twist.linear.y = rng.normal(0, 0.02, 2)
                pub_v.publish(mv)
            k_imu += 1
        if (k_n + 1) * 0.1 <= t:
            t0 = k_n * 0.1
            partes, tiempos = [], []
            for j in range(5):                       # 5 trozos de 20 ms: el barrido con la pose de cada momento
                (x, y, yaw), _ = pose_real(t0 + 0.02 * j + 0.01)
                p = C.barrido(S, x, y, yaw, rng, densidad=0.05, raros=0.01)
                partes.append(p)
                tiempos.append(np.full(len(p), 0.02 * j + 0.01))
            p = np.vstack(partes)
            tau = np.concatenate(tiempos)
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
            k_n += 1
        if k_q * 0.05 <= t:
            girando = T_GIRO - 0.05 < t < T_GIRO + D_GIRO + 0.3
            secuestro = T_SEC - 0.5 < t < T_SEC + 1.0       # en el aire: no esta quieto
            pub_q.publish(Bool(data=not (girando or secuestro)))
            k_q += 1
        if t > T_SRV and not llamado:
            llamado = True
            cli.call_async(Trigger.Request())
        rclpy.spin_once(nodo, timeout_sec=0.0005)
    for pr in (fl, ub):
        os.killpg(os.getpgid(pr.pid), signal.SIGINT)
    salida_fl = fl.communicate(timeout=10)[0]
    salida_ub = ub.communicate(timeout=10)[0]
    nodo.destroy_node()
    rclpy.shutdown()
    if os.environ.get("SIM_VER"):
        print(salida_fl[-3000:])
        print(salida_ub[-3000:])
        for e in estados:
            print("  %5.1f s  %-9s coincide %s  %s" % (e["t"] - ini, e["modo"], e["coincide"], e["motivo"]))
    P = np.array(poses)
    if len(P) == 0:
        print("FAST-LIO no publico ninguna pose")
        print(salida_ub[-2000:])
        sys.exit(1)
    P[:, 0] -= ini

    def err(tt, real):
        k = np.argmin(np.abs(P[:, 0] - tt))
        return (math.hypot(P[k, 1] - real[0], P[k, 2] - real[1]),
                abs(math.degrees(math.atan2(math.sin(P[k, 4] - real[2]), math.cos(P[k, 4] - real[2])))), P[k])

    t_primera = P[0, 0]
    e1 = err(T_GIRO - 0.5, pose_real(T_GIRO - 0.5)[0])
    e2 = err(T_SEC - 1.0, pose_real(T_SEC - 1.0)[0])
    e3 = err(T_FIN - 0.5, SECUESTRO)
    modos = [(e.get("modo")) for e in estados]
    print("primera pose de FAST-LIO a los %.1f s (antes: esperando, sin publicar nada)" % t_primera)
    print("ubicado al arrancar (lejos del origen):  error %.1f cm, %.1f grados" % (100 * e1[0], e1[1]))
    print("despues de girar 120 grados en el sitio: error %.1f cm, %.1f grados" % (100 * e2[0], e2[1]))
    print("secuestro -> modos de go2_ubicar: %s" % " > ".join(m for i, m in enumerate(modos)
                                                             if i == 0 or m != modos[i - 1]))
    print("despues de 'go2v2 ubicar':               error %.1f cm, %.1f grados" % (100 * e3[0], e3[1]))
    print("FAST-LIO puso la pose %d veces: %s" % (len(reub), [(r["dx"], r["dy"], r["dyaw_grados"]) for r in reub]))
    ok = e1[0] < 0.08 and e1[1] < 2 and e2[0] < 0.10 and e2[1] < 3 and e3[0] < 0.10 and e3[1] < 3 and \
        "perdido" in modos
    print("OK sim ubicar" if ok else "FALLO sim ubicar")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
