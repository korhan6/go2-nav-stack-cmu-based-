"""01/11 tarde (4): 'giro el perro en su sitio y en RViz se corre en circulo'. Esto dice DE QUIEN es el circulo.

Mientras giras el perro en el sitio con el control (2 vueltas, despacio, y quieto al final), junta:
  * el SLAM (/state_estimation: la pose del L1, 0.3 m delante del centro del cuerpo),
  * la odometria PROPIA de Unitree (/sportmodestate: patas + IMU del cuerpo, no sabe nada del lidar),
  * si FAST-LIO esta recibiendo la velocidad de las patas (/go2/vel_patas_slam).
y compara: si las patas dicen que el centro del cuerpo no se movio y el SLAM dice que dio un circulo, el error es del
SLAM (y el radio del circulo dice cual); si las dos dicen circulo, el perro de verdad gira alrededor de otro punto.

    bash ~/go2v2/diagnostico/giro.sh          (con la v2 lanzada; deja ~/go2v2/diagnostico/giro_FECHA.csv)
    python3 prueba_giro.py [segundos]         (dentro del contenedor)
"""
import math
import os
import sys
import time

import numpy as np

L1_X = 0.30          # m: el L1 delante del centro del cuerpo (sensorOffsetX)


def ajustar_circulo(xy):
    """Circulo por minimos cuadrados (algebraico) -> (centro (2,), radio) o (None, None)."""
    xy = np.asarray(xy, np.float64)
    if len(xy) < 10:
        return None, None
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy ** 2).sum(axis=1)
    try:
        s = np.linalg.lstsq(A, b, rcond=None)[0]
    except np.linalg.LinAlgError:
        return None, None
    c = s[:2]
    r2 = s[2] + c @ c
    return (c, math.sqrt(r2)) if r2 > 0 else (None, None)


def analizar(slam, uni, n_vel, dur):
    """slam: [(t, x, y, yaw)] del L1; uni: [(t, x, y, yaw)] del cuerpo segun Unitree. -> lineas de texto."""
    L = []
    if len(slam) < 20:
        return ["no llego /state_estimation (%d mensajes): esta lanzada la v2?" % len(slam)]
    S = np.array(slam, np.float64)
    ys = np.unwrap(S[:, 3])
    cs = S[:, 1:3] - L1_X * np.c_[np.cos(ys), np.sin(ys)]          # centro del cuerpo segun el SLAM
    giro_s = float(ys[-1] - ys[0])
    vueltas = abs(giro_s) / (2 * math.pi)
    L.append("giro segun el SLAM: %.0f grados (%.1f vueltas) en %.0f s" % (math.degrees(giro_s), vueltas, dur))
    if abs(giro_s) < math.pi:
        L.append("OJO: giro menos de media vuelta: gira el perro en el sitio 2 vueltas con el control y repeti")
    # el SLAM: cuanto se movio el centro del cuerpo y que circulo hace el L1
    d_s = np.hypot(*(cs - cs[0]).T)
    L.append("SLAM: el CENTRO del cuerpo se alejo hasta %.1f cm del lugar de arranque y termino a %.1f cm" % (
        100 * d_s.max(), 100 * d_s[-1]))
    w = np.gradient(ys, S[:, 0])
    gir = np.abs(w) > 0.2
    c_s, r_s = ajustar_circulo(S[gir, 1:3]) if gir.sum() >= 10 else (None, None)
    if r_s is not None:
        L.append("SLAM: girando, el L1 da un circulo de radio %.1f cm (si el perro gira sobre su centro: ~%.0f cm)" % (
            100 * r_s, 100 * L1_X))
    # Unitree (patas + IMU del cuerpo)
    r_u, d_u, giro_u = None, None, None
    if len(uni) >= 20:
        U = np.array(uni, np.float64)
        yu = np.unwrap(U[:, 3])
        giro_u = float(yu[-1] - yu[0])
        d_u = np.hypot(*(U[:, 1:3] - U[0, 1:3]).T)
        L.append("PATAS (Unitree): giro %.0f grados; el centro del cuerpo se alejo hasta %.1f cm y termino a %.1f cm" % (
            math.degrees(giro_u), 100 * d_u.max(), 100 * d_u[-1]))
        wu = np.gradient(yu, U[:, 0])
        gu = np.abs(wu) > 0.2
        l1u = U[:, 1:3] + 0.28945 * np.c_[np.cos(yu), np.sin(yu)]
        _, r_u = ajustar_circulo(l1u[gu]) if gu.sum() >= 10 else (None, None)
        if abs(giro_u) > 0.5:
            L.append("el SLAM ve girar %.1f %% %s que la IMU del cuerpo" % (
                100 * abs(abs(giro_s) / abs(giro_u) - 1), "MAS" if abs(giro_s) > abs(giro_u) else "menos"))
    else:
        L.append("no llego /sportmodestate de Unitree (%d mensajes): no puedo comparar con las patas" % len(uni))
    L.append("velocidad de las patas a FAST-LIO (/go2/vel_patas_slam): %.0f por segundo%s" % (
        n_vel / max(dur, 1e-3), " (no la esta usando)" if n_vel == 0 else ""))
    # veredicto
    L.append("")
    s_mal = d_s.max() > 0.06 or d_s[-1] > 0.04
    if d_u is None:
        L.append("VEREDICTO: sin las patas no se de quien es el circulo. SLAM: %s" % (
            "se corre" if s_mal else "bien"))
    elif not s_mal:
        L.append("VEREDICTO: el SLAM gira BIEN (el centro no se movio mas de %.0f cm)." % (100 * d_s.max()))
    elif d_u.max() < 0.05:
        L.append("VEREDICTO: el perro gira EN EL SITIO (las patas: %.0f cm) pero el SLAM cree que el centro se mueve "
                 "%.0f cm: el ERROR ES DEL SLAM." % (100 * d_u.max(), 100 * d_s.max()))
        if r_s is not None:
            if abs(r_s - L1_X) > 0.04:
                L.append("  el L1 le da un circulo de %.0f cm en vez de ~%.0f: no ve bien donde esta el L1 respecto del "
                         "giro (brazo de palanca / velocidad de las patas)" % (100 * r_s, 100 * L1_X))
            else:
                L.append("  el circulo del L1 tiene el radio correcto (%.0f cm): se va corriendo de a poco (deriva), no "
                         "es el brazo de palanca" % (100 * r_s))
    elif abs(d_u.max() - d_s.max()) < 0.4 * max(d_s.max(), 1e-3):
        L.append("VEREDICTO: las PATAS TAMBIEN dicen que el centro se mueve (%.0f cm, el SLAM %.0f): el perro de verdad "
                 "no gira sobre su centro; RViz lo muestra bien." % (100 * d_u.max(), 100 * d_s.max()))
        if r_u is not None:
            L.append("  (girando, segun las patas el L1 da un circulo de %.0f cm)" % (100 * r_u))
    else:
        L.append("VEREDICTO: los dos se mueven pero distinto (patas %.0f cm, SLAM %.0f cm): mandale esto a Claude" % (
            100 * d_u.max(), 100 * d_s.max()))
    return L


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from geometry_msgs.msg import TwistStamped
    from nav_msgs.msg import Odometry
    dur = float(sys.argv[1]) if len(sys.argv) > 1 else 40.0
    rclpy.init()
    n = Node("go2_prueba_giro")
    slam, uni, cuenta = [], [], {"vel": 0}
    t0 = time.monotonic()

    def cb_odom(m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        slam.append((time.monotonic() - t0, m.pose.pose.position.x, m.pose.pose.position.y, yaw))

    def cb_sport(m):
        t = time.monotonic() - t0
        if uni and t - uni[-1][0] < 0.015:
            return                       # llega por /sportmodestate y /lf/sportmodestate: una sola
        uni.append((t, float(m.position[0]), float(m.position[1]), float(m.imu_state.rpy[2])))

    def cb_vel(_m):
        cuenta["vel"] += 1
    n.create_subscription(Odometry, "/state_estimation", cb_odom, qos_profile_sensor_data)
    n.create_subscription(TwistStamped, "/go2/vel_patas_slam", cb_vel, 20)
    try:
        from unitree_go.msg import SportModeState
        for top in ("/sportmodestate", "/lf/sportmodestate"):
            n.create_subscription(SportModeState, top, cb_sport, 10)
    except ImportError:
        print("sin unitree_go: no puedo leer las patas")
    print("\n  GIRA EL PERRO EN EL SITIO con el control: 2 vueltas completas, despacio, y dejalo QUIETO al final.")
    print("  (%.0f s; empieza ya)\n" % dur)
    ult = -1
    while time.monotonic() - t0 < dur:
        rclpy.spin_once(n, timeout_sec=0.1)
        s = int(dur - (time.monotonic() - t0))
        if s != ult and s % 5 == 0:
            print("  quedan %d s  (SLAM %d, patas %d)" % (s, len(slam), len(uni)))
            ult = s
    n.destroy_node()
    rclpy.try_shutdown()
    lineas = analizar(slam, uni, cuenta["vel"], dur)
    print("\n" + "\n".join(lineas) + "\n")
    carpeta = os.path.expanduser("~/.go2_v2/diagnostico")
    os.makedirs(carpeta, exist_ok=True)
    nombre = os.path.join(carpeta, time.strftime("giro_%Y%m%d_%H%M%S.csv"))
    with open(nombre, "w") as f:
        f.write("# " + "\n# ".join(lineas) + "\nfuente,t,x,y,yaw\n")
        for fuente, datos in (("slam", slam), ("patas", uni)):
            for r in datos:
                f.write("%s,%.3f,%.4f,%.4f,%.5f\n" % ((fuente,) + tuple(r)))
    print("datos: %s" % nombre)


if __name__ == "__main__":
    main()
