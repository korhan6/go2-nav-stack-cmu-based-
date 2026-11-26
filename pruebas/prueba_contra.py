"""18/11 SLAM CONTRA LAS PATAS (guardian_logica._contra), sin ROS. Lo del 18/11 21:36: el perro fue de frente y el SLAM se
fue ~0.7 m/s para atras. Tiene que frenar eso y NO frenar caminando normal (patas con escala 1.13 y 0.16 s de atraso,
patinando, girando en el sitio, en reversa, a 2.5 m/s, arrancando y frenando).

    python3 pruebas/prueba_contra.py
"""
import math
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "..", "ros_ws", "src", "go2_v2"))
from go2_v2 import guardian_logica as GL     # noqa: E402

FALLAS = []
SX = 0.3


def correr(v_slam, v_patas, T=6.0, giro=0.0, atraso=0.16, yaw0=0.0, ruido=0.0, desde=0.0):
    """v_slam(t) / v_patas(t) -> (vx, vy) en el marco del cuerpo. Pose a 10 Hz, patas a 50 Hz (atrasadas)."""
    import random
    rnd = random.Random(1)
    g = GL.Guardian(vx_max=0.4, salto_vel=2.5, salto_giro=4.0, sensor_x=SX, contra_m=0.35)
    cx = cy = 0.0
    yaw = yaw0
    dt = 0.02
    t = 100.0
    for i in range(int(T / dt)):
        t += dt
        tt = i * dt
        vx, vy = v_slam(tt)
        c, s = math.cos(yaw), math.sin(yaw)
        cx += (c * vx - s * vy) * dt
        cy += (s * vx + c * vy) * dt
        yaw += giro * dt
        if i % 5 == 0:
            g.pose(t, cx + SX * math.cos(yaw) + rnd.gauss(0, ruido), cy + SX * math.sin(yaw) + rnd.gauss(0, ruido), yaw)
        px, py = v_patas(max(0.0, tt - atraso))
        g.patas_vel(t, px, py, giro)
        if g.salto:
            return tt
    return None


def chequear(ok, texto):
    print("%s %s" % ("ok " if ok else "MAL", texto))
    if not ok:
        FALLAS.append(texto)


def rampa(v, t0=0.5, a=0.8):
    return lambda t: (0.0 if t < t0 else min(v, a * (t - t0)), 0.0)


if __name__ == "__main__":
    # lo del 18/11: el perro de frente a ~0.35 m/s, el SLAM para atras a 0.7 m/s
    r = correr(lambda t: (-0.7, 0.0) if t > 1.0 else (0.0, 0.0), lambda t: (0.35, 0.0) if t > 1.0 else (0.0, 0.0))
    chequear(r is not None and r < 2.6, "18/11: patas adelante, SLAM para atras -> PARO en %s s" % (
        None if r is None else round(r - 1.0, 2)))
    r = correr(lambda t: (0.0, 0.8) if 1.0 < t < 2.2 else (0.0, 0.0), lambda t: (0.0, 0.0))
    chequear(r is not None, "el SLAM se corre 0.8 m/s de costado con el perro quieto -> PARO")
    # lo que NO tiene que frenar
    casos = [
        ("caminando a 0.6 (patas x1.13, atraso 0.16 s)", lambda t: (0.6, 0.0), lambda t: (0.68, 0.0), 0.0),
        ("caminando a 2.5", lambda t: (2.5, 0.0), lambda t: (2.6, 0.0), 0.0),
        ("en reversa a 0.3", lambda t: (-0.3, 0.0), lambda t: (-0.33, 0.0), 0.0),
        ("en diagonal (omni) 0.4 / 0.4", lambda t: (0.4, 0.4), lambda t: (0.45, 0.4), 0.0),
        ("patinando: las patas 0.22, el SLAM 0.08", lambda t: (0.08, 0.0), lambda t: (0.22, 0.0), 0.0),
        ("girando en el sitio a 35 grados/s (el centro se corre 5 cm/s)", lambda t: (0.05, 0.0),
         lambda t: (0.02, 0.0), math.radians(35)),
        ("arranca a 0.8 m/s2 hasta 1.0 (SLAM detras de las patas)", rampa(1.0, 0.7), rampa(1.1, 0.5), 0.0),
        ("frena de 1.0 a 0 (patas frenan antes)", lambda t: (1.0 if t < 2 else max(0.0, 1.0 - 1.5 * (t - 2)), 0.0),
         lambda t: (1.0 if t < 1.8 else max(0.0, 1.0 - 1.5 * (t - 1.8)), 0.0), 0.0),
    ]
    for nombre, vs, vp, w in casos:
        r = correr(vs, vp, giro=w, ruido=0.01)
        chequear(r is None, "no frena: %s" % nombre)
    r = correr(lambda t: (0.6, 0.0), lambda t: (0.68, 0.0), yaw0=2.5, giro=0.2)
    chequear(r is None, "no frena: caminando y doblando con otro rumbo")
    # 19/11: girando en el sitio FAST-LIO (go2.girar_quieto) no publica /registered_scan: no es un corte
    g = GL.Guardian(vx_max=0.4, lidar_max=0.5, terreno_max=5.0, odom_max=0.0)
    g.terreno(10.0)
    g.lidar(10.0)
    for k in range(80):                       # 4 s girando, sin nube (10.0 -> 13.95)
        g.girando(10.0 + 0.05 * k, True)
    m1 = g._sin_datos(12.0)
    m2 = g._sin_datos(14.4)                   # termino de girar hace 0.45 s, todavia sin nube
    m3 = g._sin_datos(15.0)                   # 1.1 s despues de girar y sin nube: corte de verdad
    g2 = GL.Guardian(vx_max=0.4, lidar_max=0.5, terreno_max=5.0, odom_max=0.0)
    g2.terreno(10.0)
    g2.lidar(10.0)
    m4 = g2._sin_datos(10.7)                  # sin girar: como siempre
    g3 = GL.Guardian(vx_max=0.4, lidar_max=0.5, terreno_max=5.0, odom_max=0.0)
    g3.terreno(10.0)
    g3.lidar(10.0)
    for k in range(200):
        g3.girando(10.0 + 0.05 * k, True)
    m5 = g3._sin_datos(19.5)                  # 9.5 s girando sin nube: mas que girando_lidar_max (8 s)
    # el terreno tampoco se renueva girando (sale de la misma nube)
    g4 = GL.Guardian(vx_max=0.4, lidar_max=0.0, terreno_max=1.5, odom_max=0.0)
    g4.terreno(10.0)
    for k in range(60):
        g4.girando(10.0 + 0.05 * k, True)
    chequear(g4._sin_datos(12.5) is None and g4._sin_datos(14.0) is not None,
             "terreno viejo girando en el sitio: no para (2.5 s); 1 s despues de girar si")
    chequear(m1 is None and m2 is None and m3 is not None and m4 is not None and m5 is not None,
             "girando en el sitio sin nube: no para (2 s y al terminar); si para sin girar, 1 s despues y a los 9.5 s")
    print("OK contra" if not FALLAS else "FALLAN %d: %s" % (len(FALLAS), FALLAS))
    sys.exit(1 if FALLAS else 0)
