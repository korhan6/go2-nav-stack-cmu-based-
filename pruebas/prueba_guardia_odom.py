"""09/11: la guardia de la odometria de Unitree (patas.GuardiaOdom): cuando las patas mienten, FAST-LIO sigue solo con el
lidar. python3 pruebas/prueba_guardia_odom.py"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ros_ws", "src", "go2_v2"))
from go2_v2.patas import GuardiaOdom  # noqa: E402


def caminar(g, t0, t1, vu, vs, x0=0.0, dt=1 / 60.0, yaw=0.0):
    """Unitree avanza a vu m/s y el SLAM a vs m/s (10 Hz). Devuelve la ultima hora."""
    t, xu, xs, k = t0, x0, x0, 0
    while t < t1:
        xu += vu * dt
        xs += vs * dt
        g.unitree(t, xu, 0.0, yaw)
        if k % 6 == 0:
            g.slam(t, xs, 0.0)
        t += dt
        k += 1
    return t


def prueba_normal():
    g = GuardiaOdom()
    t = caminar(g, 0.0, 5.0, 0.5, 0.5)
    assert g.confiable(t), g.motivo
    print("ok  caminando normal (patas = lidar): las patas siguen yendo a FAST-LIO")


def prueba_salto():
    g = GuardiaOdom()
    t = caminar(g, 0.0, 2.0, 0.3, 0.3)
    m = g.unitree(t, 0.0, 0.0, 0.0)          # Unitree vuelve a 0 (reinicio): 0.6 m de golpe
    assert m and not g.confiable(t) and not g.mapa_ok(t), m
    assert g.confiable(t + 2.1) and g.mapa_ok(t + 2.1)
    print("ok  salto de la odometria de Unitree (reinicio / caida): corta 2 s y pausa el mapa (%s)" % m)


def prueba_patina():
    g = GuardiaOdom()
    t = caminar(g, 0.0, 1.5, 0.4, 0.4)
    t = caminar(g, t, t + 1.6, 0.4, 0.0, x0=0.6)   # Unitree sigue 'caminando', el lidar dice que no se mueve
    assert not g.confiable(t) and "PATINA" in g.motivo, g.motivo
    print("ok  pisa en el sitio / patina (Unitree 0.4 m/s, lidar quieto): corta (%s)" % g.motivo)


def prueba_inclinado_escalera_golpe():
    g = GuardiaOdom()
    g.inclinacion(0.5, 0.0, math.radians(9))         # 9 grados: caminando normal pasa (09/11: tope 12)
    assert g.confiable(0.5)
    g.inclinacion(1.0, 0.0, math.radians(15))
    assert not g.confiable(1.0) and g.confiable(2.1)
    g.maniobra_escalera(3.0, True)
    assert not g.confiable(10.0)
    g.maniobra_escalera(10.0, False)
    assert g.confiable(11.1)
    g.golpe(12.0)
    assert not g.confiable(13.0) and not g.mapa_ok(13.0) and g.confiable(14.1)
    print("ok  inclinado 15 grados (9 no), maniobra de escalera y golpe: corta mientras dura (+1-2 s)")


def prueba_slam_derrapa_girando():
    """09/11 noche: el lidar se mueve MAS que las patas (el SLAM derrapa en un giro): NO se corta (las patas tienen razon)"""
    g = GuardiaOdom()
    t = caminar(g, 0.0, 3.0, 0.05, 0.4)
    assert g.confiable(t), g.motivo
    print("ok  el SLAM se mueve mas que las patas (derrape en un giro): las patas siguen yendo a FAST-LIO")


def prueba_giro_en_sitio():
    """girando en el sitio el L1 (0.3 m adelante) da vueltas: la guardia recibe la del L1 de los dos lados -> no corta"""
    g = GuardiaOdom()
    t, k = 0.0, 0
    while t < 4.0:
        yaw = 1.0 * t
        x, y = 0.3 * math.cos(yaw), 0.3 * math.sin(yaw)
        g.unitree(t, x, y, yaw)
        if k % 6 == 0:
            g.slam(t, x, y)
        t += 1 / 60.0
        k += 1
    assert g.confiable(t), g.motivo
    print("ok  giro en el sitio a 1 rad/s: no corta")


if __name__ == "__main__":
    prueba_normal()
    prueba_salto()
    prueba_patina()
    prueba_inclinado_escalera_golpe()
    prueba_giro_en_sitio()
    prueba_slam_derrapa_girando()
    print("OK guardia odometria")
