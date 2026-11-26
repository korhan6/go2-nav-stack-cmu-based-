"""Pruebas sin ROS (30/10): el guardian ya NO reinicia Point-LIO solo. Al pararse REVISA el SLAM (pose de antes de
echarse vs pose ya parado), detecta saltos a traves de un hueco sin pose, Point-LIO que renace en (0, 0), y frena
si el planificador local deja de publicar.

    python3 pruebas/prueba_guardian_slam.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ros_ws", "src", "go2_v2"))
from go2_v2.guardian_logica import API_MOVE, Guardian  # noqa: E402


def nuevo(**kw):
    base = dict(vigencia=0.25, periodo=0.02, odom_max=0.6, terreno_max=1.5, lidar_max=0.5, salto_vel=2.5,
                salto_giro=4.0, freewalk=True, path_max=0.6)
    base.update(kw)
    return Guardian(**base)


def alimentar(g, t, x=1.0, y=2.0, yaw=0.3, cmd=(0.3, 0.0, 0.0), path=True):
    g.pose(t, x, y, yaw)
    g.terreno(t)
    g.lidar(t)
    if path:
        g.path(t)
    g.orden(t, cmd[0], cmd[1], cmd[2], edad_odom=0.0)
    return g.paso(t)


def mueve(out):
    return any(api == API_MOVE and (abs(p["x"]) > 1e-3 or abs(p["z"]) > 1e-3) for api, p in out)


def correr(g, t0, t1, **kw):
    t, ult = t0, []
    while t < t1:
        ult = alimentar(g, t, **kw)
        t += 0.02
    return t, ult


def prueba_echarse_y_pararse_sano():
    g = nuevo()
    t, _ = correr(g, 0.0, 2.0)
    g.acostar(t)
    t, out = correr(g, t, t + 10.0, x=1.02, y=1.97, yaw=0.32)   # echado: la pose apenas se mueve
    assert not mueve(out)
    g.levantar(t)
    t, out = correr(g, t, t + 3.5, x=1.04, y=2.03, yaw=0.31)    # parandose: no camina, todavia revisando
    assert not mueve(out) and g.slam_dudoso
    t, out = correr(g, t, t + 2.0, x=1.04, y=2.03, yaw=0.31)
    assert not g.slam_dudoso, "pose igual que antes de echarse: deberia seguir con el mismo mapa"
    assert mueve(out), "ya revisado: deberia caminar"
    assert any("sano" in a for a in g.avisos)
    print("ok  echarse y pararse con el SLAM sano: sigue con el mismo mapa (sin reiniciar Point-LIO)")


def prueba_echarse_y_slam_corrido():
    g = nuevo()
    t, _ = correr(g, 0.0, 2.0)
    g.acostar(t)
    t, _ = correr(g, t, t + 5.0, x=1.0, y=2.0, yaw=0.3)
    # Point-LIO se fue de a poco mientras estaba echado (sin salto rapido)
    for k in range(200):
        alimentar(g, t, x=1.0 + 0.004 * k, y=2.0 - 0.003 * k, yaw=0.3 + 0.002 * k)
        t += 0.05
    g.levantar(t)
    t, out = correr(g, t, t + 8.0, x=1.8, y=1.4, yaw=0.7)
    assert g.slam_dudoso and g.slam_corrido is not None, "se corrio 1 m: tiene que quedar quieto"
    assert not mueve(out)
    assert "slam-reset" in g.slam_corrido
    g.slam_reiniciado(t)                                         # 'go2v2 slam-reset' (el completo)
    t, out = correr(g, t, t + 1.0, x=0.0005, y=0.0, yaw=0.0)
    assert not g.slam_dudoso and g.salto is None and mueve(out)
    print("ok  echarse con el SLAM corrido 1 m: quieto hasta 'go2v2 slam-reset'; despues camina")


def prueba_salto_en_hueco():
    g = nuevo()
    t, _ = correr(g, 0.0, 1.0, x=0.0, y=0.0)
    for k in range(50):                                          # camina a 0.8 m/s: no es salto
        alimentar(g, t, x=0.8 * 0.02 * k, y=0.0)
        t += 0.02
    assert g.salto is None
    x0 = 0.8 * 0.02 * 49
    t += 3.0                                                     # 3 s sin pose (Point-LIO colgado)
    alimentar(g, t, x=x0 + 2.0, y=1.0)                           # vuelve 2.2 m corrido: 0.7 m/s "promedio"
    assert g.salto is not None, "2.2 m a traves de un hueco de 3 s: es salto (antes no lo veia)"
    print("ok  salto a traves de un hueco sin pose: detectado (la cuenta de velocidad sola no lo veia)")


def prueba_pointlio_renace():
    g = nuevo()
    t, _ = correr(g, 0.0, 1.0, x=2.5, y=-1.0)
    t += 2.5
    alimentar(g, t, x=0.0, y=0.0, yaw=0.0)
    assert g.salto is not None and "reinicio solo" in g.salto
    print("ok  Point-LIO que se reinicia solo (vuelve a 0,0): detectado, quieto")


def prueba_planificador_callado():
    g = nuevo()
    t, out = correr(g, 0.0, 1.0)
    assert mueve(out)
    t, out = correr(g, t, t + 1.0, path=False)                   # el planificador dejo de publicar
    assert not mueve(out) and "planificador local" in (g.motivo_parada or "")
    t, out = correr(g, t, t + 0.5, path=True)
    assert mueve(out)
    print("ok  planificador local callado > 0.6 s: quieto (el pathFollower iria por el ultimo camino)")


def prueba_sin_path_nunca():
    g = nuevo()
    t, out = correr(g, 0.0, 1.0, path=False)                     # manual / sin planificador: no aplica
    assert mueve(out)
    print("ok  sin planificador local (nunca publico): no frena por eso")


if __name__ == "__main__":
    prueba_echarse_y_pararse_sano()
    prueba_echarse_y_slam_corrido()
    prueba_salto_en_hueco()
    prueba_pointlio_renace()
    prueba_planificador_callado()
    prueba_sin_path_nunca()
    print("TODAS OK")
