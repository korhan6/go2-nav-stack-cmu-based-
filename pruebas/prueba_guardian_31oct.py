"""Pruebas sin ROS (31/10) del guardian:
  * un hueco sin pose CAMINANDO (las patas dicen cuanto camino) no es salto; quieto si lo es;
  * manejando a mano (PS4 sin evasion: el 'manual' se prende y se apaga con el stick) el PARO no se repite;
  * 'deriva' no cuenta el rumbo (el perro se acomoda girando poco y el SLAM lo ve bien);
  * SHARE + L1 pide el SLAM-RESET solo con el perro quieto.

    python3 pruebas/prueba_guardian_31oct.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prueba_guardian_slam import alimentar, mueve, nuevo  # noqa: E402
from go2_v2.guardian_logica import BOTON  # noqa: E402


def patas(g, t0, t1, v):
    t = t0
    while t <= t1:
        g.patas_vel(t, v, 0.0, 0.0)
        t += 0.02


def prueba_hueco_caminando_no_es_salto():
    g = nuevo()
    t = 0.0
    while t < 2.0:
        alimentar(g, t, x=0.6 * t, y=0.0, yaw=0.0)
        g.patas_vel(t, 0.6, 0.0, 0.0)
        t += 0.02
    # 3 s sin pose (la nube se corto) pero las patas siguen: camino 1.8 m de verdad
    patas(g, t, t + 3.0, 0.6)
    t += 3.0
    alimentar(g, t, x=0.6 * t, y=0.0, yaw=0.0)
    assert g.salto is None, "camino 1.8 m en un hueco de 3 s y las patas lo dicen: NO es salto (%s)" % g.salto
    print("ok  hueco de 3 s caminando a 0.6 m/s (1.8 m): no es salto")


def prueba_hueco_quieto_si_es_salto():
    g = nuevo()
    t = 0.0
    while t < 2.0:
        alimentar(g, t, x=1.0, y=0.0, yaw=0.0, cmd=(0.0, 0.0, 0.0))
        g.patas_vel(t, 0.0, 0.0, 0.0)
        t += 0.02
    patas(g, t, t + 3.0, 0.0)
    t += 3.0
    alimentar(g, t, x=3.3, y=0.0, yaw=0.0)
    assert g.salto is not None, "quieto segun las patas y la pose aparece 2.3 m mas alla: ES salto"
    print("ok  hueco de 3 s QUIETO y la pose se fue 2.3 m: salto")


def prueba_hueco_sin_patas_como_antes():
    g = nuevo()
    t = 0.0
    while t < 2.0:
        alimentar(g, t, x=0.6 * t, y=0.0, yaw=0.0)
        t += 0.02
    t += 3.0
    alimentar(g, t, x=0.6 * t, y=0.0, yaw=0.0)
    assert g.salto is not None, "sin datos de las patas: la regla de antes (0.6 m a traves de un hueco)"
    print("ok  sin /go2/vel_patas: la regla de antes")


def prueba_manual_no_repite_paro():
    g = nuevo()
    t = 0.0
    while t < 1.0:
        alimentar(g, t, x=1.0, y=0.0, yaw=0.0)
        t += 0.02
    g.salto = "el SLAM salto (prueba)"
    g.avisos = []
    paros = 0
    for k in range(10):                          # el stick: 0.5 s moviendo (manual), 0.5 s suelto
        for _ in range(25):
            g.manual = (k % 2 == 0)
            alimentar(g, t, x=1.0, y=0.0, yaw=0.0)
            t += 0.02
    paros = sum(1 for a in g.avisos if a.startswith("PARO"))
    sigo = sum(1 for a in g.avisos if "datos al dia" in a)
    assert paros <= 1 and sigo == 0, "PARO %d veces y 'sigo' %d veces (antes: 5 y 5)" % (paros, sigo)
    print("ok  manejando a mano con el SLAM saltado: un solo PARO (antes uno cada vez que se soltaba el stick)")


def prueba_deriva_no_cuenta_rumbo():
    g = nuevo(deriva_m=0.08, deriva_grados=0.0, deriva_s=2.0)
    t = 0.0
    yaw = 0.0
    while t < 4.0:
        g.quieto(t, True)
        yaw += 0.03 * 0.02                       # se acomoda girando 1.7 grados/s
        alimentar(g, t, x=1.0, y=0.0, yaw=yaw, cmd=(0.0, 0.0, 0.0))
        t += 0.02
    assert g.deriva is None, g.deriva
    # y si la POSICION se corre, si
    x = 1.0
    while t < 8.0:
        g.quieto(t, True)
        x += 0.1 * 0.02                          # 10 cm/s con las patas quietas
        alimentar(g, t, x=x, y=0.0, yaw=yaw, cmd=(0.0, 0.0, 0.0))
        t += 0.02
    assert g.deriva is not None
    print("ok  deriva: girar un poco quieto no frena; correrse 10 cm/s quieto si")


def prueba_reset_solo_quieto():
    g = nuevo()
    t = 0.0
    while t < 1.0:
        alimentar(g, t)
        t += 0.02
    n = 13
    b = [0] * n
    b[BOTON["share"]] = 1
    g.joystick(t, b)
    b[BOTON["l1"]] = 1
    g.quieto(t, False)
    g.joystick(t + 0.02, b)
    assert not g.reset_pedido and any("se esta moviendo" in a for a in g.avisos)
    b2 = [0] * n
    b2[BOTON["share"]] = 1
    g.joystick(t + 0.04, b2)
    g.quieto(t + 0.06, True)
    g.joystick(t + 0.06, b)
    assert g.reset_pedido, "quieto + SHARE + L1: pide el reset"
    out = alimentar(g, t + 0.1)
    assert not mueve(out), "durante el reset no camina"
    g.reset_pedido = False
    g.slam_reiniciado(t + 5.0)
    assert g.salto is None
    print("ok  SHARE + L1: SLAM-RESET solo con el perro quieto; mientras renace no camina")


if __name__ == "__main__":
    prueba_hueco_caminando_no_es_salto()
    prueba_hueco_quieto_si_es_salto()
    prueba_hueco_sin_patas_como_antes()
    prueba_manual_no_repite_paro()
    prueba_deriva_no_cuenta_rumbo()
    prueba_reset_solo_quieto()
    print("OK guardian 31/10")
