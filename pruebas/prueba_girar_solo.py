"""girar_solo.Giro contra un perro de mentira (atraso, zona muerta, escala, sigue girando al parar): da las vueltas pedidas
(+-10 grados), corta si no gira y si se traslada.
    python3 pruebas/prueba_girar_solo.py"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ros_ws", "src", "go2_v2"))
from go2_v2.girar_solo import Giro, leer_plan  # noqa: E402


def correr(grados, w=0.55, escala=1.03, muerta=0.25, tau=0.3, responde=True, deriva=0.0, rumbo0=3.0):
    g = Giro(grados, w)
    vel = []
    t, rumbo, wr, x = 0.0, rumbo0, 0.0, 0.0
    cmd, fin, motivo = 0.0, False, None
    dt = 0.01
    k = 0
    while t < 80:
        if k % 5 == 0 and not fin:
            cmd, fin, motivo = g.paso(t, math.atan2(math.sin(rumbo), math.cos(rumbo)), x, 0.0)
            if fin:
                cmd = 0.0
                t_fin = t
        obj = 0.0 if (abs(cmd) < muerta or not responde) else cmd * escala
        wr += (obj - wr) * dt / tau
        rumbo += wr * dt
        if not fin and 4.0 < t:
            vel.append(abs(wr))
        x += deriva * dt
        t += dt
        k += 1
        if fin and t - t_fin > 1.5:
            break
    correr.vel = sum(vel[:int(len(vel) * 0.7)]) / max(1, int(len(vel) * 0.7))
    correr.dur = t_fin if fin else t
    return math.degrees(rumbo - rumbo0), g, motivo


for escala in (0.52, 1.03):                       # 0.52: el perro del 01/11 (Move z 0.5 -> 0.26 rad/s)
    for gr in (720, -360, 90, -720):
        real, g, motivo = correr(gr, escala=escala)
        assert motivo is None and abs(real - gr) < 12, (escala, gr, real, motivo)
        if abs(gr) >= 360:
            assert abs(correr.vel - 0.55) < 0.08, (escala, gr, correr.vel)
        print("ok  perro que gira %.0f %% de lo mandado, giro %+5d: giro %+6.1f grados en %.0f s (%.2f rad/s de verdad, "
              "ganancia %.2f)" % (100 * escala, gr, real, correr.dur, correr.vel, g.ganancia))
real, g, motivo = correr(720, responde=False)
assert motivo and "no gira" in motivo, motivo
print("ok  si no gira corta: %s" % motivo)
real, g, motivo = correr(720, deriva=0.1)
assert motivo and "traslado" in motivo, motivo
print("ok  si se traslada corta: %s" % motivo)
assert leer_plan("quieto:10,giro:720,quieto:5,giro:-360,quieto:6")[3] == ("giro", -360.0)
print("OK girar_solo")
