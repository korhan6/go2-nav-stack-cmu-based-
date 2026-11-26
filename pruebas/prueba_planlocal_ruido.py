"""30/10: dos puntos sueltos del L1 en las diagonales del perro le prohibian girar ('no paso' y si pasaba).
Ahora un obstaculo necesita compania (campo.sueltos); lo real (pared, pata de silla) sigue.
python3 pruebas/prueba_planlocal_ruido.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ros_ws", "src", "go2_v2"))
from go2_v2.planlocal import PlanLocal, obstaculos_de_terreno  # noqa: E402


def pared(y0, x0=-1.5, x1=1.5):
    """Una pared como la deja go2_terreno: voxeles de 5 cm de 0.3 a 0.8 m de alto (intensidad = altura)."""
    xs = np.arange(x0, x1, 0.05)
    hs = np.arange(0.30, 0.80, 0.05)
    X, H = np.meshgrid(xs, hs)
    return np.c_[X.ravel(), np.full(X.size, y0), H.ravel() - 0.35, H.ravel()]


def main():
    pl = PlanLocal(holgura_min=0.05, sensor_x=0.3)
    sueltos = np.array([[0.28, -0.28, -0.1, 0.25], [-0.28, -0.28, -0.1, 0.25]])   # ruido del L1 (dos puntos)
    terreno = np.vstack([pared(0.50), sueltos])
    # meta 2 m ATRAS: tiene que girar en el sitio
    antes = pl.calcular(0.3, 0.0, 0.0, obstaculos_de_terreno(terreno, 0, 0, min_vecinos=1), -2.0, 0.0)
    ahora = pl.calcular(0.3, 0.0, 0.0, obstaculos_de_terreno(terreno, 0, 0), -2.0, 0.0)
    assert antes["motivo"] == "sin_avance", antes["motivo"]          # lo que pasaba: 'no pasa'
    assert ahora["motivo"] == "ok" and ahora["puede_girar"], ahora
    # una pata de silla de verdad (2 cm, de 0.3 a 0.7 m) a 0.30 m del costado: sigue siendo obstaculo
    pata = np.array([[0.0, 0.33, h - 0.35, h] for h in np.arange(0.30, 0.70, 0.05)])
    obs = obstaculos_de_terreno(np.vstack([terreno, pata]), 0, 0)
    assert any(abs(o[0]) < 1e-6 and abs(o[1] - 0.33) < 1e-6 for o in obs)
    r = pl.calcular(0.3, 0.0, 0.0, obs, -2.0, 0.0)
    assert not r["puede_girar"]                                       # la silla SI impide girar
    print("planlocal + ruido: 2 puntos sueltos ya no bloquean el giro (antes '%s'); una pata de silla si"
          % antes["motivo"])
    print("OK planlocal ruido")


if __name__ == "__main__":
    main()
