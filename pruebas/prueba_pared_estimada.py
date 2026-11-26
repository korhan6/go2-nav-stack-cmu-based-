"""09/11 noche: la exploracion ESTIMA la pared: un hueco de pared de 20-40 cm (el L1 ralo) no es un borde para ir a
taparlo; una puerta de 80 cm si. python3 pruebas/prueba_pared_estimada.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ros_ws", "src", "go2_v2"))
from go2_v2.explorar import Explorador  # noqa: E402
from go2_v2.ruta import DESCONOCIDO, LIBRE, OBSTACULO  # noqa: E402


class G(object):
    """grilla minima: 10 cm, 120 x 120 celdas, centro en (0, 0)"""
    res = 0.1
    n = 120

    def __init__(self):
        self.c = np.full((self.n, self.n), DESCONOCIDO, np.int8)

    def celda(self, x, y):
        return int(np.floor(x / self.res)) + self.n // 2, int(np.floor(y / self.res)) + self.n // 2

    def planificar(self, a, b, lo_mas_cerca=False):
        return [a, b]


def cuarto(hueco_m, donde=1.5):
    """cuarto de 4 x 4 m visto por dentro (libre), pared alrededor, y un hueco de 'hueco_m' en la pared de x = +2"""
    g = G()
    i0, j0 = g.celda(-2.0, -2.0)
    i1, j1 = g.celda(2.0, 2.0)
    g.c[i0:i1 + 1, j0:j1 + 1] = LIBRE
    g.c[i0, j0:j1 + 1] = OBSTACULO
    g.c[i1, j0:j1 + 1] = OBSTACULO
    g.c[i0:i1 + 1, j0] = OBSTACULO
    g.c[i0:i1 + 1, j1] = OBSTACULO
    if hueco_m > 0:
        _, ja = g.celda(0.0, donde - hueco_m / 2)
        n = int(round(hueco_m / g.res))
        g.c[i1, ja:ja + n] = DESCONOCIDO        # el L1 no vio ese pedazo de pared
    return g


def bordes(g, cerrar):
    e = Explorador(g, cerrar_m=cerrar, d_min=0.5)
    return e.fronteras((0.0, 0.0), 0.0), e.diag


if __name__ == "__main__":
    for hueco, cerrar, espera in ((0.2, 0.5, 0), (0.4, 0.5, 0), (0.8, 0.5, 1), (0.4, 0.0, 1)):
        fr, diag = bordes(cuarto(hueco), cerrar)
        tiene = 1 if fr else 0
        assert tiene == espera, (hueco, cerrar, fr, diag)
        print("ok  hueco de %2.0f cm, cerrar %.1f m -> %s (pared estimada: %d celdas)" % (
            100 * hueco, cerrar, "borde para explorar" if tiene else "pared estimada, no va", diag.get("pared_estimada", 0)))
    print("OK pared estimada")
