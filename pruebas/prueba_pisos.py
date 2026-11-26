"""Grilla de rutas 27/10 (go2_v2/ruta.py): una pared NO se borra con una nube que solo trae piso, lo que se
mueve si se limpia, la escalera se puede cruzar con A*, y una grilla por piso. python3 pruebas/prueba_pisos.py"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ros_ws", "src", "go2_v2"))
from go2_v2.ruta import COD_BAJADA, ESCALERA, LIBRE, OBSTACULO, Grilla, GrillaPisos  # noqa: E402


def piso(x0, x1, y0, y1, z=0.0, paso=0.05):
    xs, ys = np.meshgrid(np.arange(x0, x1, paso), np.arange(y0, y1, paso))
    return np.c_[xs.ravel(), ys.ravel(), np.full(xs.size, z), np.zeros(xs.size)]


def pared(x, y0, y1, z0=0.0):
    ys = np.arange(y0, y1, 0.05)
    return np.c_[np.full(ys.size, x), ys, np.full(ys.size, z0 + 0.8), np.full(ys.size, 0.8)]


def probar_pared_no_se_borra():
    g = Grilla(res=0.1, lado=20.0)
    for _ in range(20):
        g.actualizar(np.vstack([piso(-1, 3, -1, 1), pared(2.05, -1, 1)]), 0.0)
    k = g.celda(2.05, 0.0)
    assert g.c[k] == OBSTACULO
    # 3 nubes donde en esa celda solo hay piso (pared cortada por la ventana, inclinacion...): sigue
    for _ in range(3):
        g.actualizar(piso(-1, 3, -1, 1), 0.0)
    assert g.c[k] == OBSTACULO, "una pared vista 20 veces no se borra con 3 nubes"
    # si de verdad ya no esta (se fue), con ~1-2 s de nubes se limpia
    for _ in range(12):
        g.actualizar(piso(-1, 3, -1, 1), 0.0)
    assert g.c[k] == LIBRE
    print("pared: sobrevive 3 nubes sin pared, se limpia si de verdad no esta")


def probar_escalera_cruzable():
    g = Grilla(res=0.1, lado=20.0)
    # pasillo con paredes a los costados y una escalera (codigo de go2_terreno) al medio
    nube = [piso(-1, 6, -0.6, 0.6), pared(-1, -0.6, 0.6)]
    for x in np.arange(-1, 6, 0.05):
        nube.append(np.array([[x, -0.65, 0.8, 0.8], [x, 0.65, 0.8, 0.8]]))
    esc = piso(2.0, 3.5, -0.6, 0.6, -0.3)
    esc[:, 3] = COD_BAJADA
    nube.append(esc)
    g.actualizar(np.vstack(nube), 0.0, t=1.0)
    assert g.c[g.celda(2.7, 0.0)] == ESCALERA
    camino = g.planificar((0.0, 0.0), (5.0, 0.0))
    assert camino is not None, "A* tiene que poder cruzar la escalera"
    print("escalera: celdas marcadas (%d), A* la cruza" % int((g.c == ESCALERA).sum()))


def probar_pisos():
    gp = GrillaPisos(salto=1.2, confirmar_s=2.0, res=0.1, lado=20.0)
    abajo = np.vstack([piso(-2, 2, -2, 2, 0.0), pared(1.5, -1, 1, 0.0)])
    for k in range(10):
        gp.actualizar(abajo, 0.0, t=k * 0.1)
    assert gp.c[gp.celda(1.5, 0.0)] == OBSTACULO and gp.actual == 0
    # subio la escalera: piso a 2.6 m, otra distribucion (la pared de abajo no esta)
    arriba = piso(-2, 2, -2, 2, 2.6)
    arriba[:, 2] = 2.6
    t = 1.0
    for k in range(40):
        t += 0.1
        gp.actualizar(arriba, 2.6, t=t)
    assert gp.actual == 1 and len(gp.pisos) == 2, (gp.actual, len(gp.pisos))
    assert gp.c[gp.celda(1.5, 0.0)] == LIBRE, "arriba no tiene la pared de abajo"
    # lo de abajo (visto por el hueco de la escalera) no ensucia la grilla de arriba
    gp.actualizar(np.vstack([arriba, pared(-1.0, -1, 1, 0.0)]), 2.6, t=t + 0.1)
    assert gp.c[gp.celda(-1.0, 0.0)] != OBSTACULO
    # baja otra vez: vuelve a la grilla de abajo, con su pared
    for k in range(40):
        t += 0.1
        gp.actualizar(abajo, 0.02, t=t)
    assert gp.actual == 0 and gp.c[gp.celda(1.5, 0.0)] == OBSTACULO
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "g.npz")
        gp.guardar(f)
        gq = GrillaPisos(res=0.1, lado=20.0)
        gq.cargar(f)
        assert len(gq.pisos) == 2 and gq.actual == 0 and gq.c[gq.celda(1.5, 0.0)] == OBSTACULO
        # una grilla vieja (un piso) tambien se carga
        g1 = Grilla(res=0.1, lado=20.0)
        g1.c[g1.celda(3, 3)] = OBSTACULO
        g1.guardar(f)
        gq.cargar(f)
        assert gq.c[gq.celda(3, 3)] == OBSTACULO
    print("pisos: grilla nueva al subir 2.6 m, vuelve a la de abajo al bajar, guarda/carga %d pisos" % len(gp.pisos))


if __name__ == "__main__":
    probar_pared_no_se_borra()
    probar_escalera_cruzable()
    probar_pisos()
    print("OK pisos")
