"""Exploracion por fronteras, sin ROS: python3 pruebas/prueba_explorar.py
Un perro simulado (ve hasta 3.5 m, las paredes tapan, el piso se ve RALO como con el L1 y hay obstaculos
sueltos de ruido) arranca en un cuarto; del otro lado de una puerta hay otro cuarto y un pasillo. Tiene que
recorrer todo solo, terminar, y volver a donde empezo."""
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ros_ws", "src", "go2_v2"))
from go2_v2.explorar import Explorador  # noqa: E402
from go2_v2.ruta import DESCONOCIDO, LIBRE, OBSTACULO, Grilla, punto_adelante  # noqa: E402

RES = 0.1


def mundo():
    """Cuarto A (0..4 x 0..4), puerta en x=4 (y 1.5..2.5), cuarto B (4..9 x 0..4), pasillo (7..8 x 4..8)."""
    g = Grilla(res=RES, lado=30.0)
    pared = np.zeros((g.n, g.n), bool)
    piso = np.zeros((g.n, g.n), bool)

    def caja(x0, y0, x1, y1, m, v=True):
        i0, j0 = g.celda(x0, y0)
        i1, j1 = g.celda(x1, y1)
        m[i0:i1 + 1, j0:j1 + 1] = v
    caja(0, 0, 9, 4, piso)
    caja(7, 4, 8, 8, piso)
    for x0, y0, x1, y1 in ((-0.1, -0.1, 9.1, 0), (-0.1, 4, 7, 4.1), (8, 4, 9.1, 4.1), (-0.1, -0.1, 0, 4.1),
                           (9, -0.1, 9.1, 4.1), (4, 0, 4.1, 1.5), (4, 2.5, 4.1, 4), (6.9, 4, 7, 8.1),
                           (8, 4, 8.1, 8.1), (6.9, 8, 8.1, 8.1)):
        caja(x0, y0, x1, y1, pared)
    piso &= ~pared
    return g, pared, piso


def ver(g, pared, piso, pos, rng, alcance=3.5, ralo=0.3, ruido=3):
    """Lo que el L1 ve desde pos: piso (RALO: cada mirada se pierde 'ralo' de las celdas) y paredes, sin ver a
    traves de las paredes ni el piso a menos de 0.6 m; mas 'ruido' obstaculos sueltos falsos."""
    ci, cj = g.celda(pos[0], pos[1])
    r = int(alcance / RES)
    for i in range(max(0, ci - r), min(g.n, ci + r + 1)):
        for j in range(max(0, cj - r), min(g.n, cj + r + 1)):
            if not (pared[i, j] or piso[i, j]):
                continue
            d = math.hypot(i - ci, j - cj) * RES
            if d > alcance or (piso[i, j] and d < 0.6) or (piso[i, j] and rng.random() < ralo):
                continue
            n = int(d / (RES / 2)) + 1
            tapado = False
            for k in range(1, n):
                f = k / n
                a, b = int(round(ci + f * (i - ci))), int(round(cj + f * (j - cj)))
                if (a, b) != (i, j) and pared[a, b]:
                    tapado = True
                    break
            if not tapado:
                g.c[i, j] = OBSTACULO if pared[i, j] else LIBRE
    for _ in range(ruido):                                     # fantasmas sueltos
        i = ci + rng.integers(-r, r)
        j = cj + rng.integers(-r, r)
        if 0 <= i < g.n and 0 <= j < g.n and piso[i, j]:
            g.c[i, j] = OBSTACULO


def simular(ex, g, pared, piso, pos, rng, pasos=1500, detenido=lambda k: False, manual=lambda k: False):
    """El perro camina 0.5 m por paso hacia la meta que le da el explorador (como go2_metas + CMU)."""
    yaw, camino, modo, eventos, metas = 0.0, None, None, [], 0
    for k in range(pasos):
        t = k * 0.5
        for tipo, p in ex.paso(t, pos, yaw, modo, detenido(k), manual(k)):
            eventos.append((t, tipo, p))
            if tipo == "meta":
                metas += 1
                camino = g.planificar(pos, p, lo_mas_cerca=True)
                modo = "propio"
        if not ex.activo:
            break
        if detenido(k) or manual(k) or not camino or modo != "propio":
            continue
        q = punto_adelante(camino, 0.5)
        yaw = math.atan2(q[1] - pos[1], q[0] - pos[0])
        pos = q
        ver(g, pared, piso, pos, rng)
        obj = ex.objetivo
        if obj and math.hypot(obj[0] - pos[0], obj[1] - pos[1]) < 0.5:
            modo = "llego"
        elif obj:
            camino = g.planificar(pos, obj, lo_mas_cerca=True)
            if camino is None:
                modo = "sin_ruta"
    return pos, eventos, metas


def main():
    rng = np.random.default_rng(7)
    g, pared, piso = mundo()
    inicio = (1.0, 2.0)
    ver(g, pared, piso, inicio, rng)
    ex = Explorador(g)
    ex.empezar(0.0, inicio)
    t0 = time.perf_counter()
    pos, ev, metas = simular(ex, g, pared, piso, inicio, rng)
    ms = (time.perf_counter() - t0) * 1000
    tipos = [e[1] for e in ev]
    assert "fin" in tipos and "en_casa" in tipos, tipos[-5:]
    fin = [e[2] for e in ev if e[1] == "fin"][0]
    assert "completo" in fin, fin
    conocido = (g.c[piso] != DESCONOCIDO).mean()
    assert g.c[g.celda(8.5, 1.0)] != DESCONOCIDO and g.c[g.celda(7.5, 7.5)] != DESCONOCIDO, "no fue a todos lados"
    assert conocido > 0.85, conocido
    assert metas < 30, metas                                  # no se puso a pasear por los huequitos
    assert math.hypot(pos[0] - inicio[0], pos[1] - inicio[1]) < 0.8, pos   # volvio al inicio
    assert not ex.activo
    print("explorar: %d metas, %.0f%% del piso conocido (piso ralo + ruido), volvio al inicio, %.1f s de calculo"
          % (metas, conocido * 100, ms / 1000))

    # PAUSA (guardian) y CONTROL a mitad de camino: no saltea la frontera por "no avanza"
    rng = np.random.default_rng(1)
    g2, pared2, piso2 = mundo()
    ver(g2, pared2, piso2, inicio, rng)
    ex2 = Explorador(g2, sin_avance_s=5.0)
    ex2.empezar(0.0, inicio)
    simular(ex2, g2, pared2, piso2, inicio, rng, pasos=60,
            detenido=lambda k: 3 <= k < 30, manual=lambda k: 35 <= k < 55)
    assert not ex2.lista_negra, ex2.lista_negra

    # SIN AVANCE de verdad (trabado): lista negra y otra
    g3, pared3, piso3 = mundo()
    ver(g3, pared3, piso3, inicio, np.random.default_rng(2))
    ex3 = Explorador(g3, sin_avance_s=5.0)
    ex3.empezar(0.0, inicio)
    o = ex3.paso(0.0, inicio, 0.0, None)
    assert o and o[0][0] == "meta"
    primero = ex3.frontera
    o = []
    for k in range(1, 30):
        o += ex3.paso(k * 0.5, inicio, 0.0, "propio")
    assert ex3.lista_negra and ex3.lista_negra[0] == primero and o and ex3.frontera != primero

    # TIEMPO: tope -> termina y vuelve
    g4, pared4, piso4 = mundo()
    ver(g4, pared4, piso4, inicio, np.random.default_rng(3))
    ex4 = Explorador(g4, max_s=10.0)
    ex4.empezar(0.0, inicio)
    ex4.paso(0.0, inicio, 0.0, None)
    o = ex4.paso(11.0, (2.5, 2.0), 0.0, "propio")
    assert o[0][0] == "fin" and "tiempo" in o[0][1] and o[1] == ("meta", inicio) and ex4.volviendo

    # MAPA VACIO al arrancar: espera (no termina enseguida), y si sigue vacio avisa
    g5 = Grilla(res=RES, lado=30.0)
    ex5 = Explorador(g5)
    ex5.empezar(0.0, inicio)
    assert ex5.paso(0.0, inicio) == [] and ex5.paso(10.0, inicio) == [] and ex5.activo
    o = ex5.paso(16.0, inicio)
    assert o and o[0][0] == "fin" and "no encuentro" in o[0][1] and not ex5.activo

    # parar: no manda nada mas
    ex.empezar(0.0, inicio)
    ex.parar()
    assert ex.paso(1.0, inicio) == []
    print("OK explorar")


if __name__ == "__main__":
    main()
