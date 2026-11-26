"""30/10 noche: el perro se UBICA en un mapa guardado mirando las paredes (go2_v2/localizar.py), en una casa simulada.
python3 pruebas/prueba_localizar.py"""
import math
import os
import sys
import tempfile
import time

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "..", "ros_ws", "src", "go2_v2"))
sys.path.insert(0, AQUI)
import casa_sim as C  # noqa: E402
from go2_v2.filtros import escribir_pcd  # noqa: E402
from go2_v2.localizar import MapaParedes, barrido_paredes, envolver, leer_pcd  # noqa: E402


def error(r, x, y, yaw):
    return math.hypot(r["x"] - x, r["y"] - y), abs(math.degrees(envolver(r["yaw"] - yaw)))


def main():
    rng = np.random.default_rng(7)
    S = C.casa()
    nube = C.mapa(S, rng)
    # el PCD ida y vuelta (como lo guarda go2_mapa y lo lee go2_ubicar)
    ruta = os.path.join(tempfile.mkdtemp(), "mapa.pcd")
    escribir_pcd(ruta, nube)
    leida = leer_pcd(ruta)
    assert leida.shape == nube.shape and np.allclose(leida, nube, atol=1e-5)
    t0 = time.perf_counter()
    M = MapaParedes(leida)
    print("mapa: piso %.3f m, %d puntos de pared, %.1f x %.1f m, preparado en %.2f s"
          % (M.piso, len(M.paredes), M.ancho, M.alto, time.perf_counter() - t0))
    assert abs(M.piso + C.ALTO) < 0.03

    # 1) BUSQUEDA GLOBAL desde varios lugares de la casa (sin pista), con una persona al lado en uno
    poses = [(2.0, 3.0, 0.3, None), (7.0, 2.4, 2.6, (7.6, 2.0)), (3.0, 5.8, -1.2, None), (6.4, 5.0, 1.9, None),
             (1.2, 1.5, -2.9, None)]
    for x, y, yaw, persona in poses:
        p = C.barrido(S, x, y, yaw, rng, persona=persona)
        xy, piso = barrido_paredes(p)
        assert abs(piso + C.ALTO) < 0.04, piso
        r = M.buscar(xy)
        dp, dg = error(r, x, y, yaw)
        print("  global (%.1f, %.1f, %4.0f gr)%s: error %.1f cm %.1f gr, coincide %.2f (2o %.2f), %d puntos, %.0f ms"
              % (x, y, math.degrees(yaw), " + persona" if persona else "", 100 * dp, dg, r["coincide"],
                 r["segundo"], r["puntos"], r["ms"]))
        assert dp < 0.06 and dg < 2.0, r
        assert r["coincide"] > 0.6 and not r["ambiguo"], r
        assert r["ms"] < 15000

    # 2) con PISTA corrida 0.5 m y 20 grados (la ultima pose guardada, o lo que marcas en RViz): converge
    x, y, yaw = 2.0, 3.0, 0.3
    xy, _ = barrido_paredes(C.barrido(S, x, y, yaw, rng))
    r = M.buscar(xy, pista=(x + 0.4, y - 0.3, yaw + math.radians(20)))
    dp, dg = error(r, x, y, yaw)
    print("  con pista corrida 0.5 m / 20 gr: error %.1f cm %.1f gr, %.0f ms" % (100 * dp, dg, r["ms"]))
    assert dp < 0.06 and dg < 2.0

    # 3) pista EQUIVOCADA (lo levantaron y lo dejaron en otra pieza): con pista no encaja -> se ve en 'coincide'
    r = M.buscar(xy, pista=(6.5, 5.5, 0.0))
    print("  pista equivocada: coincide %.2f (hay que buscar en todo el mapa)" % r["coincide"])
    assert r["coincide"] < 0.45

    # 4) el CUERPO INCLINADO 4 grados (nivelado con la vertical de la IMU)
    roll, pitch = math.radians(2.5), math.radians(-4.0)
    p = C.barrido(S, 3.0, 5.8, -1.2, rng, roll=roll, pitch=pitch)
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    Rb = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    arriba = Rb.T @ np.array([0.0, 0.0, 1.0])
    xy, _ = barrido_paredes(p, arriba=arriba)
    r = M.buscar(xy)
    dp, dg = error(r, 3.0, 5.8, -1.2)
    print("  cuerpo inclinado 4 gr, nivelado con la IMU: error %.1f cm %.1f gr" % (100 * dp, dg))
    assert dp < 0.06 and dg < 2.0

    # 5) 'coincide' en la pose buena vs corrida 20 cm (lo que vigila go2_ubicar mientras camina)
    xy, _ = barrido_paredes(C.barrido(S, 7.0, 2.4, 2.6, rng))
    def en_mundo(px, py, a):
        c, s = math.cos(a), math.sin(a)
        return np.c_[px + c * xy[:, 0] - s * xy[:, 1], py + s * xy[:, 0] + c * xy[:, 1]]
    bien = M.coincide(en_mundo(7.0, 2.4, 2.6))
    mal = M.coincide(en_mundo(7.2, 2.4, 2.6))
    girado = M.coincide(en_mundo(7.0, 2.4, 2.6 + math.radians(8)))
    print("  coincide: pose buena %.2f, corrida 20 cm %.2f, girada 8 gr %.2f" % (bien, mal, girado))
    assert bien > 0.7 and mal < 0.45 and girado < 0.45

    # 6) una pieza SIMETRICA vacia: desde el centro es ambigua (no adivina)
    S2 = C.sala_vacia()
    M2 = MapaParedes(C.mapa(S2, rng))
    xy, _ = barrido_paredes(C.barrido(S2, 2.5, 2.0, 0.4, rng))
    r = M2.buscar(xy)
    print("  pieza vacia simetrica: coincide %.2f, segundo %.2f -> ambiguo=%s" % (r["coincide"], r["segundo"],
                                                                                   r["ambiguo"]))
    assert r["ambiguo"]
    print("OK localizar")


if __name__ == "__main__":
    main()
