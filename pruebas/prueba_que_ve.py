"""30/10 noche: 'go2v2 que-ve' (go2_v2/que_ve.py): que hay delante del perro y por que no avanza. python3 pruebas/prueba_que_ve.py"""
import math
import os
import sys
import zlib

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ros_ws", "src", "go2_v2"))
from go2_v2 import que_ve as Q  # noqa: E402


def main():
    # el L1 en (0.3, 0): el centro del cuerpo en el origen, mirando +x
    pose = (0.3, 0.0, 0.0)
    pared = np.array([[2.35, y, 0.0, h] for y in np.arange(-0.6, 0.6, 0.05) for h in np.arange(0.3, 0.8, 0.05)])
    suelto = np.array([[1.2, 0.0, 0.0, 0.35]])                       # un punto suelto del L1 (no cuenta)
    borde = np.array([[1.9 + dx, dy, 0.0, 1.4] for dx in (-0.025, 0.025) for dy in (-0.025, 0.025)])
    piso = np.array([[x, y, -0.32, 0.0] for x in np.arange(0.5, 3.0, 0.1) for y in np.arange(-1, 1, 0.1)])
    t = np.vstack([pared, suelto, borde, piso])
    an = Q.analizar(t, pose, None)
    print("delante:", {k: an[k] for k in ("terreno_obstaculo", "terreno_borde", "terreno_sueltos_delante")})
    assert abs(an["terreno_obstaculo"][0] - (2.35 - Q.NARIZ)) < 0.01        # la pared a 2.0 m de la nariz
    assert abs(an["terreno_borde"][0] - (1.875 - Q.NARIZ)) < 0.01
    assert abs(an["terreno_sueltos_delante"][0] - (1.2 - Q.NARIZ)) < 0.01
    # girado 90 grados: la pared queda a la derecha (no delante)
    an2 = Q.analizar(t, (0.0, -0.3, math.pi / 2), None)
    assert an2["terreno_obstaculo"] is None and an2["alrededor_obstaculo"][1] == "derecha"
    # la nube del L1 (marco 'body': el L1 en el origen, piso a -0.32)
    nube = np.vstack([np.c_[np.random.default_rng(1).uniform(0.3, 1.0, (400, 2)) - [0, 0.35], np.full(400, -0.32)],
                      [[1.5, 0.0, 0.1], [1.5, 0.02, 0.12], [1.52, 0.0, 0.1], [0.4, 0.3, 0.2]]])
    an3 = Q.analizar(None, pose, nube)
    print("nube:", an3["nube_delante"], "sueltos cerca:", an3["nube_sueltos_cerca"])
    assert an3["nube_delante"] is not None and abs(an3["nube_delante"][0] - (1.5 + Q.SENSOR_X - Q.NARIZ)) < 0.03
    assert an3["nube_sueltos_cerca"] == 1
    # veredictos
    v = Q.veredicto({"planlocal": {"motivo": "sin_avance"}, "guardian": {}}, an)
    print("sin_avance ->", v)
    assert "BORDE" in v and "ACERCA" in v
    assert "GUARDIAN" in Q.veredicto({"guardian": {"parado_por": "deriva"}}, an)
    assert "FRENO" in Q.veredicto({"guardian": {"freno": "adelante"}}, an3)
    assert "A*" in Q.veredicto({"metas": {"modo": "sin_ruta"}, "guardian": {}}, an)
    assert "NO SABE" in Q.veredicto({"ubicar": {"modo": "perdido", "motivo": "x"}, "guardian": {}}, an)
    assert "BORDE" in Q.veredicto({"planlocal": {"motivo": "bloqueado"}, "guardian": {}}, an)
    # la foto es un PNG valido
    png = Q.foto(an, camino=np.array([[0.2 * k, 0.0] for k in range(8)]))
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    largo = int.from_bytes(png[33:37], "big")
    datos = zlib.decompress(png[41:41 + largo])
    assert len(datos) == 800 * (1 + 800 * 3)
    print("OK que_ve")


if __name__ == "__main__":
    main()
