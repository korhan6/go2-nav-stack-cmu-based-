"""30/10 noche: calibracion del L1 contra el cuerpo (go2_v2/calib_lidar.py) en la casa simulada: el montaje torcido se
recupera aunque el piso tenga pendiente (girando el perro), el sesgo de rango con el ancho entre dos paredes, y se
cuentan los puntos sueltos (domo) y bajo el piso (reflejos). python3 pruebas/prueba_calib_lidar.py"""
import math
import os
import sys
import tempfile

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "..", "ros_ws", "src", "go2_v2"))
sys.path.insert(0, AQUI)
import casa_sim as C  # noqa: E402
from go2_v2 import calib_lidar as CL  # noqa: E402
from go2_v2 import transformacion as T  # noqa: E402


def main():
    rng = np.random.default_rng(5)
    S = C.casa()
    x, y = 3.0, 5.8                                     # pieza de 5 x 2.5 m (paredes y = 4.5 y y = 7)
    R_err = CL.rot_rpy(math.radians(1.2), math.radians(-2.0), 0.0)      # el L1 montado torcido
    pendiente = np.array([0.006, -0.004])               # el piso: ~0.4 grados de pendiente
    vistas, info = [], None
    for k, rumbo in enumerate(np.radians([0.0, 90.0, 180.0, 270.0])):
        nubes = [C.barrido(S, x, y, rumbo, rng, densidad=0.3, raros=0.0) for _ in range(10)]
        p = np.vstack(nubes) @ R_err                    # lo que sale con la transformacion nominal
        c, s = math.cos(-rumbo), math.sin(-rumbo)
        u = np.array([pendiente[0], pendiente[1], 1.0])
        arriba = np.array([c * u[0] - s * u[1], s * u[0] + c * u[1], u[2]])   # la gravedad vista desde el cuerpo
        pl = CL.piso(p, rng)
        assert pl is not None
        e = CL.error_vista(pl["n"], arriba)
        vistas.append((e[0], e[1], rumbo))
        if k == 0:
            info = (pl, p)
    m = CL.montaje(vistas)
    print("montaje real: rolido 1.20, cabeceo -2.00 grados; medido: %.2f, %.2f (pendiente del piso %.2f grados, "
          "residuo %.3f)" % (math.degrees(m["roll"]), math.degrees(m["pitch"]), m["pendiente_grados"],
                             m["residuo_grados"]))
    assert m["separados"]
    assert abs(math.degrees(m["roll"]) - 1.2) < 0.15 and abs(math.degrees(m["pitch"]) + 2.0) < 0.15
    assert abs(m["pendiente_grados"] - math.degrees(np.linalg.norm(pendiente))) < 0.15
    # con UN rumbo solo, la pendiente se mezcla (lo dice: separados=False)
    m1 = CL.montaje(vistas[:1])
    print("con un solo rumbo: %.2f, %.2f (mezcla la pendiente del piso)" % (math.degrees(m1["roll"]),
                                                                           math.degrees(m1["pitch"])))
    assert not m1["separados"]
    # la correccion aplicada deja el piso derecho
    Rc = CL.rot_vec([m["roll"], m["pitch"], 0.0])
    pl, p = info
    pl2 = CL.piso(p @ Rc.T, rng)
    ang = math.degrees(math.acos(abs(pl2["n"][2])))
    print("piso despues de corregir: %.2f grados de la vertical del cuerpo (antes %.2f)"
          % (ang, math.degrees(math.acos(abs(pl["n"][2])))))
    assert ang < 0.3
    assert abs(pl["alto"] - C.ALTO) < 0.02, pl["alto"]

    # DISTANCIAS: el L1 suma 3 cm a todo; el ancho entre las paredes y = 4.5 y y = 7 (2.50 m con cinta)
    p = np.vstack([C.barrido(S, x, y, 0.0, rng, densidad=0.3, raros=0.0, sesgo=0.03) for _ in range(10)])
    pl = CL.piso(p, rng)
    ps = CL.paredes(p, pl["n"], pl["d"], rng)
    for w in ps:
        print("  pared %-9s a %.3f m (rms %.1f cm, %d puntos)" % (CL.nombre_direccion(w["direccion"]), w["dist"],
                                                                100 * w["rms"], w["puntos"]))
    a = CL.ancho_entre(ps)
    assert a is not None
    sesgo = (a[0] - 2.50) / a[3]
    print("ancho medido %.3f m (cinta 2.50): sesgo del rango %.1f cm (puesto: 3.0)" % (a[0], 100 * sesgo))
    assert abs(sesgo - 0.03) < 0.01
    izq = [w for w in ps if CL.nombre_direccion(w["direccion"]) == "IZQUIERDA"]
    assert izq and abs(izq[0]["dist"] - (7.0 - y) - 0.03) < 0.015

    # RUIDO: 40 puntos sueltos cerca (domo) y 25 bajo el piso (reflejos) por nube
    p = C.barrido(S, x, y, 0.0, rng, densidad=0.3, raros=0.0)
    az = rng.uniform(-math.pi, math.pi, 40)
    rr = rng.uniform(0.3, 0.75, 40)
    domo = np.c_[rr * np.cos(az), rr * np.sin(az), rng.uniform(-0.2, 0.3, 40)]
    az = rng.uniform(-math.pi, math.pi, 25)
    rr = rng.uniform(1.0, 3.0, 25)
    reflejo = np.c_[rr * np.cos(az), rr * np.sin(az), rng.uniform(-0.8, -0.45, 25)]
    pl = CL.piso(p, rng)
    limpio = CL.ruido(p, pl["n"], pl["d"])
    sucio = CL.ruido(np.vstack([p, domo, reflejo]), pl["n"], pl["d"])
    print("ruido limpio: %s; sucio: %s" % (limpio, sucio))
    assert limpio["bajo_piso"] < 5 and limpio["sueltos_cerca"] < 5
    assert sucio["bajo_piso"] >= 20 and sucio["sueltos_cerca"] >= 25

    # GUARDAR / LEER / APLICAR (go2_sensores): la nube corregida sale derecha
    ruta = os.path.join(tempfile.mkdtemp(), "calib_lidar.yaml")
    CL.escribir(ruta, math.degrees(m["roll"]), math.degrees(m["pitch"]), 0.0, 0.03, {"prueba": "si"})
    c = CL.leer(ruta)
    assert abs(c["roll"] - math.degrees(m["roll"])) < 1e-3 and abs(c["sesgo"] - 0.03) < 1e-6
    assert CL.leer(ruta + ".no") is None
    T.fijar_calibracion(CL.matriz_correccion(c), c["sesgo"])
    try:
        # una nube como llega del perro (marco del L1): q (desde el centro del L1, ejes del cuerpo) torcida por el
        # montaje, con 3 cm de mas en el rango, en los ejes del L1
        q = C.barrido(S, x, y, 0.0, rng, densidad=0.3, raros=0.0)
        r = np.linalg.norm(q, axis=1)
        l1 = ((q @ R_err) * ((r + 0.03) / r)[:, None]) @ T.R_NUBE
        cuerpo, _ = T.transformar_xyz(l1, caja_x_max=-10.0)
        err = np.linalg.norm(cuerpo - (q - np.array([0.0, 0.0, T.CAM_OFFSET])), axis=1)
        print("go2_sensores con la calibracion: error de la nube %.1f mm (mediana), %.1f mm (p95)"
              % (1000 * np.median(err), 1000 * np.percentile(err, 95)))
        assert np.percentile(err, 95) < 0.012
    finally:
        T.fijar_calibracion(np.eye(3), 0.0)
    print("OK calib lidar")


if __name__ == "__main__":
    main()
