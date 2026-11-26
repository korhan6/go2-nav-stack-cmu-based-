"""Rotacion de la IMU del L1 medida contra la del cuerpo (go2_v2/calib_giro.py).
python3 pruebas/prueba_calib_giro.py"""
import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ros_ws", "src", "go2_v2"))
from go2_v2 import calib_giro as CG  # noqa: E402
from go2_v2 import transformacion as T  # noqa: E402


def rot(eje, grados):
    eje = np.asarray(eje, float) / np.linalg.norm(eje)
    K = T.antisimetrica(eje)
    a = math.radians(grados)
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def probar():
    rng = np.random.default_rng(3)
    R_real = rot([0.26, 0.01, -0.97], 57.0)          # lo medido en el perro de Korhan (crudo_2)
    cg = CG.CalibGiro()
    # solo GIRANDO en el piso (lo que hace 'go2v2 calibrar'): cabeceo/rolido no se pueden medir
    for _ in range(3000):
        b = np.array([0.02, 0.02, 1.0]) * rng.normal(0, 0.8, 3)
        cg.agregar(R_real.T @ b + rng.normal(0, 0.05, 3), b)
    assert not cg.lista() and cg.estimar() is None, "solo girando no alcanza"
    # caminando (el trote mueve cabeceo y rolido), con ruido y pasos de las patas
    for _ in range(4000):
        b = np.array([0.6, 0.5, 0.8]) * rng.normal(0, 1, 3)
        cg.agregar(R_real.T @ b + rng.normal(0, 0.1, 3), b + rng.normal(0, 0.05, 3))
    assert cg.lista()
    R, res, sin = cg.estimar()
    err = CG.angulo_entre(R, R_real)
    assert err < 1.0, err
    assert res < 0.5 * sin
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "imu_rot.yaml")
        CG.guardar(f, R, {"pares": cg.n})
        assert CG.angulo_entre(CG.leer(f), R) < 1e-3
        # la calibracion de CMU + esta rotacion: transformacion la usa en lugar de las proyecciones
        cal, ok = T.leer_calibracion(os.path.join(d, "no_existe.yaml"), f)
        assert cal["rot_imu_medida"] and CG.angulo_entre(cal["rot_imu"], R) < 1e-3
        cal2, _ = T.leer_calibracion(os.path.join(d, "no_existe.yaml"), os.path.join(d, "tampoco.yaml"))
        assert not cal2["rot_imu_medida"]
        with open(f, "w") as fh:
            fh.write("rot_imu: [1, 2, 3]\n")
        assert CG.leer(f) is None                      # roto: se ignora
    print("calib giro: solo girando no alcanza; caminando mide la rotacion con %.2f grados de error "
          "(residuo %.2f -> %.2f rad/s)" % (err, sin, res))


def probar_sesgo():
    rng = np.random.default_rng(5)
    b = np.array([0.0015, -0.0024, 0.0033])          # lo que quedaba sin corregir en crudo_2 (rad/s)
    s = CG.SesgoGiro()
    t = 0.0
    # caminando (el cuerpo gira): no se mide nada
    for _ in range(1000):
        t += 0.004
        w = rng.normal(0, 0.5, 3)
        s.corregir(t, w + b, w, t)
    assert not s.listo() and np.allclose(s.sesgo, 0)
    # quieto 6 s: se mide
    for _ in range(1500):
        t += 0.004
        s.corregir(t, b + rng.normal(0, 0.01, 3), rng.normal(0, 0.004, 3), t)
    assert s.listo() and np.linalg.norm(s.sesgo - b) < 0.0012, s.sesgo
    # sin /lowstate (no se sabe si esta quieto): no toca el sesgo
    antes = s.sesgo.copy()
    for _ in range(500):
        t += 0.004
        s.corregir(t, b + 0.3, None, None)
    assert np.allclose(s.sesgo, antes)
    print("sesgo del giro: se mide solo con el perro quieto (%.4f rad/s de error)" % np.linalg.norm(s.sesgo - b))


if __name__ == "__main__":
    probar()
    probar_sesgo()
    print("OK calib giro")
