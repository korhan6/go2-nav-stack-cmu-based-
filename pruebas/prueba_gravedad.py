"""La vertical para Point-LIO (go2_v2/gravedad.py): bytes de LowState, eleccion de la fuente y respaldo.
python3 pruebas/prueba_gravedad.py"""
import math
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ros_ws", "src", "go2_v2"))
from go2_v2 import gravedad as GR  # noqa: E402
from go2_v2 import transformacion as T  # noqa: E402


def lowstate(roll, pitch, yaw=0.4, giro=(0.1, -0.2, 0.3), q=None):
    x, y, z, w = T.quat_desde_euler(roll, pitch, yaw)
    b = bytearray(400)
    struct.pack_into("<4f", b, GR.OFS_QUAT, *(q or (w, x, y, z)))
    struct.pack_into("<3f", b, GR.OFS_GIRO, *giro)
    struct.pack_into("<3f", b, GR.OFS_RPY, roll, pitch, yaw)
    return bytes(b)


def probar():
    # bytes validos: arriba coherente con roll/pitch, y el giro del cuerpo
    u, rpy, giro = GR.imu_de_lowstate(lowstate(0.1, -0.2))
    assert T.angulo(u, T.arriba_de_rpy(0.1, -0.2)) < 1e-4 and abs(giro[2] - 0.3) < 1e-6
    r, p = T.roll_pitch_de_arriba(u)
    assert abs(r - math.degrees(0.1)) < 1e-3 and abs(p - math.degrees(-0.2)) < 1e-3
    # basura: corto, NaN, cuaternion no unitario, cuaternion que no coincide con el rpy
    assert GR.imu_de_lowstate(b"\x00" * 20) is None
    assert GR.imu_de_lowstate(lowstate(float("nan"), 0.0)) is None
    assert GR.imu_de_lowstate(lowstate(0.1, 0.1, q=(2.0, 0.0, 0.0, 0.0))) is None
    assert GR.imu_de_lowstate(lowstate(0.3, 0.0, q=(1.0, 0.0, 0.0, 0.0))) is None
    # fuente 'go2': espera hasta que llega el cuerpo; despues la vertical del cuerpo con modulo g
    g = GR.Gravedad(fuente="go2", espera_s=3.0, edad_max=0.5)
    g.l1(0.0, [0.0, 0.0, 9.8])
    assert g.vector(0.0) is None and g.estado == "esperando"
    g.cuerpo(0.5, T.arriba_de_rpy(0.05, 0.0))
    v = g.vector(0.5)
    assert g.estado == "go2" and abs(np.linalg.norm(v) - T.G) < 1e-9
    # deja de llegar el cuerpo -> el acelerometro del L1 (filtrado); vuelve -> otra vez el cuerpo
    for k in range(20):
        g.l1(0.6 + k * 0.05, [0.0, 0.3, 9.8])
    assert g.vector(1.6) is not None and g.estado == "l1"
    g.cuerpo(2.0, T.arriba_de_rpy(0.0, 0.0))
    g.vector(2.0)
    assert g.estado == "go2" and g.cambios == 3, (g.estado, g.cambios)
    # nunca llega el cuerpo: a los 3 s se pasa al L1 (con aviso)
    g2 = GR.Gravedad(fuente="go2", espera_s=3.0)
    g2.l1(0.0, [0.0, 0.0, 9.8])
    assert g2.vector(0.0) is None
    g2.l1(3.5, [0.0, 0.0, 9.8])
    assert g2.vector(3.5) is not None and g2.estado == "l1" and any("NO llega" in a for a in g2.avisos)
    # el filtro del L1 se come los golpes de las patas
    g3 = GR.Gravedad(fuente="l1", tau=0.1)
    rng = np.random.default_rng(0)
    for k in range(500):
        g3.l1(k * 0.004, np.array([0.0, 0.0, 9.81]) + rng.normal(0, 3.0, 3))
    assert T.angulo(g3.vector(2.0), [0, 0, 1]) < 4.0
    # inclinacion del mapa: SLAM nivelado -> 0; torcido 10 grados -> 10
    q = T.quat_desde_euler(0.1, -0.05, 1.0)
    assert GR.inclinacion_mapa(q, T.arriba_de_rpy(0.1, -0.05)) < 1e-6
    q2 = T.quat_desde_euler(0.1 + math.radians(10), -0.05, 1.0)
    assert abs(GR.inclinacion_mapa(q2, T.arriba_de_rpy(0.1, -0.05)) - 10.0) < 0.5
    print("gravedad: bytes de LowState, espera, cuerpo -> L1 -> cuerpo, respaldo a los 3 s, filtro, inclinacion")


if __name__ == "__main__":
    probar()
    print("OK gravedad")
