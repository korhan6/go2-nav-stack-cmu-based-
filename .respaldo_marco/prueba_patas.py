"""go2_patas sin ROS: relojes (tick y desfase seguido), LowState en bytes, QUIETO (ZUPT), golpe (mapa en pausa) y el
cruce IMU del L1 / cuerpo con el tiempo alineado.  python3 pruebas/prueba_patas.py"""
import math
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ros_ws", "src", "go2_v2"))
from go2_v2 import calib_giro as CG  # noqa: E402
from go2_v2 import patas as PT  # noqa: E402
from go2_v2.relojes import RelojLlegada, RelojMin, RelojTick  # noqa: E402


def lowstate_bytes(tick, pies, giro=(0.0, 0.0, 0.0), acel=(0.0, 0.0, 9.81)):
    b = bytearray(1180)
    b[0:4] = b"\x00\x01\x00\x00"
    struct.pack_into("<4f", b, 28, 1.0, 0.0, 0.0, 0.0)
    struct.pack_into("<3f", b, 44, *giro)
    struct.pack_into("<3f", b, 56, *acel)
    struct.pack_into("<3f", b, 68, 0.0, 0.0, 0.0)
    struct.pack_into("<4h", b, PT.OFS_PIE, *pies)
    struct.pack_into("<I", b, PT.OFS_TICK, tick)
    return bytes(b)


def probar_lowstate():
    d = PT.leer_lowstate(lowstate_bytes(987654, (10, 20, 30, 40), (0.1, 0.2, 0.3)))
    assert d["tick"] == 987654 and tuple(d["pies"]) == (10, 20, 30, 40)
    assert np.allclose(d["giro"], [0.1, 0.2, 0.3], atol=1e-6)
    # con rclpy y unitree_go (Docker): los offsets contra un LowState serializado de verdad
    try:
        from rclpy.serialization import serialize_message
        from unitree_go.msg import LowState
        m = LowState()
        m.imu_state.quaternion = [1.0, 0.0, 0.0, 0.0]
        m.imu_state.accelerometer = [0.0, 0.0, 9.8]
        m.foot_force = [1, 2, 3, 4]
        m.tick = 4242
        d = PT.leer_lowstate(serialize_message(m))
        assert d["tick"] == 4242 and tuple(d["pies"]) == (1, 2, 3, 4)
        extra = " (y contra un LowState serializado con rclpy)"
    except ImportError:
        extra = ""
    print("lowstate: tick y pies en los bytes" + extra)


def probar_relojes():
    rng = np.random.default_rng(2)
    # tick a 500 Hz; reloj del MCU 80 ppm mas rapido; llegada = verdad + 1 ms + temblor exponencial (cola)
    r = RelojTick()
    errores, prev = [], -1e9
    for k in range(60 * 500):
        verdad = 1000.0 + k * 0.002
        tick = int(round((k * 0.002) * (1 + 80e-6) * 1000.0)) + 5000
        llegada = verdad + 0.001 + rng.exponential(0.003)
        s = r.hora(llegada, tick)
        if s is not None:
            assert s > prev
            prev = s
            if k > 10 * 500:
                errores.append(s - (verdad + 0.001))
    e = np.abs(np.array(errores))
    assert r.valido() and e.max() < 0.002, e.max()
    # tick que no es un contador de ms (parser equivocado): no se usa
    r2 = RelojTick()
    for k in range(2000):
        r2.hora(1000.0 + k * 0.002, int(rng.integers(0, 2 ** 31)))
    assert not r2.valido()
    # respaldo por llegada: creciente y cerca
    rl = RelojLlegada()
    prev = -1e9
    errs = []
    lleg = 0.0
    for k in range(5000):
        verdad = 5.0 + k * 0.002
        lleg = max(lleg, verdad + 0.001 + rng.exponential(0.003))      # los mensajes llegan en orden
        s = rl.hora(lleg)
        assert s > prev
        prev = s
        if k > 500:
            errs.append(abs(s - verdad))
    assert np.median(errs) < 0.005
    # desfase SEGUIDO (nube/IMU del L1): el reloj del perro se corre 100 ppm; el fijo de antes se iba
    rm = RelojMin()
    fijo = None
    for k in range(10 * 60 * 250):
        verdad = 100.0 + k * 0.004
        sello = 7.0 + k * 0.004 * (1 + 100e-6)
        d = rm.actualizar(verdad + 0.001 + rng.exponential(0.002), sello)
        if d is not None and fijo is None:
            fijo = d
    err_seguido = abs((sello + d) - (verdad + 0.001))
    err_fijo = abs((sello + fijo) - (verdad + 0.001))
    assert err_seguido < 0.002 and err_fijo > 0.05, (err_seguido, err_fijo)
    print("relojes: tick con %.2f ms de error maximo (temblor de llegada de 3 ms); desfase seguido %.1f ms vs fijo "
          "%.0f ms a los 10 min" % (1000 * e.max(), 1000 * err_seguido, 1000 * err_fijo))


def probar_quietud():
    q = PT.Quietud()
    rng = np.random.default_rng(4)
    t = 0.0
    g0 = np.zeros(3)
    a0 = np.array([0.0, 0.0, 9.81])
    # parado (balanceo chico): quieto a los 0.3 s
    for _ in range(250):
        t += 0.002
        q.imu(t, g0 + rng.normal(0, 0.01, 3), a0 + rng.normal(0, 0.05, 3))
        q.deporte(t, (0.005, 0.0, 0.0), 0.01, (60, 60, 60, 60))
    assert q.quieto
    # EMPUJON: aceleracion de 3 m/s2 -> se suelta en la primera muestra
    q.imu(t + 0.002, g0, a0 + np.array([3.0, 0.0, 0.0]))
    assert not q.quieto
    t += 0.002
    # vuelve a quedarse quieto
    for _ in range(400):
        t += 0.002
        q.imu(t, g0 + rng.normal(0, 0.01, 3), a0 + rng.normal(0, 0.05, 3))
        q.deporte(t, (0.0, 0.0, 0.0), 0.0, (60, 60, 60, 60))
    assert q.quieto
    # orden de caminar (Move del guardian): no quieto aunque todavia no se mueva
    q.orden(t, 0.3, 0.0, 0.0)
    q.imu(t + 0.002, g0, a0)
    assert not q.quieto and q.motivo == "orden de caminar"
    t += 1.0
    for _ in range(200):
        t += 0.002
        q.imu(t, g0, a0)
        q.deporte(t, (0.0, 0.0, 0.0), 0.0, (60, 60, 60, 60))
    # las patas dicen que se mueve (lo arrastran)
    q.deporte(t, (0.2, 0.0, 0.0), 0.0, (60, 60, 60, 60))
    q.imu(t + 0.002, g0, a0)
    assert not q.quieto
    # lo LEVANTAN en brazos (sin apoyo, la IMU casi quieta): no quieto (si no, el ZUPT clavaria la pose)
    for _ in range(300):
        t += 0.002
        q.imu(t, g0, a0)
        q.deporte(t, (0.0, 0.0, 0.0), 0.0, (60, 60, 60, 60))
    assert q.quieto and q.base_pies is not None
    q.deporte(t, (0.0, 0.0, 0.0), 0.0, (5, 0, 3, 0))
    q.imu(t + 0.002, g0, a0)
    assert not q.quieto and "apoyo" in q.motivo
    print("quieto (ZUPT): parado si; empujon/orden/patas moviendose/levantado no; se suelta en 1 muestra")


def probar_golpe():
    g = PT.Golpe()
    rng = np.random.default_rng(5)
    t = 0.0
    # trotando: golpes de las patas de +-3 m/s2 a 2.5 Hz -> el mapa sigue
    for k in range(2000):
        t += 0.002
        a = np.array([0, 0, 9.81]) + np.array([0.5, 0.3, 3.0]) * math.sin(2 * math.pi * 2.5 * t) + rng.normal(0, 0.5, 3)
        assert g.imu(t, rng.normal(0, 0.3, 3), a, (0.05, 0.05, 0.0))
    # se cae: inclinado 60 grados -> el mapa en pausa, y 1 s despues de enderezarse vuelve
    assert not g.imu(t + 0.002, np.zeros(3), np.array([0, 0, 9.81]), (math.radians(60), 0.0, 0.0))
    assert not g.ok(t + 0.5)
    assert g.ok(t + 1.2)
    print("golpe: trotar no pausa el mapa; caerse si (y vuelve 1 s despues)")


def probar_cruce():
    rng = np.random.default_rng(6)
    hz = 250.0
    t = np.arange(0, 40, 1 / hz)
    w = 2 * math.pi * 2.5
    cuerpo = np.c_[0.8 * np.sin(w * t), 0.6 * np.cos(w * t), 0.4 * np.sin(2 * math.pi * 0.1 * t)]

    def rz(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    for R_real, atraso in ((rz(math.pi), 0.040), (np.eye(3), 0.050)):
        # la IMU del L1 mide el mismo giro, rotado, y su reloj esta 'atraso' s atrasado respecto del cuerpo
        l1 = (R_real.T @ cuerpo.T).T + rng.normal(0, 0.03, cuerpo.shape)
        c = PT.CruceIMU()
        for ti, gc, gl in zip(t, cuerpo, l1):
            c.cuerpo(ti, gc)
            c.l1(ti + atraso, gl)
        r = c.calcular(t[-1])
        esperado = PT.angulo_rot(R_real)
        assert abs(r["atraso_ms"] - 1000 * atraso) <= 5.0, r
        assert abs(r["rot_grados"] - esperado) < 3.0, r
        # lo que hacia antes (calib_giro, sin alinear el tiempo): inventa una rotacion con el atraso
        cg = CG.CalibGiro()
        n = int(atraso * hz)
        for gl, gc in zip(l1[n:], cuerpo[:-n]):
            cg.agregar(gl, gc)
        R_viejo = cg.estimar()[0]
        print("cruce IMU: real %3.0f grados y %2.0f ms -> medido %5.1f grados y %4.1f ms (el metodo viejo: %5.1f grados)"
              % (esperado, 1000 * atraso, r["rot_grados"], r["atraso_ms"], CG.angulo_entre(R_viejo, np.eye(3))))


def probar_frenada():
    """04/11: la velocidad de las patas no va a FAST-LIO al frenar / dejar de girar (segun la orden); arrancando si."""
    f = PT.Frenada()
    t = 0.0
    for _ in range(30):                                   # arranca y camina a 0.5 m/s: nunca se corta
        f.orden(t, 0.5 * min(1.0, t / 0.3), 0.0, 0.0)
        assert not f.activa(t), t
        t += 1 / 30.0
    f.orden(t, 0.0, 0.0, 0.0)                             # frena de golpe
    assert f.activa(t) and f.activa(t + 0.5) and not f.activa(t + 0.65), f.motivo
    assert f.n == 1 and f.motivo.startswith("frena")
    # quieto mandando ceros: nada
    for _ in range(40):
        t += 1 / 30.0
        f.orden(t, 0.0, 0.0, 0.0)
    assert not f.activa(t)
    # gira en el sitio y deja de girar
    for _ in range(30):
        t += 1 / 30.0
        f.orden(t, 0.0, 0.0, 1.0)
        assert not f.activa(t)
    t += 1 / 30.0
    f.orden(t, 0.0, 0.0, 0.0)
    assert f.activa(t) and f.motivo.startswith("deja de girar") and f.n == 2
    # 04/11 noche: girando con el control el pulgar sube y baja el giro (1.1 <-> 0.7 rad/s): NO es frenada
    for i in range(60):
        t += 1 / 30.0
        f.orden(t, 0.0, 0.0, 0.9 + 0.2 * math.sin(i))
    assert not f.activa(t) and f.n == 2, f.motivo
    # baja suave (< 0.12 m/s en 0.3 s): no es frenada
    f = PT.Frenada()
    t, v = 0.0, 0.5
    while v > 0.3:
        f.orden(t, v, 0.0, 0.0)
        assert not f.activa(t)
        t += 1 / 30.0
        v -= 0.003
    # StopMove caminando, y la orden que deja de llegar
    f.parar(t)
    assert f.activa(t) and f.motivo == "StopMove"
    f = PT.Frenada()
    f.orden(0.0, 0.4, 0.0, 0.0)
    assert not f.activa(0.2) and f.activa(0.35) and f.motivo == "la orden dejo de llegar"
    assert not f.activa(0.95)
    # StopMove con el perro ya quieto: no cuenta
    f = PT.Frenada()
    f.orden(0.0, 0.0, 0.0, 0.0)
    f.parar(0.1)
    assert not f.activa(0.1)
    print("frenada OK")


if __name__ == "__main__":
    probar_lowstate()
    probar_relojes()
    probar_quietud()
    probar_golpe()
    probar_cruce()
    probar_frenada()
    # 30/10 noche: la velocidad de /sportmodestate viene en el marco de ODOMETRIA de Unitree: al cuerpo con su orientacion
    import math as _m
    q = (_m.cos(_m.pi / 4), 0.0, 0.0, _m.sin(_m.pi / 4))         # w x y z: rumbo 90 grados
    v = PT.vel_cuerpo([0.0, 0.5, 0.0], q)                         # en odometria va hacia +y = adelante del perro
    assert np.allclose(v, [0.5, 0.0, 0.0], atol=1e-6), v
    q = (_m.cos(0.05), _m.sin(0.05), 0.0, 0.0)                    # rolido 5.7 grados
    v = PT.vel_cuerpo([0.0, 0.0, 0.0], q)
    assert np.allclose(v, 0.0)
    assert PT.vel_cuerpo([float("nan"), 0, 0], (1, 0, 0, 0)) is None and PT.vel_cuerpo([0, 0, 0], (0, 0, 0, 0)) is None
    print("vel_cuerpo: odometria de Unitree -> ejes del cuerpo")
    print("OK patas")
