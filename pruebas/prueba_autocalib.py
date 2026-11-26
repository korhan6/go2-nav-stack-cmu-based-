"""Autocalibracion en vivo (go2_v2/autocalib.py, 31/10) con datos sinteticos:
  * escala de las patas: Unitree da 1/1.84 de la velocidad de verdad adelante, 1/1.3 de lado y 1/1.1 en el giro, con
    ruido, la pose del SLAM a 15 Hz y atrasada: la escala sale con < 4 % de error; un resbalon no la cambia y corta el
    aporte al SLAM;
  * rotacion de la IMU del L1: 4 grados mal -> en lazo cerrado (como go2_patas + go2_sensores) queda < 0.4 grados; con
    giro en un solo eje no se toca; el atraso de 60 ms de la IMU del cuerpo se corrige;
  * montaje del L1: 1 grado de rolido y 0.5 de cabeceo, el perro parado en distintas posturas y pisos con +-0.3 grados
    de pendiente -> < 0.25 grados; una rampa de 5 grados no cuenta;
  * guardar / leer.

    python3 pruebas/prueba_autocalib.py
"""
import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ros_ws", "src", "go2_v2"))
from go2_v2 import autocalib as AC  # noqa: E402
from go2_v2.patas import CruceIMU  # noqa: E402

RNG = np.random.default_rng(7)
K_VERDAD = {"x": 1.84, "y": 1.3, "w": 1.1}


def recorrido(T=240.0, dt=0.01):
    """Velocidad de verdad del centro del cuerpo (ejes del cuerpo) a lo largo del tiempo: tramos de caminar, girar,
    de lado y parar."""
    tramos = []
    t = 0.0
    while t < T:
        tipo = RNG.choice(["adelante", "giro", "lado", "quieto", "curva"])
        d = float(RNG.uniform(2.0, 5.0))
        if tipo == "adelante":
            v = (float(RNG.uniform(0.2, 0.8)) * RNG.choice([1, -1]), 0.0, 0.0)
        elif tipo == "giro":
            v = (0.0, 0.0, float(RNG.uniform(0.4, 1.0)) * RNG.choice([1, -1]))
        elif tipo == "lado":
            v = (0.0, float(RNG.uniform(0.15, 0.35)) * RNG.choice([1, -1]), 0.0)
        elif tipo == "curva":
            v = (float(RNG.uniform(0.3, 0.6)), 0.0, float(RNG.uniform(0.3, 0.6)) * RNG.choice([1, -1]))
        else:
            v = (0.0, 0.0, 0.0)
        tramos.append((t, t + d, v))
        t += d
    ts = np.arange(0.0, T, dt)
    V = np.zeros((len(ts), 3))
    for a, b, v in tramos:
        V[(ts >= a) & (ts < b)] = v
    # transiciones suaves (0.3 s)
    k = int(0.3 / dt)
    ker = np.ones(k) / k
    for i in range(3):
        V[:, i] = np.convolve(V[:, i], ker, mode="same")
    return ts, V


def integrar(ts, V, sx=0.3):
    """Pose del L1 (mundo) a partir de la velocidad del centro."""
    x = y = yaw = 0.0
    P = []
    dt = ts[1] - ts[0]
    for i in range(len(ts)):
        vx, vy, w = V[i]
        c, s = math.cos(yaw), math.sin(yaw)
        x += (c * vx - s * vy) * dt
        y += (s * vx + c * vy) * dt
        yaw += w * dt
        P.append((x + sx * math.cos(yaw), y + sx * math.sin(yaw), yaw))
    return np.array(P)


def alimentar_escala(e, ts, V, P, resbalon=None, desde=0.0, t0=0.0):
    t_slam = -1.0
    for i in range(len(ts)):
        t = ts[i] + t0
        if t - t0 < desde:
            continue
        vx, vy, w = V[i]
        if resbalon is not None and resbalon[0] <= t - t0 < resbalon[1]:
            vx = 0.5                           # las patas creen que avanza; el cuerpo no
        if i % 2 == 0:                         # patas a 50 Hz
            e.patas(t, vx / K_VERDAD["x"] + RNG.normal(0, 0.02), vy / K_VERDAD["y"] + RNG.normal(0, 0.02),
                    w / K_VERDAD["w"] + RNG.normal(0, 0.03))
        if t - t_slam >= 1 / 15.0:             # SLAM a 15 Hz, con 5 mm y 0.3 grados de ruido
            t_slam = t
            e.slam(t, P[i, 0] + RNG.normal(0, 0.005), P[i, 1] + RNG.normal(0, 0.005), P[i, 2] + RNG.normal(0, 0.005))
            e.calidad(t, 300)
        if i % 20 == 0:
            e.paso(t)


def prueba_escala():
    ts, V = recorrido(240.0)
    P = integrar(ts, V)
    e = AC.EscalaPatas()
    alimentar_escala(e, ts, V, P)
    st = e.estado()
    for k in "xyw":
        err = abs(e.k[k] / K_VERDAD[k] - 1)
        assert st[k]["confiable"], (k, st[k])
        assert err < 0.04, "escala %s: %.3f (verdad %.2f)" % (k, e.k[k], K_VERDAD[k])
    print("ok  escala de las patas: adelante %.3f (1.84), lado %.3f (1.30), giro %.3f (1.10) con %d ventanas"
          % (e.k["x"], e.k["y"], e.k["w"], e.muestras))
    return e


def prueba_resbalon(e):
    ts, V = recorrido(60.0)
    P = integrar(ts, V)
    k0 = dict(e.k)
    V[:] = 0.0
    P = integrar(ts, V)                        # el cuerpo quieto ...
    alimentar_escala(e, ts, V, P, resbalon=(10.0, 40.0), t0=300.0)   # ... y las patas diciendo 0.5 m/s 30 s
    assert abs(e.k["x"] - k0["x"]) < 0.02, (e.k["x"], k0["x"])
    assert e.descartadas > 10
    # el aporte al SLAM se corta
    ok = [e.acuerdo(10.0 + 0.1 * i, (0.0, 0.0), e.corregir(0.5, 0.0, 0.0)[:2]) for i in range(10)]
    assert not ok[-1]
    print("ok  resbalon 30 s (patas 0.5 m/s, cuerpo quieto): la escala no cambia (%.3f) y se corta el aporte al SLAM"
          % e.k["x"])


def prueba_guardada_mala():
    """Arranca con una escala GUARDADA equivocada (1.0 en vez de 1.84): la vuelve a medir sola."""
    ts, V = recorrido(240.0)
    P = integrar(ts, V)
    e = AC.EscalaPatas(k0={"x": 1.0, "y": 1.3, "w": 1.1})
    assert e.confiable("x")
    alimentar_escala(e, ts, V, P)
    assert e.reinicios >= 1 and abs(e.k["x"] / 1.84 - 1) < 0.05, (e.reinicios, e.k)
    print("ok  escala guardada equivocada (1.0): la detecta y la vuelve a medir -> %.3f" % e.k["x"])


def prueba_guardada_buena():
    ts, V = recorrido(30.0)
    P = integrar(ts, V)
    e = AC.EscalaPatas(k0=dict(K_VERDAD))
    k_ini = dict(e.k)
    alimentar_escala(e, ts, V, P)
    assert all(abs(e.k[k] - k_ini[k]) < 0.05 for k in "xyw") and e.reinicios == 0, e.k
    print("ok  escala guardada buena: confiable desde el arranque y estable con datos nuevos")


def giros_cuerpo(T=40.0, hz=500.0, un_eje=False):
    t = np.arange(0.0, T, 1.0 / hz)
    g = np.zeros((len(t), 3))
    if un_eje:
        g[:, 2] = 0.8 * np.sin(2 * math.pi * 0.2 * t)
    else:
        g[:, 0] = 0.35 * np.sin(2 * math.pi * 2.1 * t) + 0.1 * np.sin(2 * math.pi * 0.7 * t)   # rolido de la marcha
        g[:, 1] = 0.3 * np.sin(2 * math.pi * 2.1 * t + 1.1)                                    # cabeceo
        g[:, 2] = 0.8 * np.sin(2 * math.pi * 0.13 * t)                                         # giros
    return t, g


def lazo_rotacion(R_err_grados, eje, ciclos=8, un_eje=False, lag=0.06):
    """go2_sensores publica la IMU del L1 con su estimacion M; la verdad es M_v. go2_patas mide contra la del cuerpo
    (atrasada 'lag' s en sus sellos), ConsensoIMU decide, go2_sensores acerca M. Devuelve (error final en grados,
    correccion del atraso)."""
    M_v = np.eye(3)
    eje = np.asarray(eje, float) / np.linalg.norm(eje)
    M = AC.exp_so3(eje * math.radians(R_err_grados))      # la estimacion inicial, mal por R_err
    cons = AC.ConsensoIMU()
    corr_atraso = 0.0
    errs = []
    for c in range(ciclos):
        t, g = giros_cuerpo(un_eje=un_eje)
        t = t + 40.0 * c
        cr = CruceIMU()
        # la IMU del L1 (250 Hz) en su linea de tiempo; la del cuerpo (500 Hz) con los sellos corridos 'lag'
        for i in range(0, len(t), 2):
            raw = M_v.T @ g[i]
            cr.l1(t[i], M @ raw + RNG.normal(0, 0.01, 3))
        for i in range(len(t)):
            cr.cuerpo(t[i] + lag + corr_atraso, g[i] + RNG.normal(0, 0.005, 3))
        r = cr.calcular(t[-1] + lag)
        Rc, atraso = cons.medida(r)
        if Rc is not None:
            M = AC.acotar(AC.acercar(M, Rc @ M, 1.0, math.radians(3.0)), np.eye(3), math.radians(6.0))
        if atraso is not None and r is not None and r["correlacion"] > 0.9:
            corr_atraso += max(-0.03, min(0.03, 0.7 * atraso))
        errs.append(AC.angulo_grados(M @ M_v.T))
    return errs, corr_atraso, cons


def prueba_rotacion():
    errs, corr, cons = lazo_rotacion(4.0, (0.3, 1.0, 0.2))
    assert errs[-1] < 0.4, errs
    assert abs(corr + 0.06) < 0.008, corr
    print("ok  rotacion de la IMU del L1: 4.0 grados mal -> %s grados (lazo cerrado); atraso del cuerpo 60 ms -> "
          "corregido %.0f ms" % (" -> ".join("%.1f" % e for e in errs), 1000 * corr))
    errs, _, cons = lazo_rotacion(4.0, (0.3, 1.0, 0.2), ciclos=3, un_eje=True)
    assert errs[-1] > 3.9 and "un eje" in cons.motivo, (errs, cons.motivo)
    print("ok  girando en un solo eje: no toca la rotacion (%s)" % cons.motivo)
    errs, _, cons = lazo_rotacion(25.0, (0, 0, 1), ciclos=2)
    assert errs[-1] > 24 and "demasiado" in cons.motivo, (errs, cons.motivo)
    print("ok  25 grados de diferencia: no corrige solo, avisa")


def rot_rp(roll, pitch):
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return Ry @ Rx


def nube_piso(postura, pendiente, montaje, h=0.41, n=1500):
    """Puntos del piso + una pared vistos por el L1 'enderezado' con el montaje mal. postura: (roll, pitch) del cuerpo
    respecto del piso del lugar; pendiente: (roll, pitch) del piso respecto de la gravedad."""
    xy = RNG.uniform(-1.8, 1.8, (n, 2))
    piso = np.c_[xy, np.full(n, -h)] + RNG.normal(0, 0.006, (n, 3))
    pared = np.c_[np.full(300, 2.0), RNG.uniform(-1.5, 1.5, 300), RNG.uniform(-h, 1.0, 300)]
    P = np.vstack([piso, pared])                  # en el marco del cuerpo si el cuerpo estuviera paralelo al piso
    R_cuerpo_piso = rot_rp(*postura)              # cuerpo -> piso
    R_piso_mundo = rot_rp(*pendiente)
    P_cuerpo = P @ R_cuerpo_piso                   # (R^T p)
    P_medido = P_cuerpo @ montaje.T                # el L1 mal montado
    R_cuerpo_mundo = R_piso_mundo @ R_cuerpo_piso
    u = R_cuerpo_mundo.T @ np.array([0, 0, 1.0])   # la vertical vista por la IMU del cuerpo
    return P_medido, u


def prueba_montaje():
    E = rot_rp(math.radians(1.0), math.radians(0.5))   # el montaje real (error)
    m = AC.MontajePiso()
    corr = np.eye(3)
    for i in range(80):
        postura = (math.radians(RNG.normal(0, 1.5)), math.radians(RNG.normal(0, 2.0)))
        pend = (math.radians(RNG.normal(0, 0.3)), math.radians(RNG.normal(0, 0.3)))
        P, u = nube_piso(postura, pend, E)
        P = P @ corr.T
        m.medir(float(i), P, u, -0.41)
        if m.confiable() and i % 10 == 9:
            corr = AC.acercar(corr, m.correccion() @ corr, 0.8, math.radians(1.0))
            m.err[:] = 0.0                          # (go2_sensores tambien empieza de nuevo despues de aplicar)
            m.n = 0.0
    rest = AC.angulo_grados(corr @ E)
    assert rest < 0.25, rest
    print("ok  montaje del L1 (1.0 rolido, 0.5 cabeceo; posturas y pisos de +-0.3 grados): queda %.2f grados" % rest)
    P, u = nube_piso((0, 0), (math.radians(5), 0), np.eye(3))
    m2 = AC.MontajePiso()
    assert not m2.medir(0.0, P, u, -0.41) and "rampa" in m2.motivo
    print("ok  rampa de 5 grados: no cuenta")


def prueba_archivos():
    d = tempfile.mkdtemp()
    ruta = os.path.join(d, "a.yaml")
    AC.guardar(ruta, {"escala_x": 1.84, "rot_imu": np.eye(3), "nota": "hola"}, "prueba\notra linea")
    r = AC.leer(ruta)
    assert abs(r["escala_x"] - 1.84) < 1e-9 and len(r["rot_imu"]) == 9 and r["nota"] == "hola"
    assert AC.leer(os.path.join(d, "no.yaml")) is None
    print("ok  guardar / leer")


def prueba_escala_giro():
    """01/11 tarde (5): CruceIMU mide tambien la ESCALA del giro (el L1 midiendo 3 % de menos)."""
    t, g = giros_cuerpo()
    for esc in (1.0, 0.97):
        cr = CruceIMU()
        for i in range(0, len(t), 2):
            cr.l1(t[i], esc * g[i] + RNG.normal(0, 0.01, 3))
        for i in range(len(t)):
            cr.cuerpo(t[i], g[i] + RNG.normal(0, 0.005, 3))
        r = cr.calcular(t[-1])
        assert r is not None and abs(r["escala_giro"] - 1.0 / esc) < 0.004, (esc, r)
    print("ok  escala del giro L1 / cuerpo: 1.000 y 0.970 medidas (%.4f)" % r["escala_giro"])


def giro_sitio(sim, grados=360.0, w=0.8, centro_slam=0.0, centro_patas=0.0, err_rumbo=0.0, deriva=(0.0, 0.0),
               escala_imu=None):
    """Un giro en el sitio sintetico: el centro del cuerpo de verdad gira alrededor de un punto 'centro_patas' m adelante
    (las patas lo ven), el SLAM alrededor de uno 'centro_slam' m adelante, con 'err_rumbo' de error de escala en el rumbo
    y una deriva (m/s) del SLAM. -> el resultado de GiroSitio."""
    g = AC.GiroSitio()
    dt, t = 0.02, 100.0
    T = math.radians(grados) / w
    res = None
    for k in range(int((T + 4.0) / dt)):
        tt = t + k * dt
        tg = tt - t - 1.0
        wz = w if 0.0 <= tg <= T else 0.0
        yaw = w * min(max(tg, 0.0), T)
        # patas (Unitree): el centro del cuerpo gira alrededor de un punto centro_patas adelante
        cx = centro_patas * (1 - math.cos(yaw))
        cy = -centro_patas * math.sin(yaw)
        vlat = -centro_patas * wz
        g.patas(tt, 0.0, vlat, wz)
        g.unitree(tt, 5.0 + cx, 2.0 + cy, yaw)
        ys = yaw * (1.0 + err_rumbo)
        sx = centro_slam * (1 - math.cos(ys)) + deriva[0] * max(min(tg, T), 0.0)
        sy = -centro_slam * math.sin(ys) + deriva[1] * max(min(tg, T), 0.0)
        if k % 3 == 0:
            g.slam(tt, sx + 0.3 * math.cos(ys), sy + 0.3 * math.sin(ys), math.atan2(math.sin(ys), math.cos(ys)))
        if k % 10 == 0:
            g.aporte(tt, True)
            r = g.paso(tt, escala_imu)
            res = r or res
    return res


def prueba_giro_sitio():
    casos = [("SLAM sano", {}, "BIEN"),
             ("el SLAM gira alrededor de un punto 10 cm adelante, las patas no", {"centro_slam": 0.10}, "brazo de palanca"),
             ("el perro de verdad gira 9 cm adelante (las patas tambien)", {"centro_slam": 0.09, "centro_patas": 0.09},
              "DE VERDAD"),
             ("el SLAM gira 3 % de menos y la IMU del L1 tambien", {"err_rumbo": -0.03, "centro_slam": 0.0,
                                                                     "escala_imu": 1.03}, "IMU del L1"),
             ("el SLAM gira 3 % de mas, la IMU del L1 bien", {"err_rumbo": 0.03, "escala_imu": 1.0}, "tiempo de la nube"),
             ("se va corriendo 2 cm/s", {"deriva": (0.02, 0.0)}, "deriva")]
    for nombre, kw, espera in casos:
        r = giro_sitio(None, **kw)
        assert r is not None and espera in r["causa"], (nombre, r)
        print("ok  giro en el sitio, %s -> %s" % (nombre, r["causa"][:70]))
    # caminando no cuenta
    g = AC.GiroSitio()
    for k in range(500):
        g.patas(k * 0.02, 0.5, 0.0, 0.6)
        if k % 10 == 0:
            assert g.paso(k * 0.02) is None
    print("ok  caminando y girando a la vez: no es un giro en el sitio")


if __name__ == "__main__":
    e = prueba_escala()
    prueba_resbalon(e)
    prueba_guardada_mala()
    prueba_guardada_buena()
    prueba_rotacion()
    prueba_montaje()
    prueba_archivos()
    prueba_escala_giro()
    prueba_giro_sitio()
    print("OK autocalib")
