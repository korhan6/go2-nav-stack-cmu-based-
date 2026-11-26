"""Limpieza de la nube antes del SLAM (go2_v2/limpieza.py, 31/10):
  * barridos de varios segundos (crudo_1: 6.6 s): quedan los ultimos 0.11 s y el sello se corre;
  * reflejos del porcelanato (imagen espejo de las paredes debajo del piso) lejos: fuera; el piso, las paredes y una
    escalera que baja CERCA del perro: quedan; el perro cabeceando 3 grados no confunde el piso con un reflejo;
  * por la cadena de go2_sensores (transformacion.transformar_nube_bytes con filtro): la hora de los puntos se corre.

    python3 pruebas/prueba_limpieza.py
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ros_ws", "src", "go2_v2"))
from go2_v2 import limpieza as L  # noqa: E402
from go2_v2 import transformacion as T  # noqa: E402

RNG = np.random.default_rng(3)
PISO = -0.41


def rot_rp(roll, pitch):
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return Ry @ Rx                          # cuerpo -> nivelado


def escena(con_bajada=False):
    """Cuarto 6 x 4 m visto desde el L1 (origen, nivelado). Devuelve (puntos reales, reflejos)."""
    pts = []
    for x in np.arange(-2.5, 3.5, 0.05):
        for y in np.arange(-2.0, 2.0, 0.07):
            if con_bajada and 0.3 < x < 1.8 and abs(y) < 0.5:
                continue
            if math.hypot(x, y) < 3.0:
                pts.append((x, y, PISO))
    for z in np.arange(PISO, 1.5, 0.05):
        for y in np.arange(-2.0, 2.0, 0.05):
            pts.append((3.5, y, z))
        for x in np.arange(-2.5, 3.5, 0.05):
            pts.append((x, 2.0, z))
    if con_bajada:                          # escalera que baja desde 0.3 m (17 x 28 cm): lo que el borde deja ver
        H, e = -PISO, 0.3
        for k in range(1, 6):
            d = 0.17 * k
            x0, x1 = e + 0.28 * (k - 1), e + 0.28 * k
            vis = e * (H + d) / H                # desde aca se ve (lo de antes lo tapa el borde)
            for x in np.arange(max(x0, vis), x1, 0.04):
                for y in np.arange(-0.5, 0.5, 0.05):
                    pts.append((x, y, PISO - d))
    reales = np.array(pts) + RNG.normal(0, 0.01, (len(pts), 3))
    # reflejos: la imagen espejo (en el piso) de la pared del frente y la del costado, vista lejos
    esp = reales[(reales[:, 2] > PISO + 0.05)].copy()
    esp[:, 2] = 2 * PISO - esp[:, 2]
    esp = esp[RNG.random(len(esp)) < 0.15]
    return reales, esp


def prueba_ventana_tiempo():
    tt = np.linspace(0, 0.065, 1000)
    ok, c = L.ventana_tiempo(tt)
    assert ok.all() and c == 0.0
    tt = np.concatenate([np.linspace(0, 6.59, 1000), [-0.5, np.nan]])
    ok, c = L.ventana_tiempo(tt)
    assert abs(c - (6.59 - 0.11)) < 1e-6 and ok.sum() < 30 and not ok[-1] and not ok[-2]
    assert (tt[ok] - c).min() >= 0 and (tt[ok] - c).max() <= 0.11 + 1e-9
    print("ok  tiempo: barrido normal intacto; uno de 6.6 s -> ultimos 0.11 s y el sello corrido 6.48 s")


def prueba_reflejos(pitch_grados=0.0, roll_grados=0.0):
    reales, esp = escena()
    Rl = rot_rp(math.radians(roll_grados), math.radians(pitch_grados))
    # al cuerpo: p_cuerpo = Rl^T p_nivelado
    P = np.vstack([reales, esp]) @ Rl
    es_refl = np.r_[np.zeros(len(reales), bool), np.ones(len(esp), bool)]
    rf = L.Reflejos()
    for _ in range(3):
        ok = rf.mascara(P, (math.radians(roll_grados), math.radians(pitch_grados), 0.0))
    lejos = np.hypot(np.vstack([reales, esp])[:, 0], np.vstack([reales, esp])[:, 1]) > 1.0
    sacados_refl = (~ok & es_refl).sum() / max(1, (es_refl & lejos).sum())
    perdidos_reales = (~ok & ~es_refl).sum()
    assert sacados_refl > 0.95, "reflejos lejanos sacados: %.2f" % sacados_refl
    assert perdidos_reales <= 0.002 * len(reales), "se perdieron %d puntos reales" % perdidos_reales
    assert abs(rf.piso - PISO) < 0.02, rf.piso
    print("ok  reflejos (cabeceo %.0f, rolido %.0f): %.0f%% de los lejanos fuera, %d reales perdidos de %d, piso %.3f"
          % (pitch_grados, roll_grados, 100 * sacados_refl, perdidos_reales, len(reales), rf.piso))


def prueba_bajada_cerca_queda():
    reales, _ = escena(con_bajada=True)
    rf = L.Reflejos()
    ok = rf.mascara(reales, (0.0, 0.0, 0.0))
    esc = reales[:, 2] < PISO - 0.1
    escalones = sorted(set(np.round((PISO - reales[esc & ok, 2]) / 0.17).astype(int).tolist()))
    cerca = esc & (np.hypot(reales[:, 0], reales[:, 1]) < 1.15)
    assert ok[cerca].all(), "escalones a menos de 1.15 m: %d de %d quedan" % (ok[cerca].sum(), cerca.sum())
    assert len(escalones) >= 3, escalones
    print("ok  escalera que baja con el borde a 0.3 m: quedan los escalones %s (todo lo que esta a < 1.15 m)"
          % escalones)


def prueba_escalera_no_filtra():
    reales, esp = escena()
    rf = L.Reflejos()
    ok = rf.mascara(np.vstack([reales, esp]), (0.0, math.radians(20), 0.0))
    assert ok.all(), "inclinado 20 grados (escalera): no se filtra nada"
    ok = rf.mascara(np.vstack([reales, esp]), None)
    assert ok.all(), "sin la IMU del cuerpo: no se filtra nada"
    print("ok  inclinado 20 grados o sin IMU del cuerpo: no filtra")


def prueba_cadena_sensores():
    """La nube del L1 (bytes como los del perro) por transformar_nube_bytes con el filtro: 'time' corrido."""
    reales, esp = escena()
    P = np.vstack([reales, esp])
    # body -> L1: p_L1 = R_TOTAL^T (p + [0, 0, CAM])
    q = P.copy()
    q[:, 2] += T.CAM_OFFSET
    pl1 = q @ T.R_TOTAL
    n = len(pl1)
    dt = np.dtype({"names": ["x", "y", "z", "intensity", "ring", "time"],
                   "formats": ["<f4", "<f4", "<f4", "<f4", "<u2", "<f4"],
                   "offsets": [0, 4, 8, 16, 20, 24], "itemsize": 32})
    a = np.zeros(n, dt)
    a["x"], a["y"], a["z"] = pl1[:, 0], pl1[:, 1], pl1[:, 2]
    a["time"] = RNG.permutation(np.linspace(0, 2.0, n))     # un barrido de 2 s
    rf = L.Reflejos()

    class Duenio:
        _sin_perro = None

        def filtro(self, p):
            ok_t, corr = L.ventana_tiempo(a["time"][self._sin_perro])
            return ok_t & rf.mascara(p, (0.0, 0.0, 0.0)), corr
    d = Duenio()
    datos, k, corr = T.transformar_nube_bytes(a.tobytes(), n, 32, [0, 4, 8], filtro=d.filtro, off_t=24)
    b = np.frombuffer(datos, dt, count=k)
    assert abs(corr - (2.0 - 0.11)) < 1e-3
    assert b["time"].min() >= -1e-4 and b["time"].max() <= 0.111
    assert 0 < k < 0.1 * n
    print("ok  cadena de go2_sensores: barrido de 2 s -> %d puntos de los ultimos 0.11 s, hora corrida %.2f s" % (k, corr))


if __name__ == "__main__":
    prueba_ventana_tiempo()
    prueba_reflejos()
    prueba_reflejos(3.0, 0.0)
    prueba_reflejos(-3.0, 2.0)
    prueba_bajada_cerca_queda()
    prueba_escalera_no_filtra()
    prueba_cadena_sensores()
    print("OK limpieza")
