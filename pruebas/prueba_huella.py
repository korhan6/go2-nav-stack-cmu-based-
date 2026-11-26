"""31/10 noche: la HUELLA ('go2v2 calibrar-ancho', go2_v2/huella.py) y el A* con distancias de verdad (ruta.Grilla.ox).

  python3 pruebas/prueba_huella.py
"""
import math
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ros_ws", "src", "go2_v2"))
from go2_v2 import huella as HU  # noqa: E402
from go2_v2 import planlocal as PL  # noqa: E402
from go2_v2.calibrar_huella_nodo import Avance, joy_mover  # noqa: E402
from go2_v2.ruta import Grilla, foto_ruta, resumen_ruta  # noqa: E402

rng = np.random.default_rng(3)
SX, ALTO = 0.3, 0.32                       # el L1 0.3 m delante del centro y 0.32 m sobre el piso


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def pose(cx, cy, yaw):
    """Pose del L1 (como /state_estimation) con el centro del cuerpo en (cx, cy)."""
    return np.array([cx + SX * math.cos(yaw), cy + SX * math.sin(yaw), ALTO]), Rz(yaw)


def plano(p0, u, v, lu, lv, paso=0.02, ruido=0.01):
    """Puntos de un rectangulo (esquina p0, lados u y v de largo lu, lv) con ruido."""
    a, b = np.meshgrid(np.arange(0, lu, paso), np.arange(0, lv, paso))
    p = np.asarray(p0) + a.ravel()[:, None] * np.asarray(u) + b.ravel()[:, None] * np.asarray(v)
    return p + rng.normal(0, ruido, p.shape)


def en_mapa(pc, cx, cy, yaw):
    """Del marco del centro (z sobre el piso) al mapa (piso en z=0)."""
    return pc @ Rz(yaw).T + np.array([cx, cy, 0.0])


def main():
    # 1) CONTACTO adelante: pared a 0.37 m de la nariz... del centro, el perro girado 30 grados y en (1, 2)
    cx, cy, yaw = 1.0, 2.0, math.radians(30)
    pared = en_mapa(plano((0.37, -1.0, 0.0), (0, 1, 0), (0, 0, 1), 2.0, 1.0), cx, cy, yaw)
    fantasmas = en_mapa(np.array([[0.30, 0.0, 0.3], [0.31, 0.02, 0.35]]), cx, cy, yaw)     # 2 puntos sueltos mas cerca
    pos, R = pose(cx, cy, yaw)
    pc = HU.al_cuerpo(np.vstack([pared, fantasmas]), pos, R, SX, ALTO)
    d = HU.distancia(pc, "adelante")
    assert abs(d - 0.37) < 0.015, d
    assert HU.distancia(pc, "atras") is None
    # costado izquierdo contra un marco de puerta (un poste de 8 cm) a 0.19 del centro; a la derecha nada
    poste = en_mapa(plano((-0.04, 0.19, 0.0), (1, 0, 0), (0, 0, 1), 0.08, 1.2), cx, cy, yaw)
    pc = HU.al_cuerpo(poste, pos, R, SX, ALTO)
    assert abs(HU.distancia(pc, "izquierda") - 0.19) < 0.015, HU.distancia(pc, "izquierda")
    assert HU.distancia(pc, "derecha") is None
    # el piso y el techo no cuentan (franja del cuerpo)
    piso = en_mapa(plano((-1, -1, 0.0), (1, 0, 0), (0, 1, 0), 2, 2, paso=0.05, ruido=0.005), cx, cy, yaw)
    assert HU.distancia(HU.al_cuerpo(piso, pos, R, SX, ALTO), "adelante") is None
    # 31/10 20:28: puntos del piso a 6-9 cm (ruido, mapa un poco inclinado) al lado de las patas NO son una pared
    bajos = np.c_[rng.uniform(-0.3, 0.3, 40), np.r_[rng.uniform(0.13, 0.2, 20), rng.uniform(-0.2, -0.13, 20)],
                  rng.uniform(0.06, 0.09, 40)]
    assert HU.distancia(bajos, "izquierda") is None and HU.distancia(bajos, "derecha") is None
    # 31/10 20:34 ('ade 9 izq 7 der 6', 'atras 12 cm no es creible'): el piso visto con la pose corrida 16 cm en altura e
    # inclinado 3 grados queda 'encima' del piso de ahora. Con el piso AJUSTADO alrededor y nada dentro del cuerpo: solo la
    # pared de adelante
    fx, fy = np.meshgrid(np.arange(-1.8, 1.8, 0.05), np.arange(-1.8, 1.8, 0.05))
    piso_c = np.c_[fx.ravel(), fy.ravel(), 0.16 + 0.05 * fx.ravel() + rng.normal(0, 0.01, fx.size)]
    pared_c = plano((0.37, -0.8, 0.16 + 0.05 * 0.37), (0, 1, 0), (0, 0, 1), 1.6, 1.0)
    pc2 = HU.al_cuerpo(np.vstack([piso_c, pared_c]), (SX, 0.0, ALTO), np.eye(3), SX, ALTO)
    sin_ajuste = HU.al_cuerpo(np.vstack([piso_c, pared_c]), (SX, 0.0, ALTO), np.eye(3), SX, ALTO, piso=False)
    assert HU.distancia(sin_ajuste, "derecha") is not None                    # antes: 'der' de puro piso
    assert abs(HU.distancia(pc2, "adelante") - 0.37) < 0.015, HU.distancia(pc2, "adelante")
    assert all(HU.distancia(pc2, l) is None for l in ("izquierda", "derecha", "atras")), [HU.distancia(pc2, l) for l in HU.LADOS]
    print("huella: pared adelante %.1f cm (2 fantasmas mas cerca no cuentan), poste a la izquierda %.1f cm"
          % (100 * d, 100 * HU.distancia(pc, "izquierda")))

    # 2) BUFFER: el L1 no ve a menos de 0.3 m. Se acerca a la pared desde 1.2 m; la nube solo trae lo que esta a > 0.3 m
    #    del L1; al tocar (pared a 0.36 del centro = 0.06 del L1) la nube no trae la pared, el buffer si
    buf = HU.BufferPuntos(ventana=10.0)
    pared_m = plano((2.0, -1.0, 0.0), (0, 1, 0), (0, 0, 1), 2.0, 1.0)            # pared en x = 2 (mundo, yaw 0)
    t = 0.0
    for c in np.arange(0.8, 1.64 + 1e-9, 0.04):                                   # el centro va de 0.8 a 1.64
        pos, R = pose(c, 0.0, 0.0)
        vis = pared_m[np.linalg.norm(pared_m - pos, axis=1) > 0.3]
        buf.agregar(t, vis, (c, 0.0))
        t += 0.1
    pos, R = pose(1.64, 0.0, 0.0)
    ultima = pared_m[np.linalg.norm(pared_m - pos, axis=1) > 0.3]
    solo_ultima = HU.distancia(HU.al_cuerpo(ultima, pos, R, SX, ALTO), "adelante")
    con_buffer = HU.distancia(HU.al_cuerpo(buf.puntos(t), pos, R, SX, ALTO), "adelante")
    assert solo_ultima is None or solo_ultima > 0.40, solo_ultima            # la nube de ahora no ve la pared delante
    assert abs(con_buffer - 0.36) < 0.015, con_buffer
    buf.agregar(t + 20.0, np.zeros((0, 3)), (1.64, 0.0))                       # 20 s despues: la ventana se vacio
    assert len(buf.puntos(t + 20.0)) == 0
    print("huella: tocando la pared, la nube de ahora ve %s; con lo visto antes: %.1f cm" % (
        "nada delante" if solo_ultima is None else "%.0f cm" % (100 * solo_ultima), 100 * con_buffer))

    # 3) HUELLA: medidas creibles, medianas, puerta, parametros
    h = HU.Huella()
    assert not h.contacto("adelante", None)[0]
    assert not h.contacto("izquierda", 0.05)[0] and not h.contacto("adelante", 0.9)[0]
    for lado, v in (("adelante", 0.37), ("adelante", 0.39), ("izquierda", 0.18), ("derecha", 0.17), ("derecha", 0.175)):
        assert h.contacto(lado, v)[0]
    mp = HU.MedidorPuerta()
    for k in range(12):                                     # pasando por una puerta de 52 cm (centrado 2 cm a la izq.)
        yc = 0.02
        izq = plano((-0.3, 0.26 - yc, 0.0), (1, 0, 0), (0, 0, 1), 0.6, 1.0, paso=0.03)
        der = plano((-0.3, -0.26 - yc, 0.0), (1, 0, 0), (0, 0, 1), 0.6, 1.0, paso=0.03)
        mp.agregar(np.vstack([izq, der]))
    ok, txt = h.puerta(mp.resultado())
    assert ok and abs(h.puertas[0][0] - 0.52) < 0.03, (txt, h.puertas)
    assert not HU.MedidorPuerta().resultado()
    r = h.resultado()
    assert abs(r["medio_ancho"] - 0.175) < 1e-9 and abs(r["frente"] - 0.38) < 1e-9 and r["atras"] == 0.35
    p = HU.parametros(r)
    # radio = min(medio + 2 cm, (puerta - 10 cm) / 2) y nunca menos que medio - 3 cm
    assert abs(p["ruta_radio"] - min(0.175 + 0.02, (r["puerta_min"] - 0.10) / 2)) < 1e-9, p
    assert abs(p["freno_ancho"] - 0.35) < 1e-9 and abs(p["freno_largo"] - 0.76) < 1e-9
    assert abs(p["planlocal_d_frente"] - 0.205) < 1e-9 and abs(p["planlocal_d_atras"] - 0.175) < 1e-9
    assert abs(HU.parametros({"medio_ancho": 0.2, "puerta_min": 0.3})["ruta_radio"] - 0.17) < 1e-9   # puerta imposible: el piso
    print("huella: " + HU.texto(r, p))

    # 4) ARCHIVO + VIGIA (lo que usan los nodos)
    with tempfile.TemporaryDirectory() as dd:
        ruta = os.path.join(dd, "huella.yaml")
        v = HU.Vigia(ruta)
        assert v.cambio() is None                              # sin archivo al lanzar: nada
        HU.guardar(r, ruta)
        q = HU.leer(ruta)
        assert abs(q["medio_ancho"] - 0.175) < 1e-4 and abs(q["puerta_min"] - r["puerta_min"]) < 1e-4
        c1 = v.cambio()
        assert c1 and abs(c1["ruta_radio"] - p["ruta_radio"]) < 1e-3 and "_texto" in c1
        assert v.cambio() is None                              # sin cambios
        time.sleep(0.02)
        r2 = dict(r, medio_ancho=0.16)
        HU.guardar(r2, ruta)
        os.utime(ruta, (time.time() + 5, time.time() + 5))
        c2 = v.cambio()
        assert c2 and abs(c2["medio_ancho"] - 0.16) < 1e-4
        os.remove(ruta)
        assert v.cambio() == {}                                # lo borraron: volver a lo de antes
        assert HU.leer(os.path.join(dd, "no.yaml")) is None
        h2 = HU.Huella(previa=q)                               # una calibracion nueva sin puerta guarda la puerta de antes
        h2.contacto("adelante", 0.4)
        assert abs(h2.resultado()["puerta_min"] - q["puerta_min"]) < 1e-9 and h2.resultado()["frente"] == 0.4

    # 5) AVANCE lento: se para solo cuando NO AVANZA (empuja la pared), o a los 1.2 m
    a = Avance("adelante", 0.15, 0.0, (0.0, 0.0), math.radians(90))     # mirando a +y
    motivo, t, y = None, 0.0, 0.0
    while motivo is None and t < 30:
        t += 0.05
        if t > 0.5:
            y = min(0.6, y + 0.15 * 0.05)                     # avanza 0.15 m/s hasta tocar en y = 0.6
        motivo = a.paso(t, (0.0, y))
    assert motivo == "NO AVANZA" and 4.9 < t < 6.0, (motivo, t)
    t_trabado = t
    a = Avance("izquierda", 0.2, 0.0, (0.0, 0.0), 0.0)
    t, motivo = 0.0, None
    while motivo is None:
        t += 0.05
        motivo = a.paso(t, (0.0, 0.2 * t))
    assert motivo.startswith("recorrio"), motivo
    assert joy_mover("izquierda", 0.15)[3] == 0.15 and joy_mover("adelante", 0.15)[5] == -1.0     # manual (R2)
    print("huella: el avance lento se para solo al empujar (%.1f s despues de tocar) o al recorrer 1.2 m"
          % (t_trabado - (0.5 + 0.6 / 0.15)))

    # 6) A* con distancias de verdad: pasa por la puerta por la que paso el perro (pasos de 2 x radio + ~5 cm)
    def mundo(W, ang):
        P = []
        for yy in np.arange(-3, 3, 0.02):
            if abs(yy) < W / 2:
                continue
            for x in (2.0, 2.05, 2.1):
                for z in (0.4, 0.8):
                    P.append((x + rng.normal(0, 0.015), yy + rng.normal(0, 0.015), z, z))
        fx, fy = np.meshgrid(np.arange(0, 4.5, 0.05), np.arange(-3, 3, 0.05))
        fl = np.c_[fx.ravel(), fy.ravel(), np.zeros(fx.size), np.zeros(fx.size)]
        fl = fl[~((fl[:, 0] > 1.98) & (fl[:, 0] < 2.12) & (np.abs(fl[:, 1]) >= W / 2))]
        A = np.vstack([np.array(P), fl])
        A[:, :2] = A[:, :2] @ Rz(ang)[:2, :2].T
        return A

    def pasa(W, radio, ang):
        g = Grilla(radio=radio)
        A = mundo(W, ang)
        for k in range(5):
            g.actualizar(A, 0.0, t=0.1 * k)
        R2 = Rz(ang)[:2, :2]
        cam = g.planificar(tuple(R2 @ [1.0, 0.0]), tuple(R2 @ [3.2, 0.0]))
        if cam is None:
            return False, None, g
        q = np.array(cam) @ R2
        return bool(abs(q[np.argmin(np.abs(q[:, 0] - 2.05)), 1]) < W / 2), cam, g
    radio = HU.parametros({"medio_ancho": 0.17, "puerta_min": 0.52})["ruta_radio"]          # 0.19
    ok = [pasa(0.52, radio, math.radians(a))[0] for a in (0, 15, 30, 45)]
    assert all(ok), ok
    no = [pasa(0.40, radio, math.radians(a))[0] for a in (0, 15, 30, 45)]
    assert not any(no), no
    ok25 = [pasa(0.70, 0.25, math.radians(a))[0] for a in (0, 15, 30, 45)]
    assert all(ok25), ok25
    _, cam, g = pasa(0.60, 0.19, 0.3)
    res = resumen_ruta(g, cam)
    assert res["sin_mapear"] == 0.0 and 0.19 <= res["angosto"] <= 0.30, res
    png = foto_ruta(g, cam[0], cam[-1], cam)
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 500
    print("A*: con la huella (radio %.0f cm) pasa una puerta de 52 cm en los 4 angulos y no una de 40; con 25 cm, "
          "una de 70; ruta: paso mas angosto %.0f cm" % (100 * radio, 100 * res["angosto"]))

    # 7) PLANLOCAL: el cuerpo medido cambia los circulos (y se puede volver)
    antes = (PL.R_CIRCULO, PL.CIRC_X.copy())
    PL.poner_cuerpo(0.17, 0.21, 0.18)
    pl = PL.PlanLocal()
    assert PL.R_CIRCULO == 0.17 and np.allclose(PL.CIRC_X, [0.21, 0, -0.18]) and pl is not None
    PL.poner_cuerpo(antes[0], antes[1][0], -antes[1][2])
    assert PL.R_CIRCULO == antes[0] and np.allclose(PL.CIRC_X, antes[1])
    # 8) RANGO del L1 (21:20: corto de cerca, bien de lejos): tabla por distancia, la inversa de la correccion, y la
    #    correccion en go2_sensores (transformacion.transformar_xyz)
    t = HU.tabla_con([], 0.40, 0.12)
    t = HU.tabla_con(t, 0.73, 0.01)
    t = HU.tabla_con(t, 0.42, 0.11)                                    # a menos de 5 cm de 0.40: la reemplaza
    assert t == [(0.42, 0.11), (0.73, 0.01)], t
    assert abs(HU.rango_crudo(0.5, 0.0, []) - 0.5) < 1e-9
    assert abs(HU.rango_crudo(0.53, 0.0, [(0.42, 0.11), (0.73, 0.01)]) - 0.42) < 1e-6     # 0.42 + 0.11 = 0.53
    assert abs(HU.rango_crudo(0.5, 0.009, []) - 0.509) < 1e-9
    assert HU.tabla_pura(0.01, [(0.4, 0.1)]) == [(0.41000000000000003, 0.09)] or \
        np.allclose(HU.tabla_pura(0.01, [(0.4, 0.1)]), [(0.41, 0.09)])
    from go2_v2 import transformacion as TR
    TR.fijar_tabla_rango([(0.40, 0.12), (0.75, 0.0)])
    try:
        rayos = np.array([[0.40, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -0.575]])
        cor = np.linalg.norm(TR.transformar_xyz(rayos)[0] + [0, 0, TR.CAM_OFFSET], axis=1)
        assert np.allclose(cor, [0.52, 1.0, 0.575 + 0.06], atol=1e-6), cor     # 0.575: a mitad de la tabla -> +6
    finally:
        TR.fijar_tabla_rango(None)
    assert TR.TABLA_RANGO is None
    print("OK huella")


if __name__ == "__main__":
    main()
