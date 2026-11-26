"""Terreno con escaleras (go2_v2/terreno.py) con nubes sinteticas: escalera que baja, que sube, precipicio, muro.
31/10: las escaleras que bajan, con lo que el L1 VE de verdad (visibles(): lo tapado por el borde no esta).
python3 pruebas/prueba_terreno.py"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ros_ws", "src", "go2_v2"))
from go2_v2.terreno import Terreno  # noqa: E402

RNG = np.random.default_rng(1)


def piso(x0, x1, y0, y1, z, paso=0.04):
    xs, ys = np.meshgrid(np.arange(x0, x1, paso), np.arange(y0, y1, paso))
    p = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, z)])
    return p + RNG.normal(0, 0.01, p.shape)


def muro(x, y0, y1, z0, z1, paso=0.04):
    ys, zs = np.meshgrid(np.arange(y0, y1, paso), np.arange(z0, z1, paso))
    p = np.column_stack([np.full(ys.size, x), ys.ravel(), zs.ravel()])
    return p + RNG.normal(0, 0.01, p.shape)


def escalera(x_borde, n, alto, huella, signo, y0=-0.6, y1=0.6, z0=0.0):
    """signo -1: baja, +1: sube. Huellas y contrahuellas."""
    pts = []
    for k in range(1, n + 1):
        zk = z0 + signo * alto * k
        xa = x_borde + huella * (k - 1)
        pts.append(piso(xa, xa + huella, y0, y1, zk))
        pts.append(muro(xa, y0, y1, min(zk, zk - signo * alto), max(zk, zk - signo * alto)))
    return np.concatenate(pts)


def visibles(p, sensor, celda=0.02, pasos=80):
    """Solo los puntos que el L1 ve DIRECTO desde 'sensor' (x, y, z): un rayo que pasa por debajo de la superficie
    (mapa de alturas de la misma escena, celdas de 2 cm) esta tapado. Una escalera que baja vista desde arriba: el
    borde tapa el comienzo de cada escalon (o todo, si esta lejos)."""
    s = np.asarray(sensor, float)
    p = np.asarray(p, float)
    x0, y0 = p[:, 0].min() - 0.1, p[:, 1].min() - 0.1
    ix = ((p[:, 0] - x0) / celda).astype(int)
    iy = ((p[:, 1] - y0) / celda).astype(int)
    nx, ny = ix.max() + 2, iy.max() + 2
    H = np.full((nx, ny), -np.inf)
    np.maximum.at(H, (ix, iy), p[:, 2])
    tapado = np.zeros(len(p), bool)
    for t in np.linspace(0.03, 0.97, pasos):
        q = s + t * (p - s)
        jx = np.floor((q[:, 0] - x0) / celda).astype(int)
        jy = np.floor((q[:, 1] - y0) / celda).astype(int)
        ok = (jx >= 0) & (jx < nx) & (jy >= 0) & (jy < ny)
        h = np.full(len(p), -np.inf)
        h[ok] = H[jx[ok], jy[ok]]
        tapado |= h > q[:, 2] + 0.03
    return p[~tapado]


def rotar(p, yaw, cx=0.0, cy=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    q = p.copy()
    q[:, 0] = cx + c * p[:, 0] - s * p[:, 1]
    q[:, 1] = cy + s * p[:, 0] + c * p[:, 1]
    return q


def correr(nube, yaw=0.0, sensor=(0.3, 0.0, 0.32)):
    t = Terreno()
    xs, ys, zs = sensor
    xs, ys = rotar(np.array([[xs, ys, zs]]), yaw)[0, :2]
    t.agregar(0.0, nube, (xs, ys))
    for k in range(3):          # una escalera vale si se ve en 3 calculos seguidos
        pts, esc = t.calcular(0.1 * k, xs, ys, zs, yaw)
    return t, pts, esc


L1 = (0.3, 0.0, 0.36)          # el L1 del perro de pie: 0.3 m delante del centro, 36 cm sobre el piso


def probar_bajada(yaw=0.0):
    # perro con el centro del cuerpo en (0,0), L1 en (0.3,0); borde a 0.6 m del centro del cuerpo (pegado: recien ahi el
    # L1 ve los escalones de abajo; mas lejos el borde los tapa)
    nube = visibles(np.concatenate([piso(-1.5, 0.6, -1.5, 1.5, 0.0), escalera(0.6, 6, 0.17, 0.28, -1)]), L1)
    t, pts, esc = correr(rotar(nube, yaw), yaw, sensor=L1)
    assert esc is not None and esc["tipo"] == "bajada", (esc, t.est)
    assert abs(esc["dist"] - 0.6) < 0.12, esc
    assert abs(math.atan2(math.sin(esc["yaw"] - yaw), math.cos(esc["yaw"] - yaw))) < math.radians(8), esc
    assert 0.12 < esc["escalon"] < 0.22 and esc["escalones"] >= 2, esc
    # lo de la bajada sale como obstaculo para el planificador (intensidad alta) mas alla del borde
    loc = rotar(pts[:, :3], -yaw)
    alto = pts[:, 3] >= 1.0
    assert np.any(alto & (loc[:, 0] > 0.65) & (loc[:, 0] < 2.5)), "la bajada deberia bloquear al planificador"
    # el piso de este lado NO es obstaculo
    assert not np.any((pts[:, 3] > 0.3) & (loc[:, 0] < 0.45) & (loc[:, 0] > -1.0) & (np.abs(loc[:, 1]) < 1.0)), \
        "el piso propio salio como obstaculo"
    print("bajada (yaw %3.0f): dist %.2f m, yaw %+.1f grados, %d escalones de %.0f cm, ancho %.1f" % (
        math.degrees(yaw), esc["dist"], math.degrees(esc["yaw"] - yaw), esc["escalones"], 100 * esc["escalon"], esc["ancho"]))


def probar_subida():
    nube = np.concatenate([piso(-1.5, 0.9, -1.5, 1.5, 0.0), escalera(0.9, 6, 0.17, 0.28, +1)])
    t, pts, esc = correr(nube)
    assert esc is not None and esc["tipo"] == "subida", esc
    assert abs(esc["dist"] - 0.9) < 0.12, esc
    # los escalones NO son obstaculos (se suben de frente)
    loc = pts
    en_esc = (loc[:, 0] > 0.95) & (loc[:, 0] < 2.4) & (np.abs(loc[:, 1]) < 0.5)
    frac = np.mean(pts[en_esc, 3] > 0.3)
    assert frac < 0.02, "escalones como obstaculo: %.1f%%" % (100 * frac)
    print("subida: dist %.2f m, %d escalones de %.0f cm, %.1f%% de puntos de escalon como obstaculo" % (
        esc["dist"], esc["escalones"], 100 * esc["escalon"], 100 * frac))


def probar_precipicio_y_muro():
    nube = np.concatenate([piso(-1.5, 1.0, -1.5, 1.5, 0.0), piso(1.0, 3.0, -1.5, 1.5, -0.6),
                           muro(-0.9, -1.5, 1.5, 0.0, 1.2)])
    t, pts, esc = correr(nube)
    # 09/11: 60 cm de golpe ES una caida para bajar en reversa (Korhan: "asi piense que es un barranco, que la baje";
    # en la escalera real el fondo se veia a 48-56 cm). Mas de caida_max (0.65 m) no
    assert esc is not None and esc["tipo"] == "bajada" and esc.get("caida"), esc
    estado = RNG.bit_generator.state            # (no cambiar el ruido de las pruebas de despues)
    hondo = np.concatenate([piso(-1.5, 1.0, -1.5, 1.5, 0.0), piso(1.0, 3.0, -1.5, 1.5, -0.9)])
    _, _, esc2 = correr(hondo)
    RNG.bit_generator.state = estado
    assert esc2 is None or esc2["tipo"] != "bajada", esc2
    borde = (pts[:, 3] >= 1.0) & (np.abs(pts[:, 0] - 0.95) < 0.12)
    assert borde.any(), "el precipicio deberia ser borde"
    m = (np.abs(pts[:, 0] + 0.9) < 0.08) & (pts[:, 2] > 0.4)
    assert m.any() and np.mean(pts[m, 3] > 0.3) > 0.98, "el muro deberia ser obstaculo"
    print("precipicio: borde marcado (%d puntos), muro obstaculo (%d puntos)" % (borde.sum(), m.sum()))


def probar_sin_escalera():
    nube = piso(-2, 3, -2, 2, 0.0)
    t, pts, esc = correr(nube)
    assert esc is None, esc
    assert not np.any(pts[:, 3] > 0.3), "piso plano con obstaculos"
    # 09/11 noche: un escalon de 15 cm HACIA ABAJO es una CAIDA (puede ser el primer escalon de una escalera: en la
    # exploracion real de las 20:31 iba derecho y la vio recien a 22 cm). Uno de 8 cm (umbral) se pisa
    estado = RNG.bit_generator.state
    nube = np.concatenate([piso(-1.5, 1.0, -1.5, 1.5, 0.0), piso(1.0, 3.0, -1.5, 1.5, -0.15)])
    t, pts, esc = correr(nube)
    assert esc is not None and esc["tipo"] == "bajada" and esc.get("caida"), esc
    nube = np.concatenate([piso(-1.5, 1.0, -1.5, 1.5, 0.0), piso(1.0, 3.0, -1.5, 1.5, -0.08)])
    t, pts, esc = correr(nube)
    RNG.bit_generator.state = estado
    assert esc is None or esc["tipo"] != "bajada", esc
    assert not np.any((pts[:, 3] >= 1.0) & (pts[:, 3] < 1.49) & (pts[:, 0] < 2.0)), "un umbral de 8 cm no es borde"
    print("piso plano: sin escalera; escalon de 15 cm hacia abajo = caida; umbral de 8 cm se pisa")


def probar_mapa_inclinado():
    """Mapa del SLAM torcido 7 grados (lo de antes): un piso plano NO es escalera ni obstaculo."""
    nube = piso(-3, 3, -2, 2, 0.0)
    a = math.radians(7)
    nube[:, 2] += math.tan(a) * nube[:, 0]
    t, pts, esc = correr(nube)
    assert esc is None, esc
    assert not np.any((pts[:, 3] > 0.3) & (pts[:, 3] < 1.0)), "piso inclinado con obstaculos"
    print("mapa inclinado 7 grados: ni escalera ni obstaculos")


def probar_bajada_lejos():
    """31/10: la misma escalera con el borde a 1.0 m del centro: desde 36 cm de alto el borde tapa TODOS los escalones
    (un escalon 17 cm abajo se ve recien a 1.47 veces la distancia al borde). No hay escalera que ver: lo que frena es
    el 'sin datos' de delante (el hueco)."""
    nube = visibles(np.concatenate([piso(-1.5, 1.0, -1.5, 1.5, 0.0), escalera(1.0, 6, 0.17, 0.28, -1)]), L1)
    t, pts, esc = correr(nube, sensor=L1)
    # 09/11: con 'caidas' (por defecto) el piso que se termina ES una bajada (caida, sin escalones vistos): la baja
    # go2_escaleras en reversa. Lo de abajo del borde queda bloqueado para el planificador igual.
    assert esc is not None and esc["tipo"] == "bajada" and esc.get("caida"), esc
    assert abs(esc["dist"] - 1.0) < 0.15, esc
    hueco = (pts[:, 3] >= 1.0) & (pts[:, 0] > 1.0) & (pts[:, 0] < 1.35) & (np.abs(pts[:, 1]) < 0.5)
    assert hueco.any(), "lo de mas alla del borde tiene que bloquear al planificador"
    print("bajada con el borde a 1 m: no se ve ningun escalon (solo %d puntos debajo), el hueco frena como 'sin datos'"
          % int((nube[:, 2] < -0.05).sum()))


def probar_bajada_reflejo():
    """31/10: lo que veia el perro en la casa: 'bajada a 1.0-1.6 m, 2 escalones de ~13 cm'. Con porcelanato, la parte de
    ABAJO de un sillon / cama (13 y 26 cm sobre el piso, el L1 no la ve directo) aparece reflejada como dos 'huellas'
    13 y 26 cm DEBAJO del piso, pegadas a donde termina el piso. Dentro de la sombra del borde: no es escalera.
    (Mas alla de ~1.3 m el porcelanato casi no devuelve piso: si lo devolviera, el filtro de espejo ya los sacaba.)"""
    nube = piso(-1.5, 1.3, -1.5, 1.5, 0.0)
    img = np.concatenate([piso(1.4, 1.7, -0.6, 0.6, -0.13), piso(1.7, 2.0, -0.6, 0.6, -0.26)])
    todo = np.concatenate([nube, img])
    for sombra, nombre in ((False, "antes"), (True, "ahora")):
        t = Terreno(sombra=sombra)
        t.agregar(0.0, todo, (L1[0], L1[1]))
        for k in range(4):
            pts, esc = t.calcular(0.1 * k, L1[0], L1[1], L1[2], 0.0)
        bloq = int(((np.abs(pts[:, 3] - 1.3) < 0.02)).sum())
        print("reflejo de abajo de un sillon (%s): escalera %s, %d puntos de bajada bloqueando%s"
              % (nombre, None if esc is None else "%s a %.2f m" % (esc["tipo"], esc["dist"]), bloq,
                 "" if not sombra else " (%s)" % t.est.get("descartada")))
        if sombra:
            assert (esc is None or esc["tipo"] != "bajada") and bloq == 0, esc
            assert t.n_descartadas > 0
        else:
            assert esc is not None and esc["tipo"] == "bajada", "la prueba deberia mostrar el problema de antes"


def probar_bordes_sueltos():
    """31/10: celdas sueltas con 2-3 puntos 'altos' a 1.5-2.5 m (lejos casi no vuelve piso del porcelanato): antes cada
    una era BORDE (obstaculo). Una caja de verdad (varias celdas seguidas) sigue siendo borde."""
    nube = piso(-1.5, 3.0, -1.5, 1.5, 0.0)
    sueltos = [(1.55, 0.35), (1.85, -0.45), (2.15, 0.05), (2.45, -0.25), (2.05, 0.75)]
    for x, y in sueltos:     # en esas celdas no volvio piso (brillo): solo 2-3 puntos de algo a 30 cm
        cx, cy = math.floor(x / 0.1) * 0.1, math.floor(y / 0.1) * 0.1
        nube = nube[~((nube[:, 0] >= cx - 0.04) & (nube[:, 0] < cx + 0.14) & (nube[:, 1] >= cy - 0.04) & (nube[:, 1] < cy + 0.14))]
    altos = np.array([[x, y, 0.30] for x, y in sueltos] + [[x + 0.02, y, 0.36] for x, y in sueltos])   # 2 voxeles de 5 cm
    caja = np.concatenate([piso(0.9, 1.3, -1.2, -0.8, 0.30), muro(0.9, -1.2, -0.8, 0.27, 0.30)])
    sin_caja = nube[~((nube[:, 0] > 0.88) & (nube[:, 0] < 1.32) & (nube[:, 1] > -1.22) & (nube[:, 1] < -0.78))]
    todo = np.concatenate([sin_caja, altos, caja])
    for minimo, nombre in ((0, "antes"), (6, "ahora")):
        t = Terreno(borde_solo_min=minimo)
        t.agregar(0.0, todo, (L1[0], L1[1]))
        pts, _ = t.calcular(0.0, L1[0], L1[1], L1[2], 0.0)
        borde = np.abs(pts[:, 3] - 1.4) < 0.02
        lejos = borde & (pts[:, 0] > 1.45)
        en_caja = borde & (pts[:, 0] > 0.85) & (pts[:, 0] < 1.35) & (pts[:, 1] < -0.75) & (pts[:, 1] > -1.25)
        print("bordes sueltos lejos (%s): %d puntos de borde sueltos, caja de verdad: %d puntos de borde"
              % (nombre, int(lejos.sum()), int(en_caja.sum())))
        if minimo:
            assert not lejos.any() and en_caja.sum() >= 8, (lejos.sum(), en_caja.sum())
        else:
            assert lejos.any()


def probar_reflejos():
    """30/10 noche: piso brillante: puntos SUELTOS 35 cm por debajo del piso (reflejos) a 1.3-2.5 m. Antes cada uno era el
    'piso' de su celda: el piso de verdad salia 'alto' y las celdas de al lado BORDE (pared falsa delante)."""
    nube = piso(-1.5, 3.0, -1.5, 1.5, 0.0)
    reflejos = np.array([[1.35, 0.05, -0.35], [1.75, -0.15, -0.36], [2.05, 0.25, -0.34], [2.45, 0.0, -0.35],
                         [1.55, 0.45, -0.37]])
    for apoyo, espero in ((0.0, True), (0.04, False)):
        t = Terreno(apoyo=apoyo)
        t.agregar(0.0, np.concatenate([nube, reflejos]), (0.3, 0.0))
        pts, _ = t.calcular(0.0, 0.3, 0.0, 0.32, 0.0)
        malos = pts[(pts[:, 3] >= 0.3) & (pts[:, 0] > 1.0)]
        print("reflejos bajo el piso, apoyo %.2f: %d puntos de obstaculo/borde delante (%s)"
              % (apoyo, len(malos), "como antes" if apoyo == 0 else "ahora"))
        assert (len(malos) > 0) == espero
    # y un escalon de verdad (obstaculo de 25 cm) sigue saliendo: el piso con apoyo no lo borra
    t = Terreno()
    caja = np.concatenate([piso(1.5, 1.9, -0.2, 0.2, 0.25), muro(1.5, -0.2, 0.2, 0.0, 0.25)])
    sin_caja = nube[~((nube[:, 0] > 1.5) & (nube[:, 0] < 1.9) & (np.abs(nube[:, 1]) < 0.2))]   # debajo no se ve el piso
    t.agregar(0.0, np.concatenate([sin_caja, caja]), (0.3, 0.0))
    pts, _ = t.calcular(0.0, 0.3, 0.0, 0.32, 0.0)
    assert np.any((np.abs(pts[:, 3] - 1.4) < 0.02) & (pts[:, 0] > 1.4) & (pts[:, 0] < 2.0)), "la caja tiene que ser BORDE"


def probar_espejo():
    """31/10: PISO ESPEJO (porcelanato; calibrar-lidar midio 100 puntos bajo el piso por nube): la pared de adelante y el
    sillon aparecen reflejados DEBAJO del piso. Antes armaban bajadas/escaleras/bordes falsos delante del perro."""
    nube = piso(-1.5, 3.0, -1.5, 1.5, 0.0)
    pared = muro(2.6, -1.5, 1.5, 0.0, 1.5)
    sillon = np.concatenate([muro(1.6, 0.6, 1.4, 0.0, 0.45), piso(1.6, 2.2, 0.6, 1.4, 0.45)])
    reales = np.concatenate([pared, sillon])
    reflejo = reales[(reales[:, 2] > 0.03) & (RNG.random(len(reales)) < 0.6)].copy()
    reflejo[:, 2] = -reflejo[:, 2] + RNG.normal(0, 0.01, len(reflejo))      # la imagen espejo, debajo del piso
    reflejo[:, 0] += RNG.normal(0, 0.02, len(reflejo))
    todo = np.concatenate([nube, reales, reflejo])
    for espejo, nombre in ((False, "antes"), (True, "ahora")):
        t = Terreno(espejo=espejo)
        t.agregar(0.0, todo, (0.3, 0.0))
        for k in range(4):
            pts, esc = t.calcular(0.1 * k, 0.3, 0.0, 0.32, 0.0)
        bajo = int((t.P[:, 2] < -0.05).sum())
        malos = pts[(np.abs(pts[:, 3] - 1.4) < 0.02) | (np.abs(pts[:, 3] - 1.3) < 0.02)]
        print("piso espejo (%s): %d puntos bajo el piso quedan, %d puntos de borde/bajada, escalera: %s"
              % (nombre, bajo, len(malos), None if esc is None else esc["tipo"]))
        if espejo:
            assert bajo < 0.05 * len(reflejo) and esc is None, (bajo, esc)
    # una escalera que BAJA de verdad sigue apareciendo con el filtro prendido
    t, pts, esc = correr(visibles(np.concatenate([piso(-1.5, 0.6, -1.5, 1.5, 0.0), escalera(0.6, 6, 0.17, 0.28, -1)]), L1),
                         sensor=L1)
    t.calcular(0.4, *L1, 0.0)
    pts, esc = t.calcular(0.5, *L1, 0.0)
    assert esc is not None and esc["tipo"] == "bajada", esc
    print("y una escalera que baja de verdad se sigue viendo (no tiene nada real en su imagen espejo)")


def probar_tiempo():
    import time
    nube = np.concatenate([piso(-4, 4, -4, 4, 0.0, 0.03), escalera(1.0, 6, 0.17, 0.28, -1)])
    t = Terreno()
    t.agregar(0.0, nube, (0.3, 0.0))
    t0 = time.perf_counter()
    for _ in range(5):
        t.calcular(0.0, 0.3, 0.0, 0.32, 0.0)
    ms = (time.perf_counter() - t0) / 5 * 1000
    print("tiempo: %.0f ms por calculo con %d puntos" % (ms, len(t.P)))
    assert ms < 400, "demasiado lento"   # (en la laptop ~30-50 ms; aca la CPU puede estar ocupada)


if __name__ == "__main__":
    probar_bajada(0.0)
    probar_bajada(math.radians(35))
    probar_subida()
    probar_precipicio_y_muro()
    probar_sin_escalera()
    probar_mapa_inclinado()
    probar_bajada_lejos()
    probar_bajada_reflejo()
    probar_bordes_sueltos()
    probar_reflejos()
    probar_espejo()
    probar_tiempo()
    print("OK terreno")
