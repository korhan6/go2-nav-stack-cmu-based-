"""01/11 tarde: "el mapa no se actualiza en real time, me le pare al frente, y cuando me quite, me seguia viendo ahi" +
"avece ve cosas q no estan". Sin ROS (~2 min), con los modulos REALES y un L1 simulado por rayos (piso, paredes y cajas
solidas; campo de vision del Go2: +13 grados adelante, +4 a los costados, -15 atras; zona ciega 0.3 m).

  1. mapa   go2_mapa (filtros.AcumuladorMapa.despejar): la persona que se va desaparece del mapa en ~1-3 s; las paredes
            (tambien una rasante a 25 cm del perro), los muebles y lo que queda atras NO se borran.
  2. grilla la grilla del A* (ruta.Grilla) y el terreno: alguien pegado a la nariz o al costado que se va se borra; las
            paredes que el L1 deja de ver (costado, atras, nariz) siguen sin borrarse, ahora tambien con los rayos.
  3. calib  la tabla de rango del L1 descarta lo no creible ('118 cm -18.1' deformaba toda la nube).
  4. nodo   el nodo go2_mapa entero (ROS simulado): la persona sale de /go2/mapa_paredes.

    python3 pruebas/prueba_mapa_vivo.py            (todo)
    python3 pruebas/prueba_mapa_vivo.py mapa       (mapa | grilla | calib | nodo)
"""
import math
import os
import sys

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "..", "ros_ws", "src", "go2_v2"))
sys.path.insert(0, AQUI)
from go2_v2 import calib_lidar as CL                            # noqa: E402
from go2_v2.filtros import AcumuladorMapa, decodificar          # noqa: E402
from go2_v2.ruta import OBSTACULO, GrillaPisos                  # noqa: E402
from go2_v2.terreno import Terreno                              # noqa: E402
import prueba_paredes_omni as PO                                # noqa: E402

L1Z, SX = 0.32, 0.3
FALLAS = []


def chequear(ok, texto):
    print(("ok   " if ok else "MAL  ") + texto)
    if not ok:
        FALLAS.append(texto)


def escanear(o, yaw, cajas, rng, n=600, ciego=0.3, rmax=8.0, ruido=0.015):
    """Rayos del L1 en 'o' contra el piso (z = 0) y cajas solidas [(x0, y0, x1, y1, z_arriba)]. (m, 3) en el mapa."""
    az = rng.uniform(-math.pi, math.pi, n)
    el = np.arcsin(rng.uniform(-1.0, np.sin(PO.elev_max(az))))
    D = np.c_[np.cos(el) * np.cos(az + yaw), np.cos(el) * np.sin(az + yaw), np.sin(el)]
    t = np.full(n, np.inf)
    m = D[:, 2] < -1e-6
    t[m] = -o[2] / D[m, 2]
    for x0, y0, x1, y1, zt in cajas:
        lo, hi = np.array([x0, y0, 0.0]), np.array([x1, y1, zt])
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b = (lo - o) / D, (hi - o) / D
        tmin, tmax = np.nanmax(np.minimum(a, b), axis=1), np.nanmin(np.maximum(a, b), axis=1)
        hit = (tmax >= tmin) & (tmin > 0) & (tmin < t)
        t[hit] = tmin[hit]
    v = np.isfinite(t) & (t <= rmax) & (t >= ciego)
    return o + D[v] * t[v, None] + rng.normal(0, ruido, (int(v.sum()), 3))


# ------------------------------------------------------------------------------------------------ 1. mapa (go2_mapa)
def mapa_sim(despejar, persona=(1.1, 0.1), lado=-0.5, n=300, seed=0):
    """Perro quieto 10 s (una persona delante los primeros 5 s), camina 15 s por al lado de la pared y = lado, se da vuelta y
    vuelve. Devuelve el historial (t, voxeles de persona, de pared, del mueble) visibles como en go2_mapa, y el mapa."""
    rng = np.random.default_rng(seed)
    m = AcumuladorMapa(tam=0.05, celda=0.15)
    paredes = [(-1.05, lado - 0.05, 5.05, lado, 2.5), (-1.05, 2.5, 5.05, 2.55, 2.5), (-1.05, lado - 0.05, -1.0, 2.55, 2.5),
               (5.0, lado - 0.05, 5.05, 2.55, 2.5), (2.0, 1.0, 2.6, 1.6, 0.75)]
    px, py = persona
    pers = (px - 0.15, py - 0.2, px + 0.15, py + 0.2, 1.7)
    hist, t, k = [], 0.0, 0
    while t < 40.0:
        cx, yaw = (0.0, 0.0) if t < 10 else ((0.25 * (t - 10), 0.0) if t < 25 else (3.75 - 0.25 * (t - 25), math.pi))
        o = np.array([cx + SX * math.cos(yaw), 0.0, L1Z])
        p = escanear(o, yaw, paredes + ([pers] if t < 5.0 else []), rng, n=n)
        m.agregar(p)
        if despejar:
            m.despejar(p, o, 0.0)
        if k % 10 == 0:
            m.consolidar()
            c = (decodificar(m.claves[m.visibles(5, 6)]) + 0.5) * m.tam          # lo que publica go2_mapa
            alto = c[:, 2] > 0.10                                                 # /go2/mapa_paredes
            en_p = alto & (np.abs(c[:, 0] - px) < 0.25) & (np.abs(c[:, 1] - py) < 0.3)
            en_par = alto & ((np.abs(c[:, 1] - (lado - 0.025)) < 0.1) | (np.abs(c[:, 1] - 2.525) < 0.1) |
                             (np.abs(c[:, 0] + 1.025) < 0.1) | (np.abs(c[:, 0] - 5.025) < 0.1))
            mueble = alto & (c[:, 0] > 1.9) & (c[:, 0] < 2.7) & (c[:, 1] > 0.9) & (c[:, 1] < 1.7)
            hist.append((round(t, 1), int(en_p.sum()), int(en_par.sum()), int(mueble.sum())))
        t += 0.1
        k += 1
    m.consolidar()
    return hist, (decodificar(m.claves[m.visibles(5, 6)]) + 0.5) * m.tam


def prueba_mapa():
    print("== go2_mapa: lo que se fue se borra, las paredes no")
    for nombre, kw in (("delante a 1.1 m", {}), ("pegada a la nariz", dict(persona=(0.8, 0.0))),
                       ("al costado", dict(persona=(0.4, 0.8))), ("pasillo de 50 cm (pared a 25 cm)", dict(lado=-0.25, n=600))):
        h0, c0 = mapa_sim(False, **kw)
        h1, c1 = mapa_sim(True, **kw)
        antes = [x[1] for x in h1 if x[0] == 4.0][0]
        a3 = [x[1] for x in h1 if x[0] == 8.0][0]
        lado = kw.get("lado", -0.5)

        def columnas(c):           # la pared rasante: (x, z) con algo de pared (agujeros = columnas que faltan)
            w = (np.abs(c[:, 1] - (lado - 0.025)) < 0.08) & (c[:, 2] > 0.1) & (c[:, 2] < 1.5)
            return set(map(tuple, np.round(c[w][:, [0, 2]] / 0.05).astype(int).tolist()))
        huecos = len(columnas(c0) - columnas(c1)) / max(1, len(columnas(c0)))
        sigue = [x[1] for x in h0 if x[0] == 8.0][0]
        chequear(antes > 30 and sigue >= 0.9 * antes and a3 <= 0.2 * antes and huecos < 0.02 and h1[-1][2] >= 0.98 * h0[-1][2]
                 and h1[-1][3] >= 0.85 * h0[-1][3],
                 "persona %-32s %3d voxeles -> 3 s despues %3d (sin despejar %3d) | pared rasante: %.1f %% de huecos, paredes "
                 "%d de %d, mueble %d de %d" % (nombre, antes, a3, sigue, 100 * huecos, h1[-1][2], h0[-1][2], h1[-1][3], h0[-1][3]))
    # lo que queda ATRAS (fuera de la vista) no se toca: el perro mira la caja y despues le da la espalda 20 s
    rng = np.random.default_rng(5)
    m = AcumuladorMapa(tam=0.05, celda=0.15)
    caja = (1.5, -0.3, 1.9, 0.3, 0.6)
    vis = []
    for k in range(300):
        yaw = 0.0 if k < 50 else math.pi
        o = np.array([SX * math.cos(yaw), 0.0, L1Z])
        p = escanear(o, yaw, [caja], rng)
        m.agregar(p)
        m.despejar(p, o, 0.0)
        if k in (49, 299):
            m.consolidar()
            c = (decodificar(m.claves[m.visibles(5, 6)]) + 0.5) * m.tam
            vis.append(int(((c[:, 0] > 1.4) & (c[:, 2] > 0.1)).sum()))
    chequear(vis[0] > 30 and vis[1] == vis[0], "caja que queda atras 25 s: %d voxeles -> %d" % tuple(vis))


# ------------------------------------------------------------------------------------------------ 2. grilla y terreno
def grilla_persona(px, py, rayos=True, T=24.0):
    rng = np.random.default_rng(0)
    ter = Terreno(sensor_x=SX)
    g = GrillaPisos(salto=1.2, res=0.1, lado=60.0, altura=0.3, radio=0.19)
    l1x, l1y, yaw = SX, 0.0, 0.0
    t, n, t_g, t_t, vio, buf = 0.0, 0, None, None, False, []
    while t < T:
        par = PO.caja(px - 0.15, py - 0.2, px + 0.15, py + 0.2) if t < 4.0 else []
        sc = PO.escanear(l1x, l1y, yaw, par, rng, alto=1.7)
        ter.agregar(t, sc, (l1x, l1y), pose=(l1x, l1y, L1Z, yaw))
        buf.append(((l1x, l1y, L1Z), sc[np.abs(sc[:, 2]) < 0.06]))
        pts, _ = ter.calcular(t, l1x, l1y, L1Z, yaw)
        if n % 3 == 0:
            g.actualizar(pts[pts[:, 3] < 1.49], 0.0, t, vision=(l1x, l1y, L1Z, yaw), rayos=buf if rayos else None)
            buf = []
            gg = g.pisos[g.actual][1]
            i, j = gg.celda(px, py)
            hay = bool((gg.c[i - 2:i + 3, j - 2:j + 3] == OBSTACULO).any())
            hay_t = bool(((np.abs(pts[:, 0] - px) < 0.3) & (np.abs(pts[:, 1] - py) < 0.3) & (pts[:, 3] > 0.3)
                          & (pts[:, 3] < 1.49)).any())
            vio |= t < 4.0 and hay
            if t > 4.0 and t_g is None and not hay:
                t_g = t - 4.0
            if t > 4.0 and t_t is None and not hay_t:
                t_t = t - 4.0
        t += 1 / 15.0
        n += 1
    return vio, t_g, t_t


def grilla_paredes(paredes, fases, pared, meta, rayos=True, seed=0):
    rng = np.random.default_rng(seed)
    ter = Terreno(sensor_x=SX)
    g = GrillaPisos(salto=1.2, res=0.1, lado=60.0, altura=0.3, radio=0.19)
    t, out, buf = 0.0, [], []
    for nombre, pose_f, hasta in fases:
        n, t0 = 0, t
        while t < hasta:
            cx, cy, yaw = pose_f(t - t0)
            l1x, l1y = cx + SX * math.cos(yaw), cy + SX * math.sin(yaw)
            sc = PO.escanear(l1x, l1y, yaw, paredes, rng)
            ter.agregar(t, sc, (l1x, l1y), pose=(l1x, l1y, L1Z, yaw))
            buf.append(((l1x, l1y, L1Z), sc[np.abs(sc[:, 2]) < 0.06]))
            pts, _ = ter.calcular(t, l1x, l1y, L1Z, yaw)
            if n % 3 == 0:
                g.actualizar(pts[pts[:, 3] < 1.49], 0.0, t, vision=(l1x, l1y, L1Z, yaw), rayos=buf if rayos else None)
                buf = []
            t += 1 / 15.0
            n += 1
        gg = g.pisos[g.actual][1]
        (ax, ay), (bx, by) = pared
        L = math.hypot(bx - ax, by - ay)
        marcada = np.mean([bool((gg.c[i - 1:i + 2, j - 1:j + 2] == OBSTACULO).any()) for i, j in
                           (gg.celda(ax + (bx - ax) * s / L, ay + (by - ay) * s / L) for s in np.arange(0.05, L - 0.05, 0.1))])
        out.append((nombre, float(marcada), PO.cruza(g.planificar((cx, cy), meta, lo_mas_cerca=True), [pared])))
    return out


def prueba_grilla():
    print("== grilla del A* y terreno: la persona que se va se borra")
    for nombre, (px, py), tope_g in (("delante a 1.1 m", (1.1, 0.0), 5.0), ("pegada a la nariz (cara a 27 cm)", (0.8, 0.0), 5.0),
                                     ("al costado a 1 m", (0.2, -1.0), 8.0), ("al costado a 0.6 m", (0.1, 0.65), 12.0)):
        vio, t_g, t_t = grilla_persona(px, py)
        chequear(vio and t_g is not None and t_g <= tope_g and t_t is not None and t_t <= 2.5,
                 "persona %-34s terreno libre en %s s, grilla en %s s (tope %.0f)" % (
                     nombre, t_t and round(t_t, 1), t_g and round(t_g, 1), tope_g))
    print("== ... y las paredes que el L1 deja de ver siguen (con los rayos)")
    cuarto = PO.caja(-2, -2, 1.0, 2)

    def quieto(p):
        return lambda dt: p
    res = grilla_paredes(cuarto, [("la mira de frente", quieto((0.0, 0.0, 0.0)), 3.0),
                                  ("5 s con la pared al COSTADO", quieto((0.0, 0.0, math.pi / 2)), 8.0),
                                  ("20 s con la pared ATRAS", quieto((0.0, 0.0, math.pi)), 28.0)],
                         ((1.0, -1.9), (1.0, 1.9)), (2.5, 0.0))
    res += grilla_paredes(cuarto, [("la mira a 1.2 m", quieto((-0.9, 0.0, 0.0)), 3.0),
                                   ("10 s con la nariz a 15 cm", quieto((0.5, 0.0, 0.0)), 13.0)],
                          ((1.0, -1.9), (1.0, 1.9)), (2.5, 0.0))
    pas = [((-1, 0.45), (6, 0.45)), ((-1, -0.45), (2.0, -0.45)), ((2.8, -0.45), (6, -0.45)), ((2.0, -0.45), (2.0, -3)),
           ((2.8, -0.45), (2.8, -3))]
    res += grilla_paredes(pas, [("pasillo de 90 cm: camina por al lado", lambda dt: (1.0 + 0.3 * dt, 0.0, 0.0), 10.0),
                                ("... y queda quieto 10 s", lambda dt: (4.0, 0.0, 0.0), 20.0)],
                          ((1.2, 0.45), (3.9, 0.45)), (2.0, 2.0))
    for nombre, marcada, cr in res:
        chequear(marcada > 0.95 and cr is None, "%-38s pared marcada %3.0f%%, ruta %s" % (
            nombre, 100 * marcada, "CRUZA en %s" % (cr,) if cr else "no la cruza"))


# ------------------------------------------------------------------------------------------------ 4. nodo go2_mapa
def prueba_nodo():
    """El nodo go2_mapa entero con el ROS simulado de prueba_nodos_sin_ros: /registered_scan + /state_estimation."""
    print("== el nodo go2_mapa (ROS simulado): la persona sale de /go2/mapa_paredes")
    import array
    import tempfile
    sys.argv = ["x"]
    import prueba_nodos_sin_ros as F
    from go2_v2 import mapa as MP
    tmp = tempfile.mkdtemp()
    home = os.environ.get("HOME")
    os.environ["HOME"] = tmp                   # la sesion del mapa HD se graba en ~/.go2_v2/sesiones
    try:
        mp = MP.Mapa()
    finally:
        os.environ["HOME"] = home

    def nube(xyz):
        m = F.Msg()
        m.header.frame_id = "map"
        m.height, m.width, m.point_step, m.row_step = 1, len(xyz), 12, 12 * len(xyz)
        m.fields = [F.Msg(name=k, offset=4 * i, datatype=7, count=1) for i, k in enumerate("xyz")]
        b = array.array("B")
        b.frombytes(np.ascontiguousarray(xyz, np.float32).tobytes())
        m.data = b
        return m
    od = F.Msg()
    od.pose.pose.position.x, od.pose.pose.position.y, od.pose.pose.position.z = SX, 0.0, L1Z
    od.pose.pose.orientation.x = od.pose.pose.orientation.y = od.pose.pose.orientation.z = 0.0
    od.pose.pose.orientation.w = 1.0
    mp.subs["/state_estimation"](od)
    rng = np.random.default_rng(2)
    o = np.array([SX, 0.0, L1Z])
    paredes = [(-1.05, -1.05, 4.05, -1.0, 2.5), (-1.05, 2.0, 4.05, 2.05, 2.5), (4.0, -1.05, 4.05, 2.05, 2.5)]
    pers = (1.0, -0.2, 1.3, 0.2, 1.7)
    cuenta = {}
    for k in range(100):
        mp.subs["/registered_scan"](nube(escanear(o, 0.0, paredes + ([pers] if k < 50 else []), rng)))
        if k % 10 == 9:
            for _, cb in mp.timers:
                cb()
            xyz = np.frombuffer(bytes(mp.pubs["/go2/mapa_paredes"].salida[-1].data), np.float32).reshape(-1, 3)
            cuenta[k + 1] = (int(((xyz[:, 0] > 0.9) & (xyz[:, 0] < 1.4) & (np.abs(xyz[:, 1]) < 0.3)).sum()),
                             int((xyz[:, 0] > 3.9).sum()))
    chequear(cuenta[50][0] > 30 and cuenta[80][0] <= 0.2 * cuenta[50][0] and cuenta[100][1] >= 0.98 * cuenta[50][1] and
             mp.n_despejados > 0, "persona en /go2/mapa_paredes: %d puntos -> 3 s despues de irse %d; la pared del fondo %d -> %d"
             % (cuenta[50][0], cuenta[80][0], cuenta[50][1], cuenta[100][1]))
    mp.despejar = False                        # despejar:=false: como antes (no borra nada)
    n0 = len(mp.m.claves)
    mp.subs["/registered_scan"](nube(escanear(o, 0.0, paredes, rng)))
    mp.m.consolidar()
    chequear(len(mp.m.claves) >= n0, "despejar:=false: no borra")
    if mp.grab is not None:
        mp.grab.cerrar()


# ------------------------------------------------------------------------------------------------ 3. calibracion
def prueba_calib():
    print("== tabla de rango del L1")
    ok, mal = CL.tabla_creible([(0.51, 0.096), (0.76, -0.016), (1.18, -0.181)])      # la de la sesion del 01/11
    chequear(ok == [(0.51, 0.096), (0.76, -0.016)] and mal == [(1.18, -0.181)],
             "la de hoy: queda %s, descarta %s" % (ok, mal))
    import tempfile
    d = tempfile.mkdtemp()
    ruta = os.path.join(d, "calib_lidar.yaml")
    with open(ruta, "w") as f:
        f.write("montaje_roll_grados: 0.1\nmontaje_pitch_grados: -0.2\nmontaje_yaw_grados: 0.0\nrango_sesgo_m: 0.0\n"
                "rango_tabla_m: [0.51, 0.096, 0.76, -0.016, 1.18, -0.181]\n")
    c = CL.leer(ruta)
    chequear(c["tabla"] == ok and c["tabla_descartada"] == mal and abs(c["roll"] - 0.1) < 1e-9,
             "leer(): go2_sensores aplica %s (descartado %s)" % (c["tabla"], c["tabla_descartada"]))


if __name__ == "__main__":
    que = sys.argv[1:] or ["mapa", "grilla", "calib", "nodo"]
    for q in que:
        {"mapa": prueba_mapa, "grilla": prueba_grilla, "calib": prueba_calib, "nodo": prueba_nodo}[q]()
    if FALLAS:
        print("FALLAN %d:\n  %s" % (len(FALLAS), "\n  ".join(FALLAS)))
        sys.exit(1)
    print("OK mapa vivo")
