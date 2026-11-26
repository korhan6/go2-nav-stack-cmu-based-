"""01/11: "a veces quiere hacer que el robot atraviese paredes y se choca" + OMNI (esquivar de costado). Sin ROS (~3 min).

Usa los modulos REALES (terreno.py, ruta.py, metas.MetasPropio, planlocal.py, guardian_logica.py) con un L1 simulado por
rayos (piso + paredes) con el campo de vision del Go2 medido en crudo_2 (+13 grados adelante, +4 a los costados, -15 atras)
y la zona ciega de FAST-LIO (0.3 m). El pathFollower de CMU es el port de prueba_planlocal_lazo.py (dos: el de siempre y el
omni, dirDiffThre 1.4).

LA CAUSA (simulado con el codigo de antes): el L1 no ve una pared que queda al costado, atras o pegada a la nariz, pero SI
ve el piso al pie. El terreno olvidaba la pared a los 2 s y la grilla del A* la borraba por 'ver solo piso' en esas celdas
(pared al costado 5 s: quedaba el 65 %; atras 6 s: el 16 %; nariz a 15 cm 6 s: el 81 %) -> la ruta cruzaba la pared, el
planificador local y el freno tampoco la veian.

    python3 pruebas/prueba_paredes_omni.py          (todo)
    python3 pruebas/prueba_paredes_omni.py paredes  (paredes | persona | guardian | omni | lazo)
"""
import math
import os
import sys

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "..", "ros_ws", "src", "go2_v2"))
sys.path.insert(0, AQUI)
from go2_v2 import guardian_logica as GL                       # noqa: E402
from go2_v2 import planlocal as PLm                            # noqa: E402
from go2_v2.metas import MetasPropio                           # noqa: E402
from go2_v2.planlocal import PlanLocal, obstaculos_de_terreno  # noqa: E402
from go2_v2.ruta import OBSTACULO, GrillaPisos                 # noqa: E402
from go2_v2.terreno import Terreno                             # noqa: E402
import prueba_planlocal_lazo as LZ                             # noqa: E402

L1_ALTO = 0.32
SX = 0.3
FALLAS = []


def chequear(ok, texto):
    print(("ok   " if ok else "MAL  ") + texto, flush=True)
    if not ok:
        FALLAS.append(texto)


# ------------------------------------------------------------------------------------------------ L1 por rayos
def elev_max(az):
    c, s = np.cos(az), np.abs(np.sin(az))
    return np.radians(np.where(c >= 0, 13.0 * c + 4.0 * s, 15.0 * c + 4.0 * s))


def escanear(l1x, l1y, yaw, paredes, rng, n=700, ciego=0.3, alto=1.0, rmax=8.0, ruido=0.01):
    """Rayos del L1 contra el piso (z = 0) y paredes verticales [((x1, y1), (x2, y2))]. (m, 3) en el mapa."""
    az = rng.uniform(-math.pi, math.pi, n)
    el = np.arcsin(rng.uniform(-1.0, np.sin(elev_max(az))))
    dx, dy, dz = np.cos(el) * np.cos(az + yaw), np.cos(el) * np.sin(az + yaw), np.sin(el)
    t = np.full(n, np.inf)
    m = dz < -1e-6
    t[m] = -L1_ALTO / dz[m]
    for (ax, ay), (bx, by) in paredes:
        ex, ey = bx - ax, by - ay
        den = dx * ey - dy * ex
        ok = np.abs(den) > 1e-9
        qx, qy = ax - l1x, ay - l1y
        d = np.where(ok, den, 1.0)
        tt = np.where(ok, (qx * ey - qy * ex) / d, np.inf)
        uu = np.where(ok, (qx * dy - qy * dx) / d, -1.0)
        z = L1_ALTO + tt * dz
        hit = ok & (tt > 0) & (uu >= 0) & (uu <= 1) & (z >= 0) & (z <= alto) & (tt < t)
        t[hit] = tt[hit]
    v = np.isfinite(t) & (t <= rmax) & (t >= ciego)
    p = np.c_[l1x + t[v] * dx[v], l1y + t[v] * dy[v], L1_ALTO + t[v] * dz[v]]
    return p + rng.normal(0, ruido, p.shape)


def caja(x0, y0, x1, y1):
    return [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]


def cruza(camino, paredes, margen=0.02):
    """Primer cruce de la ruta con una pared, o None."""
    if not camino or len(camino) < 2:
        return None
    for (x0, y0), (x1, y1) in zip(camino, camino[1:]):
        for (ax, ay), (bx, by) in paredes:
            d1x, d1y, d2x, d2y = x1 - x0, y1 - y0, bx - ax, by - ay
            den = d1x * d2y - d1y * d2x
            if abs(den) < 1e-12:
                continue
            u = ((ax - x0) * d2y - (ay - y0) * d2x) / den
            v = ((ax - x0) * d1y - (ay - y0) * d1x) / den
            if 0 <= u <= 1 and margen <= v <= 1 - margen:
                return (round(x0 + u * d1x, 2), round(y0 + u * d1y, 2))
    return None


# ------------------------------------------------------------------------------------------------ 1. paredes
def prueba_paredes():
    """El perro ve una pared y despues la deja al costado, atras o pegada a la nariz: la grilla NO la borra."""
    print("== paredes que el L1 deja de ver (cuarto cerrado, la meta del otro lado de la pared x = 1)")
    cuarto = caja(-2, -2, 1.0, 2)

    def correr(fases, seed=0):
        rng = np.random.default_rng(seed)
        ter = Terreno(sensor_x=SX)
        g = GrillaPisos(salto=1.2, res=0.1, lado=60.0, altura=0.3, radio=0.19)
        t, out = 0.0, []
        for nombre, (cx, cy, yaw), hasta in fases:
            n = 0
            while t < hasta:
                l1x, l1y = cx + SX * math.cos(yaw), cy + SX * math.sin(yaw)
                ter.agregar(t, escanear(l1x, l1y, yaw, cuarto, rng), (l1x, l1y), pose=(l1x, l1y, L1_ALTO, yaw))
                pts, _ = ter.calcular(t, l1x, l1y, L1_ALTO, yaw)
                if n % 3 == 0:
                    g.actualizar(pts[pts[:, 3] < 1.49], 0.0, t, vision=(l1x, l1y, L1_ALTO, yaw))
                t += 1 / 15.0
                n += 1
            gg = g.pisos[g.actual][1]
            js = [gg.celda(1.0, y)[1] for y in np.arange(-1.5, 1.51, 0.1)]
            i = gg.celda(1.001, 0)[0]
            marcada = float((gg.c[i - 1:i + 1, js] == OBSTACULO).any(0).mean())
            c = g.planificar((cx, cy), (2.5, 0.0), lo_mas_cerca=True)
            out.append((nombre, marcada, cruza(c, [((1.0, -1.9), (1.0, 1.9))])))
        return out

    for nombre, marcada, cr in correr([("la mira de frente", (0.0, 0.0, 0.0), 3.0),
                                      ("5 s con la pared al COSTADO", (0.0, 0.0, math.pi / 2), 8.0),
                                      ("6 s con la pared ATRAS", (0.0, 0.0, math.pi), 14.0)]) + \
            correr([("la mira a 1.2 m", (-0.9, 0.0, 0.0), 3.0),
                    ("10 s con la nariz a 15 cm (zona ciega)", (0.5, 0.0, 0.0), 13.0)]):
        chequear(marcada > 0.95 and cr is None, "%-40s pared marcada %3.0f%%, ruta %s" % (
            nombre, 100 * marcada, "CRUZA en %s" % (cr,) if cr else "no la cruza"))


# ------------------------------------------------------------------------------------------------ 2. persona
def prueba_persona():
    """Una persona delante que se va se sigue borrando como antes (terreno 2 s, grilla en unos segundos)."""
    print("== una persona (40 cm) delante que se va")
    for nombre, px in (("a 1.5 m", 1.8), ("a 0.7 m", 1.0)):
        rng = np.random.default_rng(0)
        ter = Terreno(sensor_x=SX)
        g = GrillaPisos(salto=1.2, res=0.1, lado=60.0, altura=0.3, radio=0.19)
        l1x, l1y, yaw = SX, 0.0, 0.0
        t, n, t_g, t_t = 0.0, 0, None, None
        while t < 9.0:
            par = caja(px - 0.2, -0.2, px + 0.2, 0.2) if t < 3.0 else []
            ter.agregar(t, escanear(l1x, l1y, yaw, par, rng), (l1x, l1y), pose=(l1x, l1y, L1_ALTO, yaw))
            pts, _ = ter.calcular(t, l1x, l1y, L1_ALTO, yaw)
            if n % 3 == 0:
                g.actualizar(pts[pts[:, 3] < 1.49], 0.0, t, vision=(l1x, l1y, L1_ALTO, yaw))
                gg = g.pisos[g.actual][1]
                i, j = gg.celda(px, 0.0)
                hay_g = bool((gg.c[i - 2:i + 3, j - 2:j + 3] == OBSTACULO).any())
                hay_t = bool(((np.abs(pts[:, 0] - px) < 0.3) & (np.abs(pts[:, 1]) < 0.3) & (pts[:, 3] > 0.3)
                              & (pts[:, 3] < 1.49)).any())
                if t > 3.0 and t_g is None and not hay_g:
                    t_g = t - 3.0
                if t > 3.0 and t_t is None and not hay_t:
                    t_t = t - 3.0
            t += 1 / 15.0
            n += 1
        chequear(t_g is not None and t_g <= 5.0 and t_t is not None and t_t <= 2.5,
                 "persona %s: terreno libre en %s s, grilla en %s s" % (nombre, t_t and round(t_t, 1), t_g and round(t_g, 1)))


# ------------------------------------------------------------------------------------------------ 3. omni
def metricas(r, meta):
    h = np.array(r["hist"])
    t, x, y, yaw = h.T
    v = np.hypot(np.diff(x), np.diff(y)) / np.diff(t)
    d = np.hypot(meta[0] - x, meta[1] - y)
    activo = (d[1:] > 0.7) & (t[1:] > 0.8)
    paradas, corrida = 0, 0
    for lento in (v < 0.12) & activo:
        corrida = corrida + 1 if lento else 0
        paradas += corrida == 6                     # 0.3 s seguidos casi quieto, sin haber llegado
    a = np.arctan2(meta[1] - y, meta[0] - x)
    giro = np.degrees(np.abs(np.arctan2(np.sin(yaw - a), np.cos(yaw - a))))[1:][activo].max()
    vx, vy = np.diff(x) / np.diff(t), np.diff(y) / np.diff(t)
    lado = np.abs(-np.sin(yaw[1:]) * vx + np.cos(yaw[1:]) * vy)[activo].max()
    return paradas, giro, lado


def prueba_omni():
    """Un obstaculo aparece tarde en el camino: con omni esquiva de costado sin frenar y sin girar el cuerpo."""
    print("== OMNI: esquivar sin frenar ni girar (omni:=false = como antes, para comparar)")
    cuarto = LZ.caja(-3, -3, 7, 3)
    esc = {"persona aparece a 1.0 m": dict(mundo=LZ.Mundo(cuarto, cajas=[(2.2, (3.0, 0.0, 0.4))]), meta=(5.5, 0)),
           "caja de 80 cm aparece a 1.2 m": dict(mundo=LZ.Mundo(cuarto, cajas=[(2.0, (3.0, 0.0, 0.8))]), meta=(5.5, 0)),
           "dos cajas en zigzag": dict(mundo=LZ.Mundo(cuarto + LZ.caja(1.5, -0.35, 1.9, 0.15) + LZ.caja(3.0, -0.1, 3.4, 0.4)),
                                       meta=(5.0, 0))}
    for nombre, kw in esc.items():
        antes = LZ.correr(nombre, inicio=(0, 0, 0), T=25.0, omni=False, **kw)
        r = LZ.correr(nombre, inicio=(0, 0, 0), T=25.0, omni=True, **kw)
        p0, g0, l0 = metricas(antes, kw["meta"])
        p, g, lado = metricas(r, kw["meta"])
        chequear(r["choque"] is None and r["llego"] and p == 0 and g < 15.0,
                 "%-30s omni: %s, paradas %d, gira el cuerpo %2.0f grados, de costado %.2f m/s (antes: gira %2.0f, de "
                 "costado %.2f)" % (nombre, "CHOCO" if r["choque"] else ("llego" if r["llego"] else "NO llego"), p, g, lado,
                                    g0, l0))


# ------------------------------------------------------------------------------------------------ 5. guardian
def prueba_guardian():
    """El freno mira la ESQUINA hacia donde va en diagonal; con omni usa la traslacion del pathFollower omni y gira al rumbo."""
    print("== guardian: freno en diagonal y eleccion omni / como antes")
    F = dict(largo=0.70, ancho=0.36, margen=0.12, margen_v=0.6)
    g = GL.Guardian(freno=F, omni=dict(k=1.5, giro_max=1.0, vigencia=0.35))
    g.obstaculos(0.0, [(0.45, 0.25)])                          # delante a la izquierda, fuera de las dos franjas
    chequear(g._frenar_cerca(0.0, 0.3, 0.3) == (0.3, 0.0), "algo en la esquina delantera izquierda: en diagonal hacia ahi no "
             "se desliza (sigue derecho: pasa al lado)")
    chequear(g._frenar_cerca(0.0, 0.3, -0.3) == (0.3, -0.3), "en diagonal hacia el otro lado no frena")
    chequear(g._frenar_cerca(0.0, 0.3, 0.0) == (0.3, 0.0), "derecho adelante (pasa al lado) no frena")
    # 01/11 (3) PUERTA JUSTA: entrando, el marco queda 5 cm delante y 3 cm al costado de la nariz; el pathFollower corrige con
    # un poco de vy hacia el. Antes: frenaba todo y el perro se quedaba quieto en la puerta. Ahora sigue derecho (pasa)
    g.obstaculos(0.0, [(0.40, 0.21), (0.45, 0.21), (0.40, -0.21), (0.45, -0.21)])
    chequear(g._frenar_cerca(0.0, 0.22, 0.04) == (0.22, 0.0), "entrando a una puerta justa (marco a 3 cm de cada lado), "
             "corrigiendo hacia el marco: sigue adelante sin deslizarse")
    g.obstaculos(0.0, [(0.40, 0.0)])
    vx, vy = g._frenar_cerca(0.0, 0.3, 0.2)
    chequear(vx == 0.0 and vy == 0.2, "pared adelante yendo en diagonal: frena el avance y se desliza de costado (como antes)")
    g = GL.Guardian(omni=dict(k=1.5, giro_max=1.0, vigencia=0.35))
    g.terreno(0.0)
    g.pose(0.0, 0.0, 0.0, 0.0)
    g.meta(0.0, 3.0, False)
    g.orden(0.0, 0.2, 0.0, 0.5)                                 # el pathFollower de siempre: avanza y gira
    g.orden_omni(0.0, 0.3, 0.3, 0.8)                            # el omni: en diagonal
    g.rumbo(0.0, 0.2)
    chequear(g._omni_activo(0.0) and abs(g._giro_rumbo() - 0.3) < 1e-9, "navegando con rumbo: omni (giro = 1.5 x error)")
    g.rumbo(0.1, float("nan"))
    chequear(not g._omni_activo(0.1), "sin rumbo (pasillo / parado): como antes")
    g.rumbo(0.2, 0.2)
    g.palanca(0.2)
    chequear(not g._omni_activo(0.3), "con el control: como antes")
    g.t_palanca = -1e9
    g.meta(0.4, 0.3, True)
    chequear(not g._omni_activo(0.4), "llego a la meta: como antes")


# ------------------------------------------------------------------------------------------------ 4. lazo completo
def lazo(paredes, inicio, metas, T=40.0, seed=0, omni=True):
    """L1 -> terreno -> grilla + MetasPropio -> planlocal -> 2 pathFollowers -> guardian -> perro. Todo real menos el
    pathFollower (port de CMU) y el perro (60 ms + 0.15 s)."""
    rng = np.random.default_rng(seed)
    segs = [(np.array(a, float), np.array(b, float)) for a, b in paredes]
    X, Y, YAW = inicio
    vel, cola, orden = np.zeros(3), [], np.zeros(3)
    pf = LZ.PathFollower()
    pfo = LZ.PathFollower()
    pfo.dirDiffThre = 1.4
    PLm.configurar_omni(omni, 1.4)
    g = GL.Guardian(vx_max=1.0, vy_max=0.6, wz_max=1.5, vigencia=0.25, periodo=0.02, odom_max=0.6, terreno_max=1.5,
                    lidar_max=0.5, giro_max=30.0, salto_vel=2.5, salto_giro=4.0, vueltas_rad=4.0, vueltas_s=8.0,
                    sensor_x=SX, suavizado=dict(acc_lin=0.8, dec_lin=1.5, acc_lat=0.6, dec_lat=1.2, acc_giro=2.0,
                                                dec_giro=3.0, tau_giro=0.15),
                    llegada=dict(frenar_desde=1.5, d_llegada=0.4, v_lejos=0.5, v_llegada=0.25, giro_llegada=0.5),
                    freno=dict(largo=0.70, ancho=0.36, margen=0.12, margen_v=0.6),
                    omni=dict(k=1.5, giro_max=1.0, vigencia=0.35) if omni else None)
    ter = Terreno(sensor_x=SX)
    grilla = GrillaPisos(salto=1.2, res=0.1, lado=60.0, altura=0.3, radio=0.19)
    mp = MetasPropio(grilla, adelante=1.2, llegada=0.5, llegada_lado=0.7, angulo_recto=35.0)
    pl = PlanLocal(holgura_min=0.05, sensor_x=SX)
    terreno = np.zeros((0, 4))
    pend, meta, way, ruta = list(metas), None, None, None
    hmin, choque, cruces, llego = 1e9, None, [], False
    for it in range(int(T / LZ.DT)):
        t = it * LZ.DT
        c, s = math.cos(YAW), math.sin(YAW)
        l1x, l1y = X + SX * c, Y + SX * s
        if it % 7 == 0:
            ter.agregar(t, escanear(l1x, l1y, YAW, paredes, rng), (l1x, l1y), pose=(l1x, l1y, L1_ALTO, YAW))
            terreno, _ = ter.calcular(t, l1x, l1y, L1_ALTO, YAW)
            g.terreno(t)
            g.lidar(t)
            g.pose(t, l1x, l1y, YAW)
            h = terreno[:, 3]
            dx, dy = terreno[:, 0] - X, terreno[:, 1] - Y
            k = (h > 0.25) & (h < 1.49) & (dx * dx + dy * dy < 1.44)
            g.obstaculos(t, np.c_[c * dx[k] + s * dy[k], -s * dx[k] + c * dy[k]])
        if it % 20 == 0:
            nube = terreno[terreno[:, 3] < 1.49]
            grilla.actualizar(nube, 0.0, t, vision=(l1x, l1y, L1_ALTO, YAW))
            if pend and t >= pend[0][0]:
                meta = pend.pop(0)[1]
                mp.nueva_meta((meta[0], meta[1], 0.0), t)
                t_meta = t
            if meta is not None:
                for _, w in mp.paso((X, Y, 0.0), t, YAW):
                    way = (w[0], w[1])
                ruta = mp.camino
                cr = cruza(ruta, paredes)
                if cr is not None and t - t_meta > 1.0:      # al poner la meta la grilla puede no conocer todo aun
                    cruces.append(cr)
                llego = mp.modo == "llego"
                g.meta(t, math.hypot(meta[0] - X, meta[1] - Y), llego)
        if it % 10 == 5 and way is not None:
            r = pl.calcular(l1x, l1y, YAW, obstaculos_de_terreno(terreno, X, Y), way[0], way[1],
                            None if not ruta or len(ruta) < 2 else np.asarray(ruta), v0=float(vel[0]), w0=float(vel[2]))
            g.set_holgura(r["holgura"], t)
            g.path(t)
            if omni:
                g.rumbo(t, r["rumbo"] if r["valido"] and "rumbo" in r else float("nan"))
            cam = r["camino"] if r["valido"] else np.zeros((1, 3))
            pf.nuevo_path(cam, (X, Y, YAW))
            pfo.nuevo_path(cam, (X, Y, YAW))
        cmd = pf.paso((X, Y, YAW))
        if cmd is not None:
            g.orden(t, cmd[0], cmd[1], cmd[2], edad_odom=0.0)
        co = pfo.paso((X, Y, YAW))
        if co is not None and omni:
            g.orden_omni(t, co[0], co[1], co[2])
        if it % 2 == 0:
            for api, par in g.paso(t):
                if api == GL.API_MOVE:
                    orden = np.array([par["x"], par["y"], par["z"]])
                elif api == GL.API_STOPMOVE:
                    orden = np.zeros(3)
            g.avisos = []
        cola.append(orden.copy())
        o = cola.pop(0) if len(cola) > 6 else np.zeros(3)
        vel += (o - vel) * (LZ.DT / 0.15)
        X += (c * vel[0] - s * vel[1]) * LZ.DT
        Y += (s * vel[0] + c * vel[1]) * LZ.DT
        YAW += vel[2] * LZ.DT
        if it % 5 == 0:
            d = LZ.dist_cuerpo_pared(X, Y, YAW, segs)
            hmin = min(hmin, d)
            if d < 0 and choque is None:
                choque = (round(t, 1), (round(X, 2), round(Y, 2)))
    PLm.configurar_omni(False)
    return dict(choque=choque, hmin=hmin, cruces=cruces, llego=llego, dist=math.hypot(meta[0] - X, meta[1] - Y))


def prueba_lazo():
    print("== lazo completo: se queda pegado a una pared y despues la meta esta DEL OTRO LADO (puerta a 1.6-2.4 m)")
    paredes = caja(-3, -3, 5, 3) + [((1.0, -3), (1.0, 1.6)), ((1.0, 2.4), (1.0, 3))]
    for nombre, segunda in (("meta detras", (2.5, 0.0)), ("meta detras en diagonal", (2.5, -1.0))):
        for seed in (0, 1):
            r = lazo(paredes, (-1.5, 0.0, 0.0), [(0.0, (0.95, 0.0)), (10.0, segunda)], seed=seed)
            chequear(r["choque"] is None and not r["cruces"] and r["llego"],
                     "%-24s s%d: %s, ruta cruzo paredes %d veces, %s (holgura min %.3f m)" % (
                         nombre, seed, "CHOCO %s" % (r["choque"],) if r["choque"] else "sin choque", len(r["cruces"]),
                         "llego" if r["llego"] else "NO llego (a %.1f m)" % r["dist"], r["hmin"]))


if __name__ == "__main__":
    que = sys.argv[1:] or ["paredes", "persona", "guardian", "omni", "lazo"]
    for nombre in que:
        globals()["prueba_" + nombre]()
    print("OK paredes y omni" if not FALLAS else "FALLAN %d" % len(FALLAS))
    sys.exit(1 if FALLAS else 0)
