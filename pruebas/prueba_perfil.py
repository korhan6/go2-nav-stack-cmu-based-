"""18/11 PERFIL DE VELOCIDAD (go2_v2/perfil.py), sin ROS (~3-4 min):
  1. logica pura: sube de a poco, frena llegando / ante algo / en curva / pasillo / escalon, esquivando = v_esquiva;
  2. el guardian: con tope fresco va hasta perfil_vmax; viejo / NaN / manejando a mano / escalera = vx_max de siempre;
  3. LAZO CERRADO (prueba_planlocal_lazo.py, mismo pathFollower de CMU portado, guardian real, dir_esquivar 1.2,
     giro 35 grados/s, omni como el launch): con y sin perfil, que llegue antes, sin chocar ni pasarse de la meta.

    python3 pruebas/prueba_perfil.py           (todo)
    python3 pruebas/prueba_perfil.py --rapido  (sin el lazo cerrado)
"""
import math
import os
import sys
import time

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "..", "ros_ws", "src", "go2_v2"))
sys.path.insert(0, AQUI)
from go2_v2 import guardian_logica as GL           # noqa: E402
from go2_v2 import perfil as PF                    # noqa: E402

FALLAS = []


def chequear(ok, texto):
    print("%s %s" % ("ok " if ok else "MAL", texto))
    if not ok:
        FALLAS.append(texto)


def logica():
    p = PF.Perfil()
    # arranca en v_base y sube de a poco (0.25 m/s2): a 0.8 en ~2.2 s, no de golpe
    vs = [p.calcular(0.1 * i, True, "normal", d_meta=20.0, d_libre=3.0)[0] for i in range(40)]
    chequear(abs(vs[0] - 0.4) < 0.03, "arranca en v_base (%.2f)" % vs[0])
    dif = np.diff(vs)
    chequear(dif.max() <= 0.025 + 1e-9, "sube de a poco (max %.3f m/s por ciclo de 0.1 s)" % dif.max())
    chequear(abs(vs[-1] - 0.8) < 1e-6, "en recta libre y lejos llega a vel_max (%.2f)" % vs[-1])
    # llegando: por la distancia, sin frenazo
    lleg = []
    for d in (0.4, 1.0, 1.5, 2.0, 3.0, 5.0):
        q = PF.Perfil(); q.v = 0.8
        lleg.append(q.calcular(0, True, "normal", d_meta=d, d_libre=3.0)[0])
    p2 = PF.Perfil()
    chequear(all(a <= b + 1e-9 for a, b in zip(lleg, lleg[1:])), "llegando: el tope crece con la distancia %s"
             % ["%.2f" % v for v in lleg])
    p2.v = 0.8
    v, m = p2.calcular(0, True, "normal", d_meta=1.0, d_libre=3.0)
    chequear(v < 0.5 and m == "llegando", "a 1 m de la meta va a %.2f (%s)" % (v, m))
    # algo adelante
    p3 = PF.Perfil(); p3.v = 0.8
    v, m = p3.calcular(0, True, "normal", d_meta=20.0, d_libre=0.6)
    chequear(v < 0.7 and m == "algo_adelante", "algo a 0.6 m adelante: %.2f (%s)" % (v, m))
    # rapido: 2.5 m/s solo con >= 4.3 m libres y vistos
    q = PF.Perfil(vel_max=2.5); q.v = 2.5
    v1, _ = q.calcular(0, True, "normal", d_meta=50.0, d_libre=6.0)
    q.v = 2.5
    v2, m2 = q.calcular(0, True, "normal", d_meta=50.0, d_libre=2.0)
    chequear(abs(v1 - 2.5) < 1e-6 and v2 < 1.7 and m2 == "algo_adelante",
             "vel_max 2.5: con 6 m libres 2.5; con 2 m, %.2f (%s)" % (v2, m2))
    ter = np.array([[x, 0.0, 0.0, 0.0] for x in np.arange(0.4, 3.0, 0.05)] +
                   [[x, 0.1, 0.0, 0.0] for x in np.arange(0.4, 3.0, 0.05)])
    vis = PF.visto_adelante(ter, 0.0, 0.0, 0.0, 0.215, 0.35, alcance=6.0)
    ter2 = np.vstack([ter, [[1.5, 0.0, 0.0, 1.5]]])
    vis2 = PF.visto_adelante(ter2, 0.0, 0.0, 0.0, 0.215, 0.35, alcance=6.0)
    chequear(2.2 <= vis <= 2.75 and 0.85 <= vis2 <= 1.2,
             "visto adelante: hasta donde hay piso medido (%.1f m); un 'sin datos' lo corta (%.1f m)" % (vis, vis2))
    g = GL.Guardian(vx_max=0.4, perfil_vmax=2.5, freno=dict(largo=0.7, ancho=0.33, margen=0.12, margen_v=0.6),
                    suavizado=dict(acc_lin=0.8, dec_lin=1.5, acc_lat=0.6, dec_lat=1.2, acc_giro=2, dec_giro=3, tau_giro=0.15))
    chequear(abs(g._dist_frenado(1.0, 0.6) - 0.6) < 1e-9 and abs(g._dist_frenado(2.5, 0.6) - 2.458) < 0.01
             and 2.9 < g.radio_freno() < 3.1,
             "freno: 0.60 m a 1 m/s (como antes), %.2f m a 2.5 m/s; mira hasta %.2f m" % (
                 g._dist_frenado(2.5, 0.6), g.radio_freno()))
    # modos
    for modo, giro, esperado in (("pasillo", 0, 0.4), ("angosto", 0, 0.4), ("cerca", 0, 0.4), ("omni", 40, 0.6),
                                 ("omni", 5, 0.8), ("normal", 60, 0.4)):
        q = PF.Perfil(); q.v = 0.8
        v, m = q.calcular(0, True, modo, d_meta=20.0, d_libre=3.0, giro=giro)
        chequear(abs(v - esperado) < 1e-6, "modo %s desvio %d: %.2f (%s)" % (modo, giro, v, m))
    q = PF.Perfil(); q.v = 0.8
    v, m = q.calcular(0, True, "normal", d_meta=20.0, d_libre=3.0, curv=2.4)
    chequear(abs(v - 0.4) < 1e-6 and m == "curva", "curva cerrada (radio 0.42 m): %.2f (%s)" % (v, m))
    q = PF.Perfil(); q.v = 0.8
    v, m = q.calcular(0, True, "normal", d_meta=20.0, d_libre=3.0, escalon=2.0)
    chequear(abs(v - 0.4) < 1e-6 and m == "escalon", "escalon a 2 m: %.2f (%s)" % (v, m))
    v, m = q.calcular(0.1, False)
    chequear(abs(v - 0.4) < 1e-6, "sin camino: vuelve a v_base (y sube de nuevo desde ahi)")
    # 19/11: el escalon solo cuenta adelante, hacia donde va
    ter = np.array([[0.0, 1.5, 0.0, 1.4], [-1.5, 0.0, 0.0, 1.3]], float)     # al costado y atras
    chequear(PF.escalon_cerca(ter, 0, 0, 2.5, ang=0.0) is None and PF.escalon_cerca(ter, 0, 0, 2.5) is not None,
             "escalon al costado / atras: no cuenta (sin direccion, como antes, si)")
    ter = np.array([[2.0, 0.3, 0.0, 1.3]], float)
    chequear(abs(PF.escalon_cerca(ter, 0, 0, 2.5, ang=0.0) - math.hypot(2.0, 0.3)) < 1e-9 and
             PF.escalon_cerca(ter, 0, 0, 2.5, ang=math.pi) is None, "escalon adelante: cuenta; yendo para el otro lado no")
    # ayudantes
    ruta = np.array([[0, 0], [4, 0], [4, 3]], float)
    chequear(abs(PF.largo_restante(ruta, np.array([1.0, 0.2])) - 6.2) < 1e-6, "largo restante por la ruta (6.2 m)")
    obs = np.array([[2.0, 0.1], [1.0, 1.0]])
    chequear(abs(PF.libre_adelante(obs, 0, 0, 0.0, 0.215, 0.35) - 1.65) < 1e-6, "libre adelante (1.65 m)")
    ter = np.array([[3, 0, 0, 1.3], [1, 0, 0, 0.5]], float)
    chequear(PF.escalon_cerca(ter, 0, 0, 2.5) is None and abs(PF.escalon_cerca(ter, 0.8, 0, 2.5) - 2.2) < 1e-6,
             "escalon cerca: solo los codigos 1.3 / 1.4 y dentro de d_escalon")


def guardian():
    def g_nuevo():
        g = GL.Guardian(vx_max=0.4, vy_max=0.4, perfil_vmax=0.8, suavizado=None, llegada=None, freno=None,
                        odom_max=0.6, terreno_max=5.0)
        return g

    def mandar(g, t, vx, vy=0.0):
        g.terreno(t)
        g.orden(t, vx, vy, 0.0)
        mv = [p for a, p in g.paso(t) if a == GL.API_MOVE]
        return mv[-1] if mv else None

    g = g_nuevo()
    m = mandar(g, 10.0, 0.8)
    chequear(abs(m["x"] - 0.4) < 1e-6, "sin tope del perfil: vx_max de siempre (%.2f)" % m["x"])
    g.set_v_tope(10.0, 0.7)
    m = mandar(g, 10.05, 0.8)
    chequear(abs(m["x"] - 0.7) < 1e-6, "con tope fresco 0.7: %.2f" % m["x"])
    g.set_v_tope(10.1, 1.5)
    m = mandar(g, 10.12, 1.2)
    chequear(abs(m["x"] - 0.8) < 1e-6, "nunca mas que perfil_vmax (%.2f)" % m["x"])
    g.set_v_tope(10.2, 0.7)
    m = mandar(g, 10.2, 0.8, 0.4)
    chequear(abs(math.hypot(m["x"], m["y"]) - 0.7) < 1e-3 and abs(m["x"] - 2 * m["y"]) < 1e-3,
             "diagonal: escala vx y vy juntos al tope, misma direccion (%.3f, %.3f)" % (m["x"], m["y"]))
    m = mandar(g, 10.25, 0.5, 0.5)
    chequear(abs(m["y"] - 0.4) < 1e-6 and abs(m["x"] - m["y"]) < 1e-6,
             "de costado sigue el vy_max de siempre (0.4): (%.2f, %.2f)" % (m["x"], m["y"]))
    m = mandar(g, 10.9, 0.8)
    chequear(abs(m["x"] - 0.4) < 1e-6, "tope viejo (> 0.5 s): vx_max de siempre (%.2f)" % m["x"])
    g.set_v_tope(11.0, float("nan"))
    m = mandar(g, 11.0, 0.8)
    chequear(abs(m["x"] - 0.4) < 1e-6, "tope NaN: vx_max de siempre")
    g.set_v_tope(12.0, 0.8)
    g.palanca(12.0)
    m = mandar(g, 12.5, 0.8)
    chequear(abs(m["x"] - 0.4) < 1e-6, "moviendo el control: vx_max de siempre")
    g = g_nuevo()
    g.set_v_tope(20.0, 0.8)
    g.terreno(20.0)
    g.orden_escalera(20.0, 0.8, 0.0, 0.0)
    mv = [p for a, p in g.paso(20.0) if a == GL.API_MOVE]
    chequear(mv and abs(mv[-1]["x"] - 0.4) < 1e-6, "escalera: vx_max de siempre")
    g = GL.Guardian(vx_max=0.4, vy_max=0.4, perfil_vmax=0.0, suavizado=None, llegada=None, freno=None,
                    odom_max=0.6, terreno_max=5.0)
    g.set_v_tope(30.0, 0.8)
    m = mandar(g, 30.0, 0.8)
    chequear(abs(m["x"] - 0.4) < 1e-6, "perfil:=false (perfil_vmax 0): como antes")


def nodos():
    """go2_planlocal con perfil:=true publica /go2/v_tope (sube de a poco en abierto, NaN sin meta) y go2_guardian lo toma
    (con el ROS de mentira de prueba_nodos_sin_ros.py)."""
    import json
    import prueba_nodos_sin_ros as NR
    from go2_v2 import planlocal_nodo as PN
    from go2_v2 import guardian as G
    orig = NR.Node.declare_parameter

    def declarar(self, k, v, *d):
        over = {"perfil": True, "vel_max": 0.8, "vel_base": 0.4, "maxSpeed": 0.8}
        r = orig(self, k, v, *d)
        return types.SimpleNamespace(value=over[k]) if self.nombre == "go2_planlocal" and k in over else r
    import types
    NR.Node.declare_parameter = declarar
    try:
        PN.time.monotonic = NR.mono
        NR.Mono.t = 900.0
        n = PN.NodoPlanLocal()
        ciclo = n.timers[0][1]
        m = NR.Msg()
        m.pose.pose.position.x, m.pose.pose.position.y = 0.3, 0.0
        m.pose.pose.orientation.x = m.pose.pose.orientation.y = m.pose.pose.orientation.z = 0.0
        m.pose.pose.orientation.w = 1.0
        n.subs["/state_estimation"](m)
        import array
        pts = np.array([[x, y, 0.0, 0.01] for x in np.arange(-1, 3, 0.2) for y in np.arange(-1, 1, 0.2)], np.float32)
        t = NR.Msg()
        t.width, t.height, t.point_step = len(pts), 1, 16
        t.fields = [NR.Msg(name=k, offset=o) for k, o in zip(("x", "y", "z", "intensity"), (0, 4, 8, 12))]
        b = array.array("B"); b.frombytes(pts.tobytes()); t.data = b
        n.subs["/terrain_map_go2"](t)
        ciclo()
        vt = n.pubs["/go2/v_tope"].salida
        chequear(len(vt) == 1 and math.isnan(vt[-1].data), "nodo: sin meta publica NaN en /go2/v_tope")
        w = NR.Msg(); w.point.x, w.point.y = 9.0, 0.0
        n.subs["/way_point"](w)
        vals = []
        for i in range(25):
            NR.Mono.t += 0.1
            n.subs["/state_estimation"](m)
            n.subs["/terrain_map_go2"](t)
            ciclo()
            vals.append(vt[-1].data)
        est = json.loads(n.pubs["/go2/planlocal_estado"].salida[-1].data)
        chequear(abs(vals[0] - 0.425) < 0.01 and vals[-1] > 0.79 and min(np.diff(vals)) >= -1e-9 and "v_tope" in est,
                 "nodo: con meta lejos el tope sube de a poco (%.2f -> %.2f, %s)" % (vals[0], vals[-1], est.get("v_motivo")))
        G.time.monotonic = NR.mono
        NR.Node.declare_parameter = orig
        orig2 = NR.Node.declare_parameter

        def declarar_g(self, k, v, *d):
            r = orig2(self, k, v, *d)
            if k == "perfil_vmax":
                return types.SimpleNamespace(value=0.8)
            if k == "vx_max":
                return types.SimpleNamespace(value=0.4)
            return r
        NR.Node.declare_parameter = declarar_g
        g = G.NodoGuardian()
        f = NR.Msg(); f.data = 0.7
        g.subs["/go2/v_tope"](f)
        chequear(g.g.v_tope == 0.7 and g.g.perfil_vmax == 0.8, "nodo: el guardian toma /go2/v_tope (0.7) y perfil_vmax 0.8")
    finally:
        NR.Node.declare_parameter = orig


def lazo():
    import prueba_planlocal_lazo as LZ
    comun = dict(omni=True, dir_esquivar=1.2, giro_max=35.0)
    perfil = dict(vel_max=0.8, v_base=0.4, v_esquiva=0.6, giro_max=math.radians(35.0))
    largo = LZ.caja(-2, -3, 12, 3)
    escenas = [
        ("A recta libre 9 m", dict(mundo=LZ.Mundo(largo), inicio=(0, 0, 0), meta=(9, 0), ruta=[(0, 0), (9, 0)])),
        ("B meta a 2 m (corta: no tiene que correr)", dict(mundo=LZ.Mundo(largo), inicio=(0, 0, 0), meta=(2, 0))),
        ("C pasillo 80 cm x 6 m", dict(mundo=LZ.Mundo(largo + [((1, 0.4), (7, 0.4)), ((1, -0.4), (7, -0.4))]),
                                       inicio=(0, 0, 0), meta=(9, 0), ruta=[(0, 0), (9, 0)])),
        ("D persona aparece a ~2 m yendo rapido", dict(
            mundo=LZ.Mundo(largo, cajas=[(4.0, (4.6, 0.0, 0.45))]), inicio=(0, 0, 0), meta=(9, 0),
            ruta=[(0, 0), (9, 0)])),
        ("E escalon (bajada) despues de la meta", dict(
            mundo=LZ.Mundo(largo), inicio=(0, 0, 0), meta=(6.5, 0), ruta=[(0, 0), (6.5, 0)],
            codigos=[(8.0, y, 1.3) for y in np.arange(-1.5, 1.6, 0.05)])),
        ("F pared al final del pasillo, meta 0.5 m antes", dict(
            mundo=LZ.Mundo(largo + [((9.0, -3), (9.0, 3))]), inicio=(0, 0, 0), meta=(8.5, 0), ruta=[(0, 0), (8.5, 0)])),
    ]
    rapido = dict(vel_max=2.5, v_base=0.4, v_esquiva=0.6, giro_max=math.radians(35.0))
    muy_largo = LZ.caja(-2, -3, 22, 3)
    escenas += [
        ("G RAPIDO recta libre 18 m (vel_max 2.5)", dict(mundo=LZ.Mundo(muy_largo), inicio=(0, 0, 0), meta=(18, 0),
                                                        ruta=[(0, 0), (18, 0)], _perfil=rapido)),
        ("H RAPIDO persona aparece adelante yendo rapido", dict(
            mundo=LZ.Mundo(muy_largo, cajas=[(5.5, (11.0, 0.0, 0.45))]), inicio=(0, 0, 0), meta=(18, 0),
            ruta=[(0, 0), (18, 0)], _perfil=rapido)),
        ("I RAPIDO pared al final, el L1 ve el piso solo 2.5 m", dict(
            mundo=LZ.Mundo(muy_largo + [((15.0, -3), (15.0, 3))]), inicio=(0, 0, 0), meta=(14.5, 0),
            ruta=[(0, 0), (14.5, 0)], _perfil=rapido, piso_visto=2.5)),
    ]
    solo = [a for a in sys.argv[1:] if len(a) == 1]
    for nombre, kw in escenas:
        if solo and nombre[0] not in solo:
            continue
        t0 = time.time()
        res = {}
        for con in (False, True):
            # sin perfil = como hoy: 0.4 m/s (launch maxSpeed y guardian.yaml vx_max / vy_max)
            kw1 = dict(kw)
            pf_esc = kw1.pop("_perfil", perfil)
            extra = dict(perfil=pf_esc) if con else dict(velocidad=0.4, vx_tope=0.4)
            r = LZ.correr(nombre, T=45.0, **dict(comun, **dict(kw1, **extra)))
            res[con] = r
        a, b = res[False], res[True]
        llega_b = b["dist_final"] < 0.6 and b["quieto"]
        ok = b["choque"] is None and llega_b and b["se_paso"] <= max(0.15, a["se_paso"] + 0.05)
        motivos = {}
        for _, _, mt in b["topes"]:
            motivos[mt] = motivos.get(mt, 0) + 1
        print("    sin perfil: llega en %s s, max %.2f m/s, holgura %.3f | con perfil: llega en %s s, max %.2f m/s, "
              "holgura %.3f, se paso %.2f m  (%.0f s)" % (
                  None if a["t_llego"] is None else round(a["t_llego"], 1), a["vmax_real"], a["holgura_min"],
                  None if b["t_llego"] is None else round(b["t_llego"], 1), b["vmax_real"], b["holgura_min"],
                  b["se_paso"], time.time() - t0))
        print("    motivos del tope: %s" % ", ".join("%s %d" % kv for kv in sorted(motivos.items(), key=lambda z: -z[1])))
        if nombre[0] == "A":
            ok = ok and b["t_llego"] is not None and a["t_llego"] is not None and b["t_llego"] < a["t_llego"] - 4.0 \
                and b["vmax_real"] > 0.7
        if nombre[0] == "B":
            ok = ok and b["vmax_real"] < 0.7
        if nombre[0] == "C":
            ok = ok and b["holgura_min"] >= a["holgura_min"] - 0.02
        if nombre[0] == "E":
            cerca = [v for (tt, v, mt) in b["topes"] if mt != "sin_camino" and np.isfinite(v)]
            # con el escalon a la vista (4 m del L1 = desde x ~3.7) nunca mas de v_base
            vista = [v for (tt, v, mt), h in zip(b["topes"], [None] * len(b["topes"])) if mt == "escalon"]
            ok = ok and len(vista) > 5 and max(vista) <= 0.4 + 1e-6
        if nombre[0] == "G":
            ok = ok and b["vmax_real"] > 2.0
        if nombre[0] == "I":
            ok = ok and b["vmax_real"] < 1.9          # sin ver lejos no puede correr (2.4 m vistos -> ~1.8)
        if not ok:
            for e in b["eventos"][:12]:
                print("       ", e)
        chequear(ok, "lazo: " + nombre)


if __name__ == "__main__":
    logica()
    guardian()
    nodos()
    if "--rapido" not in sys.argv:
        lazo()
    print("OK perfil" if not FALLAS else "FALLAN %d: %s" % (len(FALLAS), FALLAS))
    sys.exit(1 if FALLAS else 0)
