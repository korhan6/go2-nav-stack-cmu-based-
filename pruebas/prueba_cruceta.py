"""19/11 noche: con el MAPA FIJO la cruceta del PS4 cambia la velocidad maxima en vivo (go2_guardian -> /go2/vel_max ->
go2_planlocal). Sin mapa fijo no cambia.   python3 pruebas/prueba_cruceta.py"""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prueba_nodos_sin_ros as NR                     # noqa: E402
from go2_v2 import guardian as G                      # noqa: E402
from go2_v2 import planlocal_nodo as PN               # noqa: E402

FALLAS = []


def chequear(ok, txt):
    print("%s %s" % ("ok " if ok else "MAL", txt))
    if not ok:
        FALLAS.append(txt)


def joy(eje7):
    m = NR.Msg()
    m.header.frame_id = "joy"
    m.axes = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, float(eje7)]
    m.buttons = [0] * 13
    return m


def nodo_guardian(params):
    orig = NR.Node.declare_parameter

    def declarar(self, k, v, *d):
        r = orig(self, k, v, *d)
        return types.SimpleNamespace(value=params[k]) if k in params else r
    NR.Node.declare_parameter = declarar
    try:
        G.time.monotonic = NR.mono
        return G.NodoGuardian()
    finally:
        NR.Node.declare_parameter = orig


# con mapa fijo
g = nodo_guardian({"cruceta_vel": True, "perfil_vmax": 0.8, "vx_max": 0.4})
pub = g.pubs["/go2/vel_max"].salida
for e in (1, 0, 1, 0, 1, 1, 1, 0):                   # arriba 3 veces (las repetidas sin soltar no cuentan)
    g.subs["/joy"](joy(e))
chequear(abs(g.g.perfil_vmax - 1.55) < 1e-6, "arriba x3: 0.8 -> %.2f m/s" % g.g.perfil_vmax)
chequear(pub and abs(pub[-1].data - 1.55) < 1e-6, "publica /go2/vel_max %.2f" % (pub[-1].data if pub else -1))
chequear(g.g.salto_vel >= 1.5 * 1.55 - 1e-6, "el detector de saltos sube con la velocidad (%.2f)" % g.g.salto_vel)
for _ in range(10):
    g.subs["/joy"](joy(1))
    g.subs["/joy"](joy(0))
chequear(abs(g.g.perfil_vmax - 2.5) < 1e-6, "no pasa de 2.5 (%.2f)" % g.g.perfil_vmax)
for _ in range(20):
    g.subs["/joy"](joy(-1))
    g.subs["/joy"](joy(0))
chequear(abs(g.g.perfil_vmax - 0.4) < 1e-6, "abajo: no baja de 0.4 (%.2f)" % g.g.perfil_vmax)
estado = [cb for p, cb in g.timers if abs(p - 0.5) < 1e-9]
# sin mapa fijo
g2 = nodo_guardian({"cruceta_vel": False, "perfil_vmax": 0.8, "vx_max": 0.4})
g2.subs["/joy"](joy(1))
chequear(abs(g2.g.perfil_vmax - 0.8) < 1e-6, "sin mapa fijo la cruceta no cambia nada (%.2f)" % g2.g.perfil_vmax)
chequear(any("MAPA FIJO" in t for _, t in g2.get_logger().lineas), "y avisa por que")
# planlocal toma la nueva (hasta su maxSpeed)
orig = NR.Node.declare_parameter


def declarar(self, k, v, *d):
    over = {"perfil": True, "vel_max": 0.8, "maxSpeed": 2.5}
    r = orig(self, k, v, *d)
    return types.SimpleNamespace(value=over[k]) if k in over else r


NR.Node.declare_parameter = declarar
PN.time.monotonic = NR.mono
p = PN.NodoPlanLocal()
p.subs["/go2/vel_max"](NR.Msg(data=1.8))
chequear(abs(p.perfil.vel_max - 1.8) < 1e-6, "go2_planlocal toma 1.8 m/s")
p.subs["/go2/vel_max"](NR.Msg(data=3.0))
chequear(abs(p.perfil.vel_max - 2.5) < 1e-6, "y nunca mas que su maxSpeed (2.5): %.2f" % p.perfil.vel_max)
print("OK cruceta" if not FALLAS else "FALLAN %d" % len(FALLAS))
os._exit(1 if FALLAS else 0)
