"""19/11 go2_brazo con un ROS de mentira (sin brazo ni camara: conexion fake, camara falsa, detector OpenCV): que el
nodo arranque, procese ordenes / botones / escaleras / pose, mueva el brazo simulado, publique estado, imagen y
marcadores, y se pliegue al cerrar.

    python3 pruebas/prueba_brazo_nodo.py
"""
import faulthandler; faulthandler.dump_traceback_later(180, exit=True)  # si algo se traba, dice donde
import json
import os
import sys
import time
import types

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import prueba_nodos_sin_ros as NR                     # noqa: E402  (instala el ROS de mentira)

for nombre in ("visualization_msgs", "visualization_msgs.msg"):
    sys.modules[nombre] = types.ModuleType(nombre)
vm = sys.modules["visualization_msgs.msg"]
vm.MarkerArray = NR.tipo("MarkerArray")


class Marker(NR.Msg):
    ADD, LINE_STRIP, SPHERE_LIST, LINE_LIST, ARROW, TEXT_VIEW_FACING = 0, 4, 7, 5, 0, 9


vm.Marker = Marker
for t in ("Image", "CompressedImage"):
    setattr(sys.modules["sensor_msgs.msg"], t, NR.tipo(t))
sys.modules["geometry_msgs.msg"].Point = NR.tipo("Point")
sys.modules["std_msgs.msg"].ColorRGBA = NR.tipo("ColorRGBA")
sys.modules["tf2_ros"] = None                        # sin TF: la pose sale de /state_estimation

from go2_v2 import brazo_cine as BC                  # noqa: E402
from go2_v2 import brazo_nodo as BN                  # noqa: E402

FALLAS = []


def chequear(ok, texto):
    print("%s %s" % ("ok " if ok else "MAL", texto))
    if not ok:
        FALLAS.append(texto)


orig = NR.Node.declare_parameter


def declarar(self, k, v, *d):
    over = {"conexion": "fake", "camara": "falsa", "detector": "opencv", "modo_inicial": "vigia"}
    r = orig(self, k, v, *d)
    return types.SimpleNamespace(value=over[k]) if k in over else r


NR.Node.declare_parameter = declarar
Nodo = BN._clase()
n = Nodo()
time.sleep(0.5)


def odom(x, y, yaw):
    m = NR.Msg()
    m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z = x, y, 0.0
    m.pose.pose.orientation.x = m.pose.pose.orientation.y = 0.0
    m.pose.pose.orientation.z, m.pose.pose.orientation.w = np.sin(yaw / 2), np.cos(yaw / 2)
    return m


def correr(seg, x=0.0, y=0.0, vx=0.0):
    t0 = time.time()
    while time.time() - t0 < seg:
        dt = time.time() - t0
        n.cb_odom(odom(x + vx * dt, y, 0.0))
        n.ciclo()
        time.sleep(1.0 / 15.0)


correr(2.5)
chequear(n.br.modo == "vigia", "arranca en vigia (%s)" % n.br.modo)
q = np.array(n.arm.last_deg)
chequear(BC.seguro(q), "el brazo simulado se movio a una pose segura (%s)" % np.round(q))
# R3: seguir persona
j = NR.Msg()
j.buttons = [0] * 13
j.buttons[12] = 1
n.cb_joy(j)
j2 = NR.Msg()
j2.buttons = [0] * 13
n.cb_joy(j2)
correr(1.0)
chequear(n.br.modo == "persona", "R3 -> seguir persona (%s; %s)" % (n.br.modo, n.br.texto))
# el perro arranca a correr: se pliega
correr(1.5, vx=1.2)
chequear(n.br.modo == "plegado" and n.br.riesgo is not None, "perro a 1.2 m/s -> plegado (%s)" % n.br.riesgo)
correr(2.5)
chequear(n.br.modo == "persona", "frena -> vuelve a seguir persona (%s)" % n.br.modo)
# 19/11 etapa temprana: vigia quieto y se engancha solo a una persona (deteccion inyectada: 3 cuadros)
n.cb_orden(NR.Msg(data="vigia"))
correr(2.0)
q0 = np.array(n.arm.last_deg)
correr(2.0)
chequear(np.abs(np.array(n.arm.last_deg) - q0).max() < 1.0, "vigia quieto: el brazo no barre")
from go2_v2 import brazo_vision as BV  # noqa: E402
for k in range(4):
    t = time.monotonic()
    with n.lock:
        n.dets = (t, [BV.Det("cara", 0.6, 290, 200, 350, 270)], 5.0)
        n.det_img_q = np.array(n.arm.last_deg, float)
    n.ciclo()
    time.sleep(0.07)
chequear(n.br.modo_pedido == "persona" and n.br.auto, "ve una cara 3 cuadros -> se engancha (%s)" % n.br.texto)
correr(4.0)
chequear(n.br.modo_pedido == "vigia", "sin verla 3 s -> vuelve a vigia (%s)" % n.br.texto)
n.br.quieto = False            # lo de abajo prueba asomarse solo (vigia completo)
# una caida adelante con el perro quieto: se asoma
e = NR.Msg()
e.data = json.dumps({"tipo": "bajada", "caida": True, "dist": 0.9, "yaw": 0.0, "ancho": 1.0, "borde": [1.0, 0.0],
                     "piso": -0.36})
n.cb_orden(NR.Msg(data="vigia"))
t0 = time.time()
fases = set()
while time.time() - t0 < 12.0:
    n.cb_escalera(e)
    n.cb_odom(odom(0.0, 0.0, 0.0))
    n.ciclo()
    if n.br.as_ is not None:
        fases.add(n.br.as_["fase"])
    if n.pub_baj.salida:
        break
    time.sleep(1.0 / 15.0)
r = json.loads(n.pub_baj.salida[-1].data) if n.pub_baj.salida else None
chequear(r is not None and {"ir", "mover"} <= fases,
         "caida adelante, perro quieto -> se asoma y da un veredicto (fases %s, %s: %s)" % (
             sorted(fases), None if r is None else r["veredicto"], None if r is None else r["motivo"]))
# salidas
n.publicar_estado()
n.publicar_imagen()
est = json.loads(n.pub_est.salida[-1].data)
chequear("modo" in est and est["conexion"] == "fake", "estado: %s" % {k: est[k] for k in ("modo", "texto", "detector")})
chequear(len(n.pub_img.salida) > 0 and len(n.pub_imgc.salida) > 0, "publica la imagen (cruda y jpeg)")
chequear(len(n.pub_mk.salida) > 0 and len(n.pub_mk.salida[-1].markers) >= 4, "marcadores del brazo en RViz")
# orden desconocida y calibrar sin imagen util (camara falsa: ruido)
n.cb_orden(NR.Msg(data="bailar"))
n.cerrar()
q = np.array(n.arm.last_deg)
chequear(np.abs(q - BC.POSES["plegado"]).max() < 3.5, "al cerrar se pliega (%s)" % np.round(q))
print("OK brazo nodo" if not FALLAS else "FALLAN %d: %s" % (len(FALLAS), FALLAS))
os._exit(1 if FALLAS else 0)
