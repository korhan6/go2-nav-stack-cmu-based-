"""El nodo go2_metas entero con un ROS simulado: python3 pruebas/prueba_nodo_metas.py"""
import sys, os, types, json, tempfile, array
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, W+"/pruebas"); sys.argv=["x"]
import prueba_nodos_sin_ros as F          # instala el ROS falso
import numpy as np
class _Path(F.Msg):
    def __init__(self, **kw):
        super().__init__(**kw); self.poses = []
sys.modules["nav_msgs.msg"].Path = _Path
for mod, tipos in (("nav_msgs.msg", ("OccupancyGrid",)), ("geometry_msgs.msg", ("PoseStamped",)), ("std_msgs.msg", ("Empty",))):
    for t in tipos: setattr(sys.modules[mod], t, F.tipo(t))
ser = types.ModuleType("rclpy.serialization"); ser.deserialize_message = lambda m, t: m; sys.modules["rclpy.serialization"] = ser
cap = {}
sys.modules["rclpy"].spin = lambda n: (cap.__setitem__("n", n), (_ for _ in ()).throw(KeyboardInterrupt()))
from go2_v2 import metas as M
d = tempfile.mkdtemp()
# guardar primero un mapa para probar la carga
from go2_v2.ruta import Grilla
g = Grilla(res=0.1, lado=60.0); g.c[g.celda(5, 5)] = 1; g.guardar(os.path.join(d, "grilla_ultima.npz"))
orig_init = F.Node.__init__
def init(self, nombre):
    orig_init(self, nombre); self.params = {"carpeta": d, "cargar_mapa": "ultimo", "carpeta_rutas": os.path.join(d, "rutas")}
F.Node.__init__ = init
# 31/10 noche: la huella ('go2v2 calibrar-ancho') pone el radio de la ruta: min(medio + 2 cm, (puerta - 10 cm) / 2)
from go2_v2 import huella as HU
HU.RUTA = os.path.join(d, "huella.yaml")
HU.guardar({"medio_ancho": 0.18, "frente": 0.38, "atras": 0.35, "puerta_min": 0.55})
M.main()
n = cap["n"]
assert n.grilla.c[n.grilla.celda(5, 5)] == 1, "no cargo el mapa"
assert abs(n.grilla.radio - 0.20) < 1e-6, n.grilla.radio
os.remove(HU.RUTA); n.revisar_huella()
assert abs(n.grilla.radio - 0.19) < 1e-6, n.grilla.radio                   # sin huella: ruta_radio
def nube(pts):
    a = np.zeros(len(pts), dtype=[("x","f4"),("y","f4"),("z","f4"),("intensity","f4")]); a["x"],a["y"],a["z"],a["intensity"]=pts.T
    m = F.Msg(); m.width, m.height, m.point_step = len(pts), 1, 16
    m.fields = [F.Msg(name=k, offset=o, datatype=7, count=1) for k, o in zip(("x","y","z","intensity"), (0,4,8,12))]
    b = array.array("B"); b.frombytes(a.tobytes()); m.data = b; m.is_bigendian=False; m.is_dense=True; return m
def odom(x, y, yaw):
    o = F.Msg(); o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = x, y, 0.0
    o.pose.pose.orientation.x = o.pose.pose.orientation.y = 0.0
    o.pose.pose.orientation.z, o.pose.pose.orientation.w = np.sin(yaw/2), np.cos(yaw/2); return o
paso = [cb for p, cb in n.timers if abs(p-0.2)<1e-9][0]
xs, ys = np.meshgrid(np.arange(-1, 3, 0.05), np.arange(-1, 1, 0.05))
piso = np.c_[xs.ravel(), ys.ravel(), np.full(xs.size, -0.35), np.zeros(xs.size)]
fant = np.c_[np.full(10, 1.0), np.linspace(-0.05, 0.05, 10), np.full(10, 0.0), np.full(10, 0.35)]
pts = np.vstack([piso, fant])
n.subs["/terrain_map"](nube(pts))
assert n.pubs["/terrain_map_go2"].salida[-1].width == len(pts)            # todavia no piso nada
# el perro camina por y=0 de x=0.3 a x=2.3 (lidar 0.3 adelante del centro)
for k in range(30):                                # el mapa de terreno llega todo el tiempo
    n.subs["/state_estimation"](odom(0.3 + k*0.07, 0.0, 0.0)); paso(); n.subs["/terrain_map"](nube(pts))
n.subs["/terrain_map"](nube(pts))
out = n.pubs["/terrain_map_go2"].salida[-1]
assert out.width == len(piso), out.width                                    # el fantasma se borro
# una persona parada DESPUES donde el perro ya camino (x=2.0): NO se borra
pers = np.c_[np.full(8, 2.0), np.linspace(-0.05, 0.05, 8), np.full(8, 0.0), np.linspace(0.2, 0.6, 8)]
n.subs["/terrain_map"](nube(np.vstack([piso, pers])))
assert n.pubs["/terrain_map_go2"].salida[-1].width == len(piso) + len(pers), "la persona desaparecio"
# meta con el planificador propio -> way_point + ruta
gp = F.Msg(); gp.point.x, gp.point.y, gp.point.z = 2.5, 0.0, 0.0
n.subs["/goal_point"](gp)
n.subs["/terrain_map"](nube(pts)); n.subs["/state_estimation"](odom(0.3, 0.0, 0.0)); paso()
assert n.pubs["/way_point"].salida, "sin way_point"
assert n.pubs["/go2/ruta"].salida[-1].poses
# 31/10 noche: con cada meta, la FOTO de lo que vio el A* y el resumen en el log
fotos = os.listdir(os.path.join(d, "rutas"))
assert len(fotos) == 1 and fotos[0].endswith(".png"), fotos
assert any("ruta (meta)" in t and "paso mas angosto" in t for _, t in n.get_logger().lineas), n.get_logger().lineas[-3:]
for p, cb in n.timers:
    if p in (0.5, 1.0): cb()
est = json.loads(n.pubs["/go2/metas_estado"].salida[-1].data)
gr = n.pubs["/go2/grilla"].salida[-1]
assert len(gr.data) == gr.info.width * gr.info.height
res = n.servicios["/go2/guardar_grilla"](None, F.Msg())
assert res.success and os.path.exists(os.path.join(d, "grilla_ultima.npz"))
assert n.servicios["/go2/olvidar_pisadas"](None, F.Msg()).success and not n.grilla.pisadas.any()
ll = n.pubs["/go2/llegada"].salida
assert ll and "llego" in json.loads(ll[-1].data), "go2_metas no publica /go2/llegada"
# EXPLORAR: el cuarto conocido es x=-1..3, y=-1..1 (el piso de la nube); afuera, desconocido
sys.modules["std_srvs.srv"].Trigger.Request = F.Msg
n.subs["/terrain_map"](nube(pts)); n.subs["/state_estimation"](odom(0.3, 0.0, 0.0)); paso()
res = n.servicios["/go2/explorar"](None, F.Msg())
assert res.success and n.ex.activo
for k in range(3):
    n.subs["/terrain_map"](nube(pts)); n.subs["/state_estimation"](odom(0.3, 0.0, 0.0)); paso()
gm = n.pubs["/goal_point"].salida
assert gm and n.pubs["/joy"].salida and n.pubs["/joy"].salida[-1].axes[2] == -1.0, "no mando la meta de explorar"
assert n.mp.meta[:2] == n.ex.objetivo and n.mp.modo in ("propio", "llego")
fr = n.pubs["/go2/fronteras"].salida[-1]
assert fr.width > 0 and len(fr.data) == 16 * fr.width, "no publica las fronteras para RViz"
n.subs["/goal_point"](gm[-1])                       # su propia meta de vuelta: sigue explorando
assert n.ex.activo
# lo manejan con el control: pausa; al soltar (3 s) vuelve a mandar la meta y el modo autonomo
nj = len(n.pubs["/joy"].salida)
ps4 = F.Msg(); ps4.header.frame_id = "joy"; ps4.axes = [0.0, 0.0, 1.0, 0.0, 0.6, -1.0, 0.0, 0.0]; ps4.buttons = [0] * 13
n.subs["/joy"](ps4)
paso()
assert n.manual_antes and n.ex.activo
F.Reloj.t += 3.5
paso()
assert len(n.pubs["/joy"].salida) > nj and n.pubs["/joy"].salida[-1].axes[2] == -1.0, "no retomo despues del control"
# guardian en pausa: 'detenido'
n.subs["/go2/guardian_estado"](F.Msg(data=json.dumps({"pausa": True})))
assert n.detenido()
n.subs["/go2/guardian_estado"](F.Msg(data=json.dumps({"pausa": False, "parado_por": None})))
assert not n.detenido()
otra = F.Msg(); otra.point.x, otra.point.y, otra.point.z = -0.5, 0.5, 0.0
n.subs["/goal_point"](otra)                         # una meta desde RViz: corta la exploracion
assert not n.ex.activo and n.mp.meta[:2] == (-0.5, 0.5)
paso()
assert n.pubs["/go2/fronteras"].salida[-1].width == 0, "quedaron fronteras en RViz"
n.servicios["/go2/explorar"](None, F.Msg())
pj = F.Msg(); pj.header.frame_id = "go2v2"; pj.axes = [0.0] * 8; pj.buttons = [0] * 11
n.subs["/joy"](pj)                                  # go2v2 parar
assert not n.ex.activo
n.servicios["/go2/explorar"](None, F.Msg())
assert n.servicios["/go2/explorar_parar"](None, F.Msg()).success and not n.ex.activo and n.mp.meta is None
n.guardar_todo("mapa completo (prueba)")            # al terminar: guarda el mapa (y pide el .pcd)
assert os.path.exists(os.path.join(d, "grilla_ultima.npz")) and n.cli_mapa.llamadas
# 01/11 (3): RAYOS (/registered_scan + la pose del L1). Una celda marcada al COSTADO del L1 (la regla de 'lo que el L1 ve'
# no la puede borrar: ahi estan las paredes de al lado) se borra cuando los rayos del L1 al piso de mas alla la cruzan
from go2_v2.ruta import OBSTACULO
G = n.grilla.pisos[n.grilla.actual][1]
i, j = G.celda(0.25, 0.65)                         # (el centro de la celda: lejos de los bordes)
G.lo[i, j], G.vista[i, j] = G.lo_max, True
G._recalcular()
for k in range(10):                                 # sin nubes: queda (no la ve)
    n.subs["/terrain_map"](nube(pts)); n.subs["/state_estimation"](odom(0.3, 0.0, 0.0)); paso()
assert G.c[i, j] == OBSTACULO, "la regla de lo visible borro algo del costado"
yy = np.arange(1.7, 3.8, 0.1)
lejos = np.c_[np.full(len(yy), 0.25), yy, np.full(len(yy), -0.35), np.zeros(len(yy))]
for k in range(10):                                 # el L1 ve el piso de mas alla: el rayo cruza la celda -> se borra
    n.subs["/terrain_map"](nube(pts)); n.subs["/state_estimation"](odom(0.3, 0.0, 0.0))
    n.subs["/registered_scan"](nube(lejos))
    assert len(n.rayos) == 1 and len(n.rayos[0][1]) == len(yy), n.rayos
    paso()
assert G.c[i, j] != OBSTACULO, "los rayos no borraron la celda del costado"
print("nodo metas: carga mapa, borra el fantasma pisado, ruta + way_point, grilla RViz, guarda, rayos. estado:", est)
