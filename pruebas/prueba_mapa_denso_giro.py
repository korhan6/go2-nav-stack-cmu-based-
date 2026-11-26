"""19/11: un giro en el sitio (FAST-LIO no publica la nube varios s a proposito) NO tiene que cortar el mapa denso; un
corte sin giro (slam-reset de verdad) si.   python3 pruebas/prueba_mapa_denso_giro.py"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prueba_nodos_sin_ros as NR                     # noqa: E402

os.environ["HOME"] = tempfile.mkdtemp()
from go2_v2 import mapa_denso as MD                   # noqa: E402

MD.CARPETA = os.path.join(os.environ["HOME"], "mapas")
os.makedirs(MD.CARPETA, exist_ok=True)
T = [1000.0]
MD.time.time = lambda: T[0]
FALLAS = []


def nube(seed):
    p = np.random.default_rng(seed).uniform(-3, 3, (500, 4)).astype(np.float32)
    m = NR.Msg()
    m.width, m.height, m.point_step = len(p), 1, 16
    m.fields = [NR.Msg(name=c, offset=4 * i, datatype=7, count=1) for i, c in enumerate("xyz") ] + \
        [NR.Msg(name="intensity", offset=12, datatype=7, count=1)]
    m.data = p.tobytes()
    m.header.frame_id = "map"
    return m


n = MD.NodoMapaDenso() if hasattr(MD, "NodoMapaDenso") else [v for k, v in vars(MD).items()
                                                             if isinstance(v, type) and issubclass(v, NR.Node)
                                                             and v is not NR.Node][0]()
for k in range(10):
    T[0] += 0.1
    n.cb_nube(nube(k))
n0 = n.n
# giro en el sitio de 4 s sin nube
n.cb_girando(NR.Msg(data=True))
T[0] += 2.0
n.cb_girando(NR.Msg(data=True))
T[0] += 2.0
n.cb_girando(NR.Msg(data=False))
T[0] += 0.1
n.cb_nube(nube(99))
ok = n.tramo == 1 and n.n > n0
print("%s giro de 4 s: sigue el mismo mapa (tramo %d, %d -> %d puntos)" % ("ok " if ok else "MAL", n.tramo, n0, n.n))
FALLAS += [] if ok else ["giro"]
# corte de 5 s SIN giro (slam-reset): empieza otro
T[0] += 5.0
n.cb_nube(nube(100))
ok = n.tramo == 2
print("%s corte de 5 s sin giro: empieza otro tramo (tramo %d)" % ("ok " if ok else "MAL", n.tramo))
FALLAS += [] if ok else ["reset"]
print("OK mapa denso giro" if not FALLAS else "FALLAN %s" % FALLAS)
os._exit(1 if FALLAS else 0)
