"""31/10 noche: 'go2v2 calibrar-ancho' ENTERO (calibrar_huella_nodo.py) con un ROS falso y un perro simulado, en una
terminal de mentira (pty). Metodo de la CINTA (31/10 20:53, idea de Korhan): el perro quieto a unos cm de una pared,
el lidar dice a cuanto la ve del centro, se escribe lo que mide la cinta.

  W -> camina hacia la pared y se para solo cerca (sin tocarla) -> 1 -> el lidar mide -> se escribe '35' (cm de la nariz
  a la pared en la simulacion) -> nariz = lidar - cinta ~ 0.36 -> 2 sin pared a la izquierda -> NO -> 3 con '25' a la
  derecha (pared simulada a 0.165 + 0.25 del centro) -> G guarda.

  python3 pruebas/prueba_huella_nodo.py
"""
import os
import pty
import select
import subprocess
import sys
import tempfile
import time

AQUI = os.path.dirname(os.path.abspath(__file__))

HIJO = r'''
import math, os, sys, time
import numpy as np
sys.path.insert(0, %(aqui)r)
sys.argv = ["x"]
import prueba_nodos_sin_ros as F                     # instala el ROS falso
import rclpy
from go2_v2 import huella as HU
from go2_v2 import calibrar_huella_nodo as C
HU.RUTA = %(ruta)r
nodos = []
orig = F.Node.__init__
def init(self, nombre):
    orig(self, nombre); nodos.append(self)
F.Node.__init__ = init
PARED, SX, NARIZ, MEDIO = 2.0, 0.3, 0.36, 0.17
sim = {"x": 0.6, "t": None, "t_pub": 0.0}
yy, zz = np.meshgrid(np.arange(-1.0, 1.0, 0.02), np.arange(0.0, 1.0, 0.02))
pared = np.c_[np.full(yy.size, PARED), yy.ravel(), zz.ravel()]
xx, zz2 = np.meshgrid(np.arange(-1.0, 2.0, 0.02), np.arange(0.0, 1.0, 0.02))
pared_der = np.c_[xx.ravel(), np.full(xx.size, -(MEDIO + 0.25)), zz2.ravel()]     # pared a la derecha
px, py = np.meshgrid(np.arange(-1.0, 2.0, 0.06), np.arange(-0.4, 1.5, 0.06))
piso = np.c_[px.ravel(), py.ravel(), np.zeros(px.size)]
mundo = np.vstack([pared, pared_der, piso])
def nube(p):
    import array
    p = np.asarray(p, np.float32)
    m = F.Msg(); m.width, m.height, m.point_step = len(p), 1, 12
    m.fields = [F.Msg(name=k, offset=o) for k, o in zip("xyz", (0, 4, 8))]
    b = array.array("B"); b.frombytes(p.tobytes()); m.data = b
    return m
def spin_once(*a, **k):
    n = nodos[0]
    t = time.monotonic()
    if sim["t"] is None:
        sim["t"] = t
    dt, sim["t"] = t - sim["t"], t
    j = n.pubs["/joy"].salida
    if j and j[-1].axes[5] == -1.0 and j[-1].axes[4] > 0:          # manual (R2) y adelante
        sim["x"] = min(PARED - NARIZ, sim["x"] + j[-1].axes[4] * dt)
    if t - sim["t_pub"] > 0.066:
        sim["t_pub"] = t
        o = F.Msg()
        o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = sim["x"] + SX, 0.0, 0.32
        o.pose.pose.orientation.x = o.pose.pose.orientation.y = o.pose.pose.orientation.z = 0.0
        o.pose.pose.orientation.w = 1.0
        n.subs["/state_estimation"](o)
        l1 = np.array([sim["x"] + SX, 0.0, 0.32])
        vis = mundo[np.linalg.norm(mundo - l1, axis=1) > 0.3]       # la zona ciega de FAST-LIO
        n.subs["/registered_scan"](nube(vis + np.random.normal(0, 0.01, vis.shape)))
    time.sleep(0.001)
rclpy.spin_once = spin_once
F.Node.get_clock = lambda self: F.Reloj
r = C.main()
print("\nFIN x=%%.3f r=%%s" %% (sim["x"], r))
'''


def main():
    with tempfile.TemporaryDirectory() as d:
        ruta = os.path.join(d, "huella.yaml")
        script = os.path.join(d, "hijo.py")
        with open(script, "w") as f:
            f.write(HIJO % {"aqui": AQUI, "ruta": ruta})
        maestro, esclavo = pty.openpty()
        env = dict(os.environ, HOME=d)                     # calib_lidar.yaml (tecla L) en una carpeta de prueba
        p = subprocess.Popen([sys.executable, script], stdin=esclavo, stdout=esclavo, stderr=esclavo, close_fds=True, env=env)
        os.close(esclavo)
        salida = b""

        def leer(seg):
            nonlocal salida
            t1 = time.time() + seg
            while time.time() < t1:
                r, _, _ = select.select([maestro], [], [], 0.05)
                if r:
                    try:
                        salida += os.read(maestro, 65536)
                    except OSError:
                        return

        def hasta(texto, seg, desde=0):
            t1 = time.time() + seg
            while time.time() < t1 and texto.encode() not in salida[desde:]:
                leer(0.2)
            return texto.encode() in salida[desde:]

        def ultimo(n=700):
            return salida[-n:].decode(errors="replace")
        assert hasta("listo", 8.0), ultimo()
        os.write(maestro, b"w")                                                  # camina hacia la pared...
        assert hasta("frenado cerca de la pared", 15.0), ultimo()                # ...y se para solo, sin tocarla
        leer(0.5)
        n0 = len(salida)
        os.write(maestro, b"1")
        assert hasta("escribe los cm", 8.0, n0), ultimo()
        txt = salida[n0:].decode(errors="replace")
        lidar = float(txt.split("ve la pared a ")[1].split()[0])              # desde la nariz que CREE tener (35)
        assert "cm de la nariz" in txt, txt[-400:]
        leer(0.3)
        # la cinta: de la nariz de verdad (centro + 0.36: 1 cm mas adelante que la de fabrica) a la pared
        os.write(maestro, b"%.1f\n" % (lidar - 1.0))
        assert hasta("OK lidar", 5.0, n0), ultimo()
        n1 = len(salida)
        os.write(maestro, b"2")                                                  # a la izquierda no hay pared
        assert hasta("NO izquierda", 8.0, n1), ultimo()
        n2 = len(salida)
        os.write(maestro, b"3")
        assert hasta("escribe los cm", 8.0, n2), ultimo()
        leer(0.3)
        os.write(maestro, b"25\n")                                              # pared a 25 cm del costado derecho
        assert hasta("OK lidar", 5.0, n2), ultimo()
        # L: el rango del L1 contra la cinta (la simulacion mide justo; la 'cinta' dice 12 cm mas: el L1 mide corto)
        n3 = len(salida)
        os.write(maestro, b"l")
        assert hasta("CENTRO de esa bola", 8.0, n3), ultimo()
        txt = salida[n3:].decode(errors="replace")
        d_l1 = float(txt.split("ve la pared a ")[1].split()[0])
        leer(0.3)
        os.write(maestro, b"%.1f\n" % (d_l1 + 12.0))
        assert hasta("OK RANGO", 5.0, n3), ultimo()
        # 22:45: OTRA L sin relanzar (go2_sensores sigue aplicando lo de antes): tiene que invertir con lo APLICADO, no con
        # el archivo que acaba de cambiar (asi salio mal la tabla de las 22:30: daba +24 en vez de +12)
        n4 = len(salida)
        os.write(maestro, b"l")
        assert hasta("CENTRO de esa bola", 8.0, n4), ultimo()
        leer(0.3)
        os.write(maestro, b"%.1f\n" % (d_l1 + 12.0))
        assert hasta("OK RANGO", 5.0, n4), ultimo()
        os.write(maestro, b"g")
        hasta("FIN", 5.0)
        p.wait(timeout=10)
        txt = salida.decode(errors="replace")
        assert "GUARDADO" in txt, txt[-800:]
        h = {}
        for l in open(ruta):
            if ":" in l and not l.startswith("#"):
                k, v = l.split(":")
                h[k.strip()] = float(v)
        assert abs(h["frente"] - 0.36) < 0.015, h
        assert abs(h["medio_ancho"] - 0.17) < 0.015, h
        cl = open(os.path.join(d, ".go2_v2", "calib_lidar.yaml")).read()
        sesgo = float(cl.split("rango_sesgo_m:")[1].split()[0])
        tabla = [float(v) for v in cl.split("rango_tabla_m: [")[1].split("]")[0].split(",")]
        assert sesgo == 0.0 and len(tabla) == 2 and abs(tabla[0] - d_l1 / 100) < 0.004 and abs(tabla[1] - 0.12) < 0.004, cl
        xf = float(txt.split("FIN x=")[1].split()[0])
        assert xf < 2.0 - 0.36 - 0.15, xf                                         # no toco la pared (se paro antes)
        print("calibrar-ancho (nodo entero, terminal simulada): se paro solo a %.0f cm de la pared, lidar %.1f cm - "
              "cinta -> nariz %.1f cm; derecha %.1f cm; guardo" % (100 * (2.0 - 0.36 - xf), lidar, 100 * h["frente"],
                                                                  100 * h["medio_ancho"]))
    print("OK huella nodo")


if __name__ == "__main__":
    main()
