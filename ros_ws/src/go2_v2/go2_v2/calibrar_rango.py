#!/usr/bin/env python3
"""calibrar_rango.py (10/11 noche): el RANGO del L1 contra una cinta, a VARIAS distancias (cerca y lejos).

Por que: con la grabacion go2_20261110_182340 el SLAM se movia 1.8 veces lo que dicen las patas (los giros iguales) y el
piso salia 40 cm debajo del L1 (de verdad ~27 cm). Tu tabla de calibrar-ancho (51 cm +9.6, 76 cm -1.6, 118 cm -18.1) ya lo
decia: de cerca el L1 mide corto y de lejos LARGO, cada vez mas. Esa tabla solo llegaba a 1.2 m y estaba apagada.

Como se usa (con 'go2v2 lanzar' corriendo, el perro DE PIE y quieto):
    docker exec -it go2v2 /entrypoint.sh python3 /ws/src/go2_v2/go2_v2/calibrar_rango.py
  1. El perro mirando DERECHO a una pared lisa (sin muebles delante).
  2. Mide con la cinta desde la BOLA del L1 (debajo de la cara) hasta la pared, horizontal.
  3. Escribe los cm y Enter. Enter solo = ver lo que mide el L1 ahora.
  4. Repite a 4-5 distancias: ~50, 100, 150, 200, 300 cm (lo mas importante: las de lejos).
  5. 'g' + Enter guarda ~/.go2_v2/rango_l1.yaml (real = a x medido + b). Se aplica al relanzar (go2_sensores lo dice).
  'b' + Enter borra el ultimo punto. 'q' sale sin guardar.
"""
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transformacion as T  # noqa: E402

import rclpy  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import PointCloud2  # noqa: E402

RUTA = os.path.expanduser("~/.go2_v2/rango_l1.yaml")


class Medidor(Node):
    def __init__(self):
        super().__init__("go2_calibrar_rango")
        self.lock = threading.Lock()
        self.muestras = []          # (t, rango crudo mediano adelante)
        self.create_subscription(PointCloud2, "/utlidar/cloud", self.cb, qos_profile_sensor_data)

    def cb(self, m):
        n = m.width * m.height
        if n == 0:
            return
        f = {x.name: x.offset for x in m.fields}
        raw = np.frombuffer(bytes(m.data), np.uint8)[:n * m.point_step].reshape(n, m.point_step)
        xyz = np.stack([raw[:, f[k]:f[k] + 4].copy().view(np.float32).ravel() for k in "xyz"], 1).astype(np.float64)
        r = np.linalg.norm(xyz, axis=1)
        p = xyz @ T.R_NUBE.T                      # ejes del cuerpo, origen en el L1, SIN ninguna correccion
        horiz = np.hypot(p[:, 0], p[:, 1])
        az = np.degrees(np.arctan2(p[:, 1], p[:, 0]))
        el = np.degrees(np.arctan2(p[:, 2], horiz))
        adelante = (p[:, 0] > 0.15) & (np.abs(az) < 6.0) & (np.abs(el) < 6.0) & np.isfinite(r)
        if adelante.sum() < 3:
            return
        with self.lock:
            self.muestras.append((time.time(), float(np.median(r[adelante])), int(adelante.sum())))
            self.muestras = [s for s in self.muestras if time.time() - s[0] < 3.0]

    def lectura(self):
        with self.lock:
            s = [x for x in self.muestras if time.time() - x[0] < 2.0]
        if len(s) < 5:
            return None, 0
        v = np.array([x[1] for x in s])
        return float(np.median(v)), float(np.std(v))


def ajustar(pares):
    m = np.array([p[0] for p in pares])
    c = np.array([p[1] for p in pares])
    A = np.c_[m, np.ones(len(m))]
    a, b = np.linalg.lstsq(A, c, rcond=None)[0]
    return float(a), float(b), c - (a * m + b)


def main():
    rclpy.init()
    nodo = Medidor()
    hilo = threading.Thread(target=rclpy.spin, args=(nodo,), daemon=True)
    hilo.start()
    print(__doc__.split("Como se usa")[1])
    pares = []
    time.sleep(2.0)
    while True:
        lec, sd = nodo.lectura()
        if lec is None:
            print("  (no llega /utlidar/cloud o no hay pared derecho adelante: ponlo mirando una pared)")
        else:
            print("  el L1 mide %.1f cm derecho adelante (+-%.1f)" % (100 * lec, 100 * sd))
        try:
            txt = input("cm con la cinta (Enter = medir de nuevo, b = borrar, g = guardar, q = salir): ").strip().lower()
        except EOFError:
            break
        if txt == "q":
            break
        if txt == "b":
            if pares:
                print("  borrado %s" % (pares.pop(),))
            continue
        if txt == "g":
            if len(pares) < 3 or max(p[1] for p in pares) - min(p[1] for p in pares) < 1.0:
                print("  NO: hacen falta 3+ distancias que cubran al menos 1 m (cerca Y lejos)")
                continue
            a, b, res = ajustar(pares)
            r0 = min(p[0] for p in pares)
            with open(RUTA, "w") as f:
                f.write("# calibrar_rango.py %s: real = a * medido + b (m). Lo aplica go2_sensores al lanzar.\n"
                        "# borrar este archivo = sin correccion\n" % time.strftime("%Y-%m-%d %H:%M"))
                f.write("a: %.4f\nb: %.4f\nr0: %.3f\n" % (a, b, r0))
                f.write("puntos: [%s]   # (medido, cinta) m\n" % ", ".join("[%.3f, %.3f]" % p for p in pares))
            print("  GUARDADO %s: real = %.3f x medido %+.3f m (error max %.1f cm). Relanza go2v2."
                  % (RUTA, a, b, 100 * np.abs(res).max()))
            break
        try:
            cinta = float(txt) / 100.0
        except ValueError:
            continue
        lec, sd = nodo.lectura()
        if lec is None:
            print("  NO: el L1 no ve la pared derecho adelante ahora")
            continue
        pares.append((lec, cinta))
        print("  punto %d: L1 %.1f cm / cinta %.1f cm (el L1 mide %+.0f %%)" % (
            len(pares), 100 * lec, 100 * cinta, 100 * (lec / cinta - 1)))
        if len(pares) >= 2:
            a, b, res = ajustar(pares)
            print("  hasta ahora: real = %.3f x medido %+.3f m; errores %s cm" % (
                a, b, ", ".join("%.1f" % (100 * x) for x in res)))
    nodo.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
