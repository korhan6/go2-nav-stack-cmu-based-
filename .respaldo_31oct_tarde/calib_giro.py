"""Rotacion de la IMU del L1 medida contra la IMU del CUERPO del Go2 (sin ROS: pruebas/prueba_calib_giro.py).

Por que (28/10, grabacion crudo_2): con los ejes que usa CMU (x, -y, -z y 15.1 grados) el giroscopio del L1
queda ~57 grados girado respecto del cuerpo. El eje vertical coincide (por eso 'go2v2 calibrar', que hace
girar al perro en el piso, no lo ve), pero cabeceo y rolido quedan mezclados: en la escalera Point-LIO
giraba la pose para el lado equivocado (pose torcida 20-28 grados, mapa chueco y escalones embarrados).

Como se mide: mientras el perro camina, gira o sube/baja algo, el giro del L1 (en ejes de CMU, sin sesgo) y
el del cuerpo (/lowstate) tienen que ser el mismo vector en dos marcos: R @ giro_L1 = giro_cuerpo. Con
muchos pares, R sale por SVD (Procrustes/Kabsch). Hace falta movimiento en los tres ejes: el trote ya
mueve cabeceo y rolido. go2_sensores lo mide solo en cada uso y lo guarda en ~/.go2_v2/imu_rot.yaml (aparte
del yaml de CMU, que 'go2v2 calibrar' reescribe entero).
"""
import math
import os
import time

import numpy as np


def procrustes(H):
    """R (rotacion) que maximiza sum b_i . (R a_i), con H = sum a_i b_i^T."""
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def angulo_entre(R1, R2):
    """Grados de la rotacion que lleva R2 a R1 (formula estable tambien para angulos chicos)."""
    M = np.asarray(R1) @ np.asarray(R2).T
    s = 0.5 * np.linalg.norm([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
    c = (np.trace(M) - 1.0) / 2.0
    return math.degrees(math.atan2(s, c))


class CalibGiro(object):
    """Junta pares (giro del L1 en ejes de CMU sin sesgo, giro del cuerpo) y estima la rotacion."""

    def __init__(self, giro_min=0.15, min_pares=1500, min_excitacion=0.3):
        self.giro_min = giro_min              # rad/s: pares con el cuerpo girando al menos esto
        self.min_pares = min_pares
        self.min_exc = min_excitacion         # rad/s rms en x e y del cuerpo (cabeceo y rolido)
        self.reiniciar()

    def reiniciar(self):
        self.H = np.zeros((3, 3))
        self.n = 0
        self.sxx = np.zeros(3)                # suma de cuadrados del giro del cuerpo por eje
        self.res = []                         # para el residuo: algunos pares guardados
        self.t_ult = None

    def agregar(self, giro_l1, giro_cuerpo):
        a = np.asarray(giro_l1, np.float64)
        b = np.asarray(giro_cuerpo, np.float64)
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            return
        if np.linalg.norm(b) < self.giro_min or np.linalg.norm(a) > 30.0 or np.linalg.norm(b) > 30.0:
            return
        self.H += np.outer(a, b)
        self.sxx += b * b
        self.n += 1
        if len(self.res) < 4000 or self.n % 7 == 0:
            if len(self.res) >= 4000:
                self.res[self.n % 4000] = (a, b)
            else:
                self.res.append((a, b))

    def excitacion(self):
        return np.sqrt(self.sxx / max(self.n, 1))

    def lista(self):
        e = self.excitacion()
        return self.n >= self.min_pares and e[0] >= self.min_exc and e[1] >= self.min_exc

    def estimar(self):
        """(R, residuo rms rad/s, residuo sin rotar) o None si no hay datos suficientes."""
        if not self.lista():
            return None
        R = procrustes(self.H)
        A = np.array([p[0] for p in self.res])
        B = np.array([p[1] for p in self.res])
        res = float(np.sqrt(((B - A @ R.T) ** 2).mean()))
        sin = float(np.sqrt(((B - A) ** 2).mean()))
        return R, res, sin


def guardar(ruta, R, info=None):
    ruta = os.path.expanduser(ruta)
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    lineas = ["# Rotacion de la IMU del L1 (ejes de CMU, sin sesgo) -> cuerpo. La mide go2_sensores sola",
              "# comparando con la IMU del cuerpo del Go2 (ver go2_v2/calib_giro.py). %s" % time.strftime("%Y-%m-%d %H:%M"),
              "rot_imu: [%s]" % ", ".join("%.6f" % v for v in np.asarray(R).reshape(-1))]
    for k, v in (info or {}).items():
        lineas.append("%s: %s" % (k, v))
    tmp = ruta + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(lineas) + "\n")
    os.replace(tmp, ruta)


def leer(ruta):
    """La rotacion guardada (3x3) o None."""
    try:
        import yaml
        with open(os.path.expanduser(ruta)) as f:
            d = yaml.safe_load(f) or {}
        R = np.asarray([float(v) for v in d["rot_imu"]], np.float64).reshape(3, 3)
        if not np.allclose(R @ R.T, np.eye(3), atol=1e-3) or abs(np.linalg.det(R) - 1.0) > 1e-3:
            return None
        return R
    except Exception:
        return None


class SesgoGiro(object):
    """Sesgo del giroscopio del L1 medido cada vez que el perro esta QUIETO (28/10).

    Por que: el sesgo de 'go2v2 calibrar' cambia con la temperatura y de un dia a otro. En crudo_2 quedaban
    0.002-0.003 rad/s sin corregir: con la rotacion ya bien, el mapa se iba inclinando 0.1-0.2 grados por
    segundo (10 grados en un minuto). Con el perro quieto (la IMU del CUERPO casi no gira) todo lo que mide
    el giroscopio del L1 es sesgo: se promedia (pasa-bajos de 'tau' s) y se resta.
    """

    def __init__(self, umbral_cuerpo=0.04, umbral_l1=0.08, quieto_s=0.5, tau=3.0, edad_max=0.05):
        self.umbral_cuerpo = umbral_cuerpo    # rad/s: el cuerpo "no gira"
        self.umbral_l1 = umbral_l1            # rad/s: y el L1 tampoco (por si /lowstate llega tarde)
        self.quieto_s = quieto_s              # s seguidos quieto antes de medir
        self.tau = tau
        self.edad_max = edad_max
        self.sesgo = np.zeros(3)
        self.t_quieto = None
        self.t_ult = None
        self.medido_s = 0.0                   # s quieto acumulados midiendo

    def corregir(self, t, giro, giro_cuerpo=None, t_cuerpo=None):
        """giro: del L1 ya en el marco del cuerpo. Devuelve el giro sin el sesgo."""
        g = np.asarray(giro, np.float64)
        dt = 0.0 if self.t_ult is None else min(max(t - self.t_ult, 0.0), 0.05)
        self.t_ult = t
        quieto = (giro_cuerpo is not None and t_cuerpo is not None and t - t_cuerpo <= self.edad_max
                  and np.linalg.norm(giro_cuerpo) < self.umbral_cuerpo
                  and np.linalg.norm(g - self.sesgo) < self.umbral_l1)
        if not quieto:
            self.t_quieto = None
        else:
            if self.t_quieto is None:
                self.t_quieto = t
            if t - self.t_quieto >= self.quieto_s:
                k = dt / (self.tau + dt) if self.medido_s > 1.0 else min(1.0, dt / 0.3 + 0.05)
                self.sesgo = self.sesgo + k * (g - self.sesgo)
                self.medido_s += dt
        return g - self.sesgo

    def listo(self):
        return self.medido_s >= 1.0
