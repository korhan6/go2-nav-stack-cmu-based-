"""La vertical (gravedad) que se le da a Point-LIO para que el mapa quede NIVELADO (sin ROS: se prueba
sola, pruebas/prueba_gravedad.py).

Por que (27/10): CMU corre Point-LIO sin gravedad (aceleracion en cero, gravity [0,0,0]): el "arriba" del
mapa es la postura del primer instante y despues deriva. Medido con la IMU del cuerpo como verdad: mapas
inclinados 5 grados al arrancar, 13-16 grados el 26/10, picos de 18-28 grados en la escalera.

Fuentes de la vertical, de mejor a peor:
  'go2' = la IMU del CUERPO del Go2 (/lowstate): Unitree la usa para el equilibrio, su roll/pitch es
          muy bueno y no tiene los golpes de las patas. Grabacion 27/10: coincide con el piso que ve el
          lidar en 0.8-2.8 grados.
  'l1'  = el acelerometro del L1, llevado al cuerpo con la rotacion calibrada (sin ella esta 13-15
          grados torcido) y filtrado (pasa-bajos) para sacar los golpes de las patas. Respaldo: si
          /lowstate no llega en 'espera_s' s al arrancar, o deja de llegar mas de 'edad_max' s.

Hasta decidir la fuente NO se publica IMU (estado 'esperando'): Point-LIO toma la gravedad inicial de las
primeras ~100 muestras y tiene que ser la buena.
"""
import math
import struct

import numpy as np

from . import transformacion as T

# unitree_go/msg/LowState en CDR (bytes que llegan con raw=True): head(2) level_flag frame_reserve sn[2]
# version[2] bandwidth, despues imu_state: quaternion[4] (w,x,y,z), gyroscope[3], accelerometer[3], rpy[3].
# Verificado contra la deserializacion completa en 2000 mensajes de la grabacion crudo_2 (27/10).
OFS_QUAT, OFS_GIRO, OFS_ACEL, OFS_RPY = 28, 44, 56, 68


def imu_de_lowstate(datos):
    """bytes CDR de LowState -> (arriba visto desde el cuerpo, (roll, pitch, yaw), giro (rad/s, ejes del
    cuerpo)) o None si no parece valido (largo, numeros raros, cuaternion no unitario o que no coincide
    con el rpy)."""
    if datos is None or len(datos) < OFS_RPY + 12:
        return None
    q = struct.unpack_from("<4f", datos, OFS_QUAT)
    rpy = struct.unpack_from("<3f", datos, OFS_RPY)
    giro = struct.unpack_from("<3f", datos, OFS_GIRO)
    if not all(math.isfinite(v) for v in q + rpy + giro):
        return None
    if abs(math.sqrt(sum(v * v for v in q)) - 1.0) > 0.05:
        return None
    u = T.arriba_de_rpy(rpy[0], rpy[1])
    if T.angulo(u, T.arriba_de_quat_wxyz(q)) > 3.0:
        return None
    return u, rpy, giro


class Gravedad(object):
    """Decide de donde sale la vertical y la da como aceleracion (m/s^2) en el marco 'body'.

    estado: 'esperando' (no publicar IMU todavia), 'go2' o 'l1'."""

    def __init__(self, fuente="go2", rot_cuerpo=None, espera_s=3.0, edad_max=0.5, tau=0.1):
        if fuente not in ("go2", "l1"):
            raise ValueError("fuente: 'go2' o 'l1'")
        self.fuente = fuente
        self.R = np.eye(3) if rot_cuerpo is None else np.asarray(rot_cuerpo, np.float64)
        self.espera_s = float(espera_s)
        self.edad_max = float(edad_max)
        self.tau = float(tau)
        self.estado = "esperando"
        self.t_inicio = None
        self.up_cuerpo = None           # la vertical de la IMU del cuerpo, ya en el marco 'body' del L1
        self.rpy = None
        self.t_cuerpo = None
        self.acel_lp = None             # acelerometro del L1 alineado y filtrado
        self.t_acel = None
        self.avisos = []
        self.cambios = 0

    # ---------------------------------------------------------------- entradas
    def cuerpo(self, t, up, rpy=None):
        """Vertical de la IMU del cuerpo (en sus ejes) a la hora t (s, monotona)."""
        self.up_cuerpo = T._unit(self.R @ np.asarray(up, np.float64))
        self.rpy = rpy
        self.t_cuerpo = t

    def l1(self, t, acel):
        """Aceleracion del L1 ya en 'body' (transformar_imu_nivelado). Pasa-bajos de constante tau."""
        a = np.asarray(acel, np.float64)
        if self.acel_lp is None or self.t_acel is None:
            self.acel_lp = a.copy()
        else:
            dt = min(max(t - self.t_acel, 0.0), 0.1)
            k = dt / (self.tau + dt) if self.tau > 0 else 1.0
            self.acel_lp = self.acel_lp + k * (a - self.acel_lp)
        self.t_acel = t

    # ---------------------------------------------------------------- decision
    def _cuerpo_fresco(self, t):
        return self.t_cuerpo is not None and t - self.t_cuerpo <= self.edad_max

    def _pasar(self, nuevo, texto):
        if nuevo != self.estado:
            self.cambios += 1
            self.avisos.append(texto)
            self.estado = nuevo

    def decidir(self, t):
        if self.t_inicio is None:
            self.t_inicio = t
        if self.estado == "esperando":
            if self.fuente == "go2" and self._cuerpo_fresco(t):
                self._pasar("go2", "gravedad: IMU del CUERPO del Go2 (/lowstate). El mapa sale nivelado")
            elif self.fuente == "l1" and self.acel_lp is not None:
                self._pasar("l1", "gravedad: acelerometro del L1 (alineado con la calibracion)")
            elif t - self.t_inicio > self.espera_s and self.acel_lp is not None:
                self._pasar("l1", "gravedad: NO llega /lowstate en %.0f s: uso el acelerometro del L1 (alineado). "
                                  "Revisa el cable / DDS del perro" % self.espera_s)
        elif self.estado == "go2" and not self._cuerpo_fresco(t) and self.acel_lp is not None:
            self._pasar("l1", "gravedad: /lowstate dejo de llegar (%.1f s): sigo con el acelerometro del L1"
                        % (t - self.t_cuerpo))
        elif self.estado == "l1" and self.fuente == "go2" and self._cuerpo_fresco(t):
            self._pasar("go2", "gravedad: volvio /lowstate, vuelvo a la IMU del cuerpo")
        return self.estado

    def vector(self, t):
        """Aceleracion (m/s^2, marco 'body') para Point-LIO, o None mientras 'esperando'."""
        e = self.decidir(t)
        if e == "go2":
            return T.G * self.up_cuerpo
        if e == "l1":
            return self.acel_lp.copy()
        return None

    def arriba(self, t):
        """La mejor vertical disponible (unitaria, 'body') para diagnosticos, o None."""
        if self._cuerpo_fresco(t):
            return self.up_cuerpo
        if self.acel_lp is not None and np.linalg.norm(self.acel_lp) > 1.0:
            return T._unit(self.acel_lp)
        return None

    def diferencia(self):
        """Grados entre la vertical del cuerpo y la del L1 (las dos deberian coincidir en ~1-3)."""
        if self.up_cuerpo is None or self.acel_lp is None or np.linalg.norm(self.acel_lp) < 1.0:
            return None
        return T.angulo(self.up_cuerpo, self.acel_lp)


def inclinacion_mapa(q_xyzw, arriba_body):
    """Grados entre la vertical REAL (vista desde el cuerpo) llevada al mapa del SLAM y el 'arriba' del
    mapa. 0 = mapa nivelado. q_xyzw: orientacion del cuerpo en el mapa (/state_estimation)."""
    R = T.matriz_de_quat(tuple(float(v) for v in q_xyzw))
    u = R @ T._unit(arriba_body)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(u[2])))))
