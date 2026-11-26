"""Lo que saben las PATAS y la IMU del cuerpo del Go2 (sin ROS: se prueba sola, pruebas/prueba_patas.py). Lo usa
go2_patas (patas_nodo.py).

30/10. Por que existe:
  * El SLAM (FAST-LIO) necesita una IMU REAL (con la aceleracion). La IMU del CUERPO del Go2 es la que Unitree usa
    para el equilibrio: ejes conocidos (x adelante, y izquierda, z arriba) y posicion conocida (URDF). La del L1
    venia con los ejes de CMU, que no estan verificados en cabeceo y rolido.
  * QUIETO: Unitree sabe con las patas cuando el perro esta parado (velocidad ~0, las 4 apoyadas, sin orden de
    caminar). FAST-LIO usa eso para poner su velocidad en cero (ZUPT): despues de un empujon el mapa NO se sigue
    corriendo. Es lo que hace estable el mapa de la app de Unitree.
  * MAPA_OK: durante un golpe, una caida o con el perro levantado, las nubes no se agregan al mapa.
  * DIAGNOSTICO de la IMU del L1: el atraso real entre las dos IMU (correlacion del MODULO del giro, que no depende de
    los ejes) y, ya alineadas en el tiempo, la rotacion entre ellas. La "rotacion de 57 grados" de antes se media sin
    alinear el tiempo (ver calib_giro.py) y un atraso de 40-60 ms la inventa.
"""
import math
import struct

import numpy as np

from . import gravedad as GR

G = 9.81

# unitree_go/msg/LowState en CDR (raw=True). imu_state como en gravedad.py; despues 20 MotorState, BmsState,
# foot_force[4] (int16), foot_force_est[4], tick (uint32). Calculado con la alineacion de CDR y VERIFICADO
# serializando un LowState con rclpy (pruebas/prueba_patas.py, si hay rclpy + unitree_go).
OFS_PIE = 1084
OFS_TICK = 1100
LARGO_MIN = OFS_TICK + 4


def leer_lowstate(datos):
    """bytes CDR de LowState -> dict (giro, acel, rpy, arriba, tick, pies) o None si no parece valido."""
    if datos is None or len(datos) < GR.OFS_RPY + 12:
        return None
    r = GR.imu_de_lowstate(datos)
    if r is None:
        return None
    arriba, rpy, giro = r
    acel = struct.unpack_from("<3f", datos, GR.OFS_ACEL)
    if not all(math.isfinite(v) for v in acel):
        return None
    d = {"arriba": arriba, "rpy": rpy, "giro": np.array(giro, np.float64), "acel": np.array(acel, np.float64),
         "tick": None, "pies": None}
    if len(datos) >= LARGO_MIN:
        d["tick"] = struct.unpack_from("<I", datos, OFS_TICK)[0]
        d["pies"] = struct.unpack_from("<4h", datos, OFS_PIE)
    return d


def vel_cuerpo(vel_odom, quat_wxyz):
    """30/10 noche: la velocidad de /sportmodestate viene en el marco de ODOMETRIA de Unitree (no en el cuerpo). Con la
    orientacion del cuerpo del MISMO mensaje (imu_state.quaternion, w x y z) se lleva a los ejes del cuerpo:
    v_cuerpo = R^T v_odom. Devuelve (3,) o None si algo no es un numero."""
    v = np.asarray(vel_odom, np.float64).reshape(3)
    w, x, y, z = (float(c) for c in quat_wxyz)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if not np.all(np.isfinite(v)) or not math.isfinite(n) or n < 0.5:
        return None
    w, x, y, z = w / n, x / n, y / n, z / n
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R.T @ v


class Quietud(object):
    """El perro esta QUIETO (para el ZUPT de FAST-LIO). Todo tiene que cumplirse durante 'quieto_s' s; se suelta en el
    instante en que algo deja de cumplirse (un empujon suelta el ZUPT en ~20-40 ms)."""

    def __init__(self, giro_max=0.08, acel_max=0.6, vel_max=0.05, giro_patas_max=0.08, quieto_s=0.3,
                 tau=0.08, orden_s=0.5, pies_frac=0.4, edad_sport=0.3):
        self.giro_max = giro_max            # rad/s (IMU del cuerpo, filtrada)
        self.acel_max = acel_max            # m/s^2 alrededor de g
        self.vel_max = vel_max              # m/s (velocidad de Unitree, /sportmodestate)
        self.giro_patas_max = giro_patas_max
        self.quieto_s = quieto_s
        self.tau = tau
        self.orden_s = orden_s              # s desde la ultima orden de caminar distinta de cero
        self.pies_frac = pies_frac          # suma de fuerza de los pies >= esto x la de parado (si no: levantado)
        self.edad_sport = edad_sport
        self.g_lp = None
        self.a_lp = None
        self.grav = None                    # la gravedad vista desde el cuerpo (pasa-bajos lento, 0.5 s)
        self.t = None
        self.t_ok = None
        self.quieto = False
        self.motivo = "arrancando"
        self.sport = None                   # (t, |v|, |giro|, suma pies)
        self.t_orden = -1e9
        self.base_pies = None               # suma de fuerza de los pies con el perro parado (se aprende)
        self.muestras_pies = []

    def orden(self, t, vx, vy, wz):
        if abs(vx) > 0.02 or abs(vy) > 0.02 or abs(wz) > 0.02:
            self.t_orden = t

    def deporte(self, t, vel, yaw_speed, pies):
        """/sportmodestate: velocidad (m/s; el modulo no depende del marco), giro (rad/s), fuerza de los pies."""
        v = float(np.linalg.norm(np.asarray(vel, np.float64)))
        s = None if pies is None else float(sum(max(0, int(p)) for p in pies))
        self.sport = (t, v, abs(float(yaw_speed)), s)

    def imu(self, t, giro, acel):
        """La aceleracion se mide contra la GRAVEDAD (vector, pasa-bajos lento): un empujon de costado casi no cambia
        el modulo (3 m/s2 de costado = 0.44 de modulo) pero si el vector."""
        g = float(np.linalg.norm(giro))
        acel = np.asarray(acel, np.float64)
        if self.t is None:
            self.grav = acel.copy()
            a = 0.0
            self.g_lp, self.a_lp = g, a
        else:
            dt = min(max(t - self.t, 0.0), 0.05)
            a = float(np.linalg.norm(acel - self.grav))
            k = dt / (self.tau + dt)
            self.g_lp += k * (g - self.g_lp)
            self.a_lp += k * (a - self.a_lp)
            self.grav += dt / (0.5 + dt) * (acel - self.grav)
        self.t = t
        return self.evaluar(t, g, a)

    def evaluar(self, t, g_inst=0.0, a_inst=0.0):
        motivo = None
        if self.g_lp is None:
            motivo = "sin IMU del cuerpo"
        elif self.g_lp > self.giro_max or g_inst > 4 * self.giro_max:
            motivo = "gira (%.2f rad/s)" % self.g_lp
        elif self.a_lp > self.acel_max or a_inst > 4 * self.acel_max:
            motivo = "acelera (%.1f m/s2)" % self.a_lp
        elif t - self.t_orden < self.orden_s:
            motivo = "orden de caminar"
        elif self.sport is not None and t - self.sport[0] < self.edad_sport:
            _, v, w, s = self.sport
            if v > self.vel_max or w > self.giro_patas_max:
                motivo = "las patas dicen que se mueve (%.2f m/s)" % v
            elif s is not None and self.base_pies is not None and s < self.pies_frac * self.base_pies:
                motivo = "patas sin apoyo (levantado?)"
        if motivo is not None:
            self.t_ok = None
            self.quieto = False
            self.motivo = motivo
            return False
        if self.t_ok is None:
            self.t_ok = t
        self.quieto = t - self.t_ok >= self.quieto_s
        self.motivo = "quieto" if self.quieto else "casi quieto"
        if self.quieto and self.sport is not None and self.sport[3] is not None and self.sport[3] > 0:
            # la fuerza de los pies parado (mediana movil): para darse cuenta si lo levantan
            self.muestras_pies.append(self.sport[3])
            self.muestras_pies = self.muestras_pies[-500:]
            if len(self.muestras_pies) >= 50:
                self.base_pies = float(np.median(self.muestras_pies))
        return self.quieto


class Golpe(object):
    """MAPA_OK = False durante un golpe, una caida o con el perro de costado/levantado (y 'retencion' s despues).
    Umbrales altos: caminar, trotar y subir escaleras NO cuentan."""

    def __init__(self, acel_max=5.0, giro_max=2.5, inclinacion_max=40.0, retencion=1.0, tau=0.05):
        self.acel_max = acel_max
        self.giro_max = giro_max
        self.incl = math.radians(inclinacion_max)
        self.retencion = retencion
        self.tau = tau
        self.a_lp = None
        self.grav = None
        self.t = None
        self.t_golpe = -1e9
        self.motivo = None

    def imu(self, t, giro, acel, rpy=None):
        acel = np.asarray(acel, np.float64)
        if self.t is None:
            self.grav = acel.copy()
            self.a_lp = 0.0
        else:
            dt = min(max(t - self.t, 0.0), 0.05)
            a = float(np.linalg.norm(acel - self.grav))
            self.a_lp += dt / (self.tau + dt) * (a - self.a_lp)
            self.grav += dt / (0.5 + dt) * (acel - self.grav)
        self.t = t
        m = None
        if self.a_lp > self.acel_max:
            m = "golpe (%.1f m/s2)" % self.a_lp
        elif float(np.linalg.norm(giro)) > self.giro_max:
            m = "giro brusco (%.1f rad/s)" % float(np.linalg.norm(giro))
        elif rpy is not None and (abs(rpy[0]) > self.incl or abs(rpy[1]) > self.incl):
            m = "inclinado %.0f / %.0f grados (caido?)" % (math.degrees(rpy[0]), math.degrees(rpy[1]))
        if m is not None:
            self.t_golpe = t
            self.motivo = m
        return self.ok(t)

    def ok(self, t):
        return t - self.t_golpe > self.retencion


def _procrustes(A, B):
    """R (rotacion) con R @ a_i ~ b_i."""
    U, _, Vt = np.linalg.svd(A.T @ B)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def angulo_rot(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))))


class CruceIMU(object):
    """Diagnostico: la IMU del L1 contra la del cuerpo, con el TIEMPO alineado.
    1) atraso: correlacion del MODULO del giro (no depende de los ejes) en una rejilla de 200 Hz;
    2) con ese atraso, Procrustes (R @ giro_L1 = giro_cuerpo) -> rotacion real entre las dos IMU."""

    def __init__(self, ventana=20.0, hz=200.0, atraso_max=0.25, min_giro=0.3):
        self.ventana = ventana
        self.hz = hz
        self.atraso_max = atraso_max
        self.min_giro = min_giro
        self.a = []      # (t, giro) cuerpo
        self.b = []      # (t, giro) L1
        self.resultado = None

    def cuerpo(self, t, giro):
        self.a.append((t, np.asarray(giro, np.float64)))

    def l1(self, t, giro):
        self.b.append((t, np.asarray(giro, np.float64)))

    def _recortar(self, t):
        self.a = [x for x in self.a if t - x[0] <= self.ventana]
        self.b = [x for x in self.b if t - x[0] <= self.ventana]

    def calcular(self, t):
        self._recortar(t)
        if len(self.a) < 200 or len(self.b) < 200:
            return None
        ta = np.array([x[0] for x in self.a])
        ga = np.array([x[1] for x in self.a])
        tb = np.array([x[0] for x in self.b])
        gb = np.array([x[1] for x in self.b])
        t0, t1 = max(ta[0], tb[0]) + self.atraso_max, min(ta[-1], tb[-1]) - self.atraso_max
        if t1 - t0 < 5.0:
            return None
        rej = np.arange(t0, t1, 1.0 / self.hz)
        na = np.interp(rej, ta, np.linalg.norm(ga, axis=1))
        if float(np.sqrt(np.mean(na ** 2))) < self.min_giro:
            return None                                        # quieto: no hay con que medir
        mejor, k_mejor = -2.0, 0
        n = int(self.atraso_max * self.hz)
        nb_full = np.linalg.norm(gb, axis=1)
        for k in range(-n, n + 1):
            nb = np.interp(rej + k / self.hz, tb, nb_full)
            c = np.corrcoef(na, nb)[0, 1]
            if np.isfinite(c) and c > mejor:
                mejor, k_mejor = c, k
        atraso = k_mejor / self.hz                             # el L1 llega 'atraso' s DESPUES que el cuerpo
        B = np.stack([np.interp(rej, ta, ga[:, i]) for i in range(3)], 1)
        mov = np.linalg.norm(B, axis=1) > 0.15
        if mov.sum() < 300:
            return None

        def ajuste(d):
            A = np.stack([np.interp(rej + d, tb, gb[:, i]) for i in range(3)], 1)
            R = _procrustes(A[mov], B[mov])
            return float(np.sqrt(((B[mov] - A[mov] @ R.T) ** 2).mean())), R
        # 31/10: el atraso FINO (0.5 ms) con los 3 ejes: con la marcha (2-3 Hz en rolido y cabeceo) 2.5 ms de error en el
        # tiempo se confunden con ~2 grados de rotacion alrededor de z (prueba_autocalib.py)
        ds = atraso + np.arange(-6.0, 6.01, 0.5) * 1e-3
        rs = [ajuste(d)[0] for d in ds]
        i = int(np.argmin(rs))
        if 0 < i < len(ds) - 1:
            a_, b_, c_ = rs[i - 1], rs[i], rs[i + 1]
            den = a_ - 2 * b_ + c_
            atraso = float(ds[i] + (0.5 * (a_ - c_) / den if den > 1e-12 else 0.0) * 0.5e-3)
        else:
            atraso = float(ds[i])
        res, R = ajuste(atraso)
        # 01/11 tarde (5): la ESCALA del giro: cuanto mide el cuerpo por cada grado que mide el L1 (1.03 = el L1 ve girar 3 %
        # menos). FAST-LIO gira con la IMU del L1: con poca pared a la vista, un error de escala es rumbo que se corre al girar
        A = np.stack([np.interp(rej + atraso, tb, gb[:, i]) for i in range(3)], 1)[mov] @ R.T
        den = float((A * A).sum())
        escala = float((B[mov] * A).sum() / den) if den > 1e-9 else 1.0
        eje = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        nn = np.linalg.norm(eje)
        # 31/10: excitacion = cuanto se movio en un SEGUNDO eje (0 = un solo eje: la rotacion alrededor de ese eje no se
        # ve); y R completa para la autocalibracion (autocalib.ConsensoIMU)
        ev = np.linalg.eigvalsh(B[mov].T @ B[mov] / int(mov.sum()))
        exc = float(math.sqrt(max(ev[1], 0.0) / max(ev[2], 1e-12)))
        self.resultado = {"atraso_ms": round(1000 * atraso, 1), "correlacion": round(float(mejor), 3),
                          "rot_grados": round(angulo_rot(R), 1),
                          "eje": [round(float(v), 2) for v in (eje / nn if nn > 1e-9 else eje)],
                          "residuo": round(res, 3), "excitacion": round(exc, 3), "escala_giro": round(escala, 4),
                          "R": [round(float(v), 6) for v in R.ravel()]}
        return self.resultado
