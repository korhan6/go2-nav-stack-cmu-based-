"""Lo que saben las patas y la IMU del cuerpo del Go2. No usa ROS, asi que se prueba sola (pruebas/prueba_patas.py).
Lo usa el nodo go2_patas (patas_nodo.py).

Aca vive:
  - leer el /lowstate crudo (la IMU del cuerpo y la fuerza de los pies)
  - saber si el perro esta quieto (para que FAST-LIO ponga la velocidad en cero)
  - saber si hubo un golpe o una caida (para no meter esas nubes al mapa)
  - comparar la IMU del L1 con la del cuerpo (atraso y rotacion entre las dos)
  - el corte de las patas al frenar (apagado por defecto: medimos que no hacia falta)
"""
import math
import struct

import numpy as np

from . import gravedad as GR

G = 9.81

# Donde estan los pies y el tick dentro del LowState crudo (bytes CDR). Medido serializando un LowState de verdad.
OFS_PIE = 1084
OFS_TICK = 1100
LARGO_MIN = OFS_TICK + 4


def leer_lowstate(datos):
    """Saca de los bytes del LowState la IMU del cuerpo, el tick y la fuerza de los pies. None si viene raro."""
    if datos is None or len(datos) < GR.OFS_RPY + 12:
        return None
    imu = GR.imu_de_lowstate(datos)
    if imu is None:
        return None
    arriba, rpy, giro = imu
    acel = struct.unpack_from("<3f", datos, GR.OFS_ACEL)
    if not all(math.isfinite(v) for v in acel):
        return None
    lectura = {"arriba": arriba, "rpy": rpy, "giro": np.array(giro, np.float64), "acel": np.array(acel, np.float64),
               "tick": None, "pies": None}
    if len(datos) >= LARGO_MIN:
        lectura["tick"] = struct.unpack_from("<I", datos, OFS_TICK)[0]
        lectura["pies"] = struct.unpack_from("<4h", datos, OFS_PIE)
    return lectura


def vel_cuerpo(vel, quat_wxyz=None):
    """La velocidad de /sportmodestate ya viene en los ejes del cuerpo, asi que no se gira.
    Lo medimos el 04/11: contra la posicion de Unitree da 0.998 de correlacion y contra los angulos de las patas 0.957.
    Antes la girabamos con el rumbo y le llegaba a FAST-LIO apuntando para otro lado.
    quat_wxyz ya no se usa, queda para no cambiar las llamadas."""
    v = np.asarray(vel, np.float64).reshape(3)
    if not np.all(np.isfinite(v)):
        return None
    return v.copy()


class Quietud(object):
    """Dice si el perro esta quieto. FAST-LIO usa esto para poner la velocidad en cero.
    Todo tiene que cumplirse durante 'quieto_s' segundos, y se suelta apenas algo deja de cumplirse."""

    def __init__(self, giro_max=0.08, acel_max=0.6, vel_max=0.05, giro_patas_max=0.08, quieto_s=0.3,
                 tau=0.08, orden_s=0.5, pies_frac=0.4, edad_sport=0.3):
        self.giro_max = giro_max              # rad/s de la IMU del cuerpo (suavizada)
        self.acel_max = acel_max              # m/s2 de diferencia con la gravedad
        self.vel_max = vel_max                # m/s segun Unitree
        self.giro_patas_max = giro_patas_max  # rad/s segun Unitree
        self.quieto_s = quieto_s
        self.tau = tau                        # que tan rapido se suaviza la IMU
        self.orden_s = orden_s                # segundos desde la ultima orden de caminar
        self.pies_frac = pies_frac            # si la fuerza en los pies baja de esto x la normal, lo levantaron
        self.edad_sport = edad_sport          # un dato de Unitree mas viejo que esto no cuenta
        self.g_lp = None                      # giro suavizado
        self.a_lp = None                      # aceleracion suavizada
        self.grav = None                      # la gravedad vista desde el cuerpo (cambia lento)
        self.t = None
        self.t_ok = None                      # desde cuando todo se cumple
        self.quieto = False
        self.motivo = "arrancando"
        self.sport = None                     # lo ultimo de Unitree: (hora, velocidad, giro, fuerza en los pies)
        self.t_orden = -1e9
        self.base_pies = None                 # fuerza normal en los pies con el perro parado (se aprende sola)
        self.muestras_pies = []

    def orden(self, t, vx, vy, wz):
        """Llega una orden de caminar."""
        if abs(vx) > 0.02 or abs(vy) > 0.02 or abs(wz) > 0.02:
            self.t_orden = t

    def deporte(self, t, vel, yaw_speed, pies):
        """Llega /sportmodestate: velocidad, giro y fuerza de los pies."""
        rapidez = float(np.linalg.norm(np.asarray(vel, np.float64)))
        fuerza = None if pies is None else float(sum(max(0, int(p)) for p in pies))
        self.sport = (t, rapidez, abs(float(yaw_speed)), fuerza)

    def imu(self, t, giro, acel):
        """Llega la IMU del cuerpo. La aceleracion se compara contra la gravedad como vector, asi un empujon de
        costado se nota aunque casi no cambie el tamano de la aceleracion."""
        giro_ahora = float(np.linalg.norm(giro))
        acel = np.asarray(acel, np.float64)
        if self.t is None:
            self.grav = acel.copy()
            acel_ahora = 0.0
            self.g_lp, self.a_lp = giro_ahora, acel_ahora
        else:
            dt = min(max(t - self.t, 0.0), 0.05)
            acel_ahora = float(np.linalg.norm(acel - self.grav))
            k = dt / (self.tau + dt)
            self.g_lp += k * (giro_ahora - self.g_lp)
            self.a_lp += k * (acel_ahora - self.a_lp)
            self.grav += dt / (0.5 + dt) * (acel - self.grav)
        self.t = t
        return self.evaluar(t, giro_ahora, acel_ahora)

    def evaluar(self, t, g_inst=0.0, a_inst=0.0):
        """Revisa todo y decide si esta quieto."""
        por_que_no = None
        if self.g_lp is None:
            por_que_no = "sin IMU del cuerpo"
        elif self.g_lp > self.giro_max or g_inst > 4 * self.giro_max:
            por_que_no = "gira (%.2f rad/s)" % self.g_lp
        elif self.a_lp > self.acel_max or a_inst > 4 * self.acel_max:
            por_que_no = "acelera (%.1f m/s2)" % self.a_lp
        elif t - self.t_orden < self.orden_s:
            por_que_no = "orden de caminar"
        elif self.sport is not None and t - self.sport[0] < self.edad_sport:
            _, rapidez, giro, fuerza = self.sport
            if rapidez > self.vel_max or giro > self.giro_patas_max:
                por_que_no = "las patas dicen que se mueve (%.2f m/s)" % rapidez
            elif fuerza is not None and self.base_pies is not None and fuerza < self.pies_frac * self.base_pies:
                por_que_no = "patas sin apoyo (levantado?)"
        if por_que_no is not None:
            self.t_ok = None
            self.quieto = False
            self.motivo = por_que_no
            return False
        if self.t_ok is None:
            self.t_ok = t
        self.quieto = t - self.t_ok >= self.quieto_s
        self.motivo = "quieto" if self.quieto else "casi quieto"
        if self.quieto and self.sport is not None and self.sport[3] is not None and self.sport[3] > 0:
            # aprendemos cuanta fuerza hacen los pies parado, para darnos cuenta si lo levantan
            self.muestras_pies.append(self.sport[3])
            self.muestras_pies = self.muestras_pies[-500:]
            if len(self.muestras_pies) >= 50:
                self.base_pies = float(np.median(self.muestras_pies))
        return self.quieto


class Golpe(object):
    """Detecta golpes, caidas o el perro de costado. Mientras dura (y 'retencion' segundos despues) las nubes no van
    al mapa. Los umbrales son altos para que caminar, trotar o subir escaleras no cuenten."""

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
            sacudon = float(np.linalg.norm(acel - self.grav))
            self.a_lp += dt / (self.tau + dt) * (sacudon - self.a_lp)
            self.grav += dt / (0.5 + dt) * (acel - self.grav)
        self.t = t
        que_paso = None
        if self.a_lp > self.acel_max:
            que_paso = "golpe (%.1f m/s2)" % self.a_lp
        elif float(np.linalg.norm(giro)) > self.giro_max:
            que_paso = "giro brusco (%.1f rad/s)" % float(np.linalg.norm(giro))
        elif rpy is not None and (abs(rpy[0]) > self.incl or abs(rpy[1]) > self.incl):
            que_paso = "inclinado %.0f / %.0f grados (caido?)" % (math.degrees(rpy[0]), math.degrees(rpy[1]))
        if que_paso is not None:
            self.t_golpe = t
            self.motivo = que_paso
        return self.ok(t)

    def ok(self, t):
        """True si ya paso el golpe."""
        return t - self.t_golpe > self.retencion


def _procrustes(A, B):
    """La rotacion R que mejor lleva los vectores de A a los de B."""
    U, _, Vt = np.linalg.svd(A.T @ B)
    signo = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1.0, 1.0, signo]) @ U.T


def angulo_rot(R):
    """Cuantos grados gira una matriz de rotacion."""
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))))


class CruceIMU(object):
    """Compara la IMU del L1 con la del cuerpo. Primero busca el atraso entre las dos (usando cuanto gira cada una,
    que no depende de los ejes) y despues, ya alineadas en el tiempo, la rotacion entre ellas."""

    def __init__(self, ventana=20.0, hz=200.0, atraso_max=0.25, min_giro=0.3):
        self.ventana = ventana        # segundos de datos que se guardan
        self.hz = hz                  # a cuantos Hz se comparan
        self.atraso_max = atraso_max  # atraso maximo que se busca
        self.min_giro = min_giro      # si casi no gira, no hay con que medir
        self.a = []                   # (hora, giro) de la IMU del cuerpo
        self.b = []                   # (hora, giro) de la IMU del L1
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
        horas_cuerpo = np.array([x[0] for x in self.a])
        giros_cuerpo = np.array([x[1] for x in self.a])
        horas_l1 = np.array([x[0] for x in self.b])
        giros_l1 = np.array([x[1] for x in self.b])
        desde = max(horas_cuerpo[0], horas_l1[0]) + self.atraso_max
        hasta = min(horas_cuerpo[-1], horas_l1[-1]) - self.atraso_max
        if hasta - desde < 5.0:
            return None
        horas = np.arange(desde, hasta, 1.0 / self.hz)
        cuanto_gira_cuerpo = np.interp(horas, horas_cuerpo, np.linalg.norm(giros_cuerpo, axis=1))
        if float(np.sqrt(np.mean(cuanto_gira_cuerpo ** 2))) < self.min_giro:
            return None  # esta quieto, no hay con que medir

        # 1) el atraso grueso: donde mas se parecen las dos curvas de giro
        mejor_parecido, mejor_paso = -2.0, 0
        pasos = int(self.atraso_max * self.hz)
        cuanto_gira_l1 = np.linalg.norm(giros_l1, axis=1)
        for paso in range(-pasos, pasos + 1):
            otra = np.interp(horas + paso / self.hz, horas_l1, cuanto_gira_l1)
            parecido = np.corrcoef(cuanto_gira_cuerpo, otra)[0, 1]
            if np.isfinite(parecido) and parecido > mejor_parecido:
                mejor_parecido, mejor_paso = parecido, paso
        atraso = mejor_paso / self.hz  # el L1 llega 'atraso' segundos despues que el cuerpo

        cuerpo3 = np.stack([np.interp(horas, horas_cuerpo, giros_cuerpo[:, i]) for i in range(3)], 1)
        se_mueve = np.linalg.norm(cuerpo3, axis=1) > 0.15
        if se_mueve.sum() < 300:
            return None

        def que_tan_bien(atraso_prueba):
            l1_3 = np.stack([np.interp(horas + atraso_prueba, horas_l1, giros_l1[:, i]) for i in range(3)], 1)
            R = _procrustes(l1_3[se_mueve], cuerpo3[se_mueve])
            error = float(np.sqrt(((cuerpo3[se_mueve] - l1_3[se_mueve] @ R.T) ** 2).mean()))
            return error, R

        # 2) el atraso fino, de a medio milisegundo. Al caminar, unos ms de error en el tiempo se confunden con
        # un par de grados de rotacion
        pruebas = atraso + np.arange(-6.0, 6.01, 0.5) * 1e-3
        errores = [que_tan_bien(d)[0] for d in pruebas]
        i = int(np.argmin(errores))
        if 0 < i < len(pruebas) - 1:
            antes, aca, despues = errores[i - 1], errores[i], errores[i + 1]
            curva = antes - 2 * aca + despues
            atraso = float(pruebas[i] + (0.5 * (antes - despues) / curva if curva > 1e-12 else 0.0) * 0.5e-3)
        else:
            atraso = float(pruebas[i])
        error, R = que_tan_bien(atraso)

        # 3) la escala del giro: cuanto mide el cuerpo por cada grado que mide el L1
        l1_girado = np.stack([np.interp(horas + atraso, horas_l1, giros_l1[:, i]) for i in range(3)], 1)[se_mueve] @ R.T
        total = float((l1_girado * l1_girado).sum())
        escala = float((cuerpo3[se_mueve] * l1_girado).sum() / total) if total > 1e-9 else 1.0
        eje = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        largo_eje = np.linalg.norm(eje)

        # cuanto se movio en un segundo eje. Si giro en un solo eje, la rotacion alrededor de ese eje no se ve
        valores = np.linalg.eigvalsh(cuerpo3[se_mueve].T @ cuerpo3[se_mueve] / int(se_mueve.sum()))
        excitacion = float(math.sqrt(max(valores[1], 0.0) / max(valores[2], 1e-12)))
        self.resultado = {"atraso_ms": round(1000 * atraso, 1), "correlacion": round(float(mejor_parecido), 3),
                          "rot_grados": round(angulo_rot(R), 1),
                          "eje": [round(float(v), 2) for v in (eje / largo_eje if largo_eje > 1e-9 else eje)],
                          "residuo": round(error, 3), "excitacion": round(excitacion, 3),
                          "escala_giro": round(escala, 4), "R": [round(float(v), 6) for v in R.ravel()]}
        return self.resultado


class Frenada(object):
    """Al frenar o dejar de girar, deja de mandar la velocidad de las patas a FAST-LIO por un ratito.
    Apagado por defecto: creiamos que la velocidad de Unitree llegaba tarde, y despues medimos que no.
    Se mira la orden (que se sabe antes que las patas): si baja a menos de la mitad, cambia de sentido, llega un
    StopMove o deja de llegar, las patas se callan 'sostener_s' segundos. Arrancar no corta nada."""

    def __init__(self, ventana_s=0.3, caida=0.12, caida_giro=0.2, sostener_s=0.6, sin_orden_s=0.3):
        self.ventana_s = ventana_s      # contra cuantos segundos de ordenes se compara
        self.caida = caida              # m/s que tiene que bajar la orden para contar como frenada
        self.caida_giro = caida_giro    # rad/s que tiene que bajar el giro
        self.sostener_s = sostener_s    # segundos sin patas despues de frenar
        self.sin_orden_s = sin_orden_s  # si una orden de moverse deja de llegar este tiempo, cuenta como frenada
        self.ordenes = []               # (hora, vx, vy, wz) de las ultimas ordenes
        self.t_frena = -1e9
        self.t_orden = -1e9
        self.moviendo = False
        self.n = 0                      # cuantas frenadas van
        self.motivo = ""

    def _frena(self, t, motivo):
        if t - self.t_frena > self.sostener_s:
            self.n += 1
        self.t_frena = t
        self.motivo = motivo

    def orden(self, t, vx, vy, wz):
        """Llega una orden Move (m/s, m/s, rad/s)."""
        self.ordenes = [o for o in self.ordenes if t - o[0] <= self.ventana_s]
        rapidez = math.hypot(vx, vy)
        # solo cuenta si de verdad para (queda a menos de la mitad): con el control el pulgar sube y baja todo el rato
        for _, vx_antes, vy_antes, wz_antes in self.ordenes:
            rapidez_antes = math.hypot(vx_antes, vy_antes)
            if (rapidez_antes - rapidez > self.caida and rapidez < 0.5 * rapidez_antes) or \
                    (rapidez_antes > self.caida and vx_antes * vx + vy_antes * vy < 0.0):
                self._frena(t, "frena (%.2f -> %.2f m/s)" % (rapidez_antes, rapidez))
                break
            if (abs(wz_antes) - abs(wz) > self.caida_giro and abs(wz) < 0.5 * abs(wz_antes)) or \
                    (abs(wz_antes) > self.caida_giro and wz_antes * wz < 0.0):
                self._frena(t, "deja de girar (%.2f -> %.2f rad/s)" % (wz_antes, wz))
                break
        self.ordenes.append((t, vx, vy, wz))
        self.t_orden = t
        self.moviendo = abs(vx) > 0.02 or abs(vy) > 0.02 or abs(wz) > 0.02

    def parar(self, t):
        """Llega un StopMove (o algo que para al perro)."""
        if self.moviendo or any(abs(o[1]) > 0.02 or abs(o[2]) > 0.02 or abs(o[3]) > 0.02 for o in self.ordenes):
            self._frena(t, "StopMove")
        self.ordenes, self.moviendo = [], False

    def activa(self, t):
        """True = ahora no hay que mandarle las patas a FAST-LIO."""
        if self.moviendo and t - self.t_orden > self.sin_orden_s:
            self._frena(self.t_orden + self.sin_orden_s, "la orden dejo de llegar")
            self.ordenes, self.moviendo = [], False
        return t - self.t_frena < self.sostener_s


class GuardiaOdom(object):
    """09/11 (Korhan: "el mapa se deslizo por culpa de la odometria del perro, el mapa se tenia que quedar estatico").
    Desde el 05/11 FAST-LIO usa la odometria de Unitree (/go2/odom_unitree) como BASE del movimiento, con mucha confianza
    (odom_sigma_xy 5 mm por barrido) y el lidar corrige de a poco; ademas la velocidad de las patas va siempre (patas_siempre).
    Si las patas MIENTEN, el SLAM las sigue y el mapa se corre. Pasa cuando:
      - la odometria de Unitree SALTA (el perro se cae / se echa / se reinicia el modo deporte: la posicion vuelve a ~0):
        un salto de metros en un mensaje se tomaba como movimiento de verdad
      - el perro esta inclinado (en el borde de una escalera, bajando, tropezando): las patas patinan o pisan en el aire
      - hubo un golpe o caida
      - la maniobra de escalera esta activa
      - patina: Unitree dice que se movio y el lidar (la pose de FAST-LIO) no, o al reves
    En esos casos esto dice 'no confiable' por un rato: go2_patas DEJA DE MANDAR /go2/odom_unitree y /go2/vel_patas_slam y
    FAST-LIO sigue SOLO con el lidar (el parche ya hace eso cuando no llegan: no usa la odometria y al volver toma la base
    de nuevo, sin arrastrar el salto). En un salto o patinada tambien pausa el mapa (mapa_ok) para no meter nubes corridas.
    Sin ROS: pruebas/prueba_guardia_odom.py."""

    def __init__(self, salto_m=0.15, salto_yaw=0.35, inclinacion_max=12.0, espera_s=2.0, ventana_s=1.0,
                 patina_m=0.15, patina_frac=0.4, golpe_espera_s=2.0, mapa_pausa_s=2.0):
        self.salto_m, self.salto_yaw = float(salto_m), float(salto_yaw)
        self.incl_max = math.radians(float(inclinacion_max))
        self.espera_s = float(espera_s)
        self.ventana_s = float(ventana_s)
        self.patina_m, self.patina_frac = float(patina_m), float(patina_frac)
        self.golpe_espera_s = float(golpe_espera_s)
        self.mapa_pausa_s = float(mapa_pausa_s)
        self.ult_u = None              # (t, x, y, yaw) ultimo de Unitree
        self.hist_u = []               # (t, x, y)
        self.hist_s = []               # (t, x, y) pose del SLAM
        self.hasta = -1e9              # no confiable hasta esta hora
        self.mapa_hasta = -1e9         # mapa en pausa hasta esta hora
        self.motivo = ""
        self.escalera = False
        self.incl = (0.0, 0.0)
        self.n = {"saltos": 0, "inclinado": 0, "patina": 0, "golpe": 0, "escalera": 0}

    def _cortar(self, t, motivo, clave, mapa=False, s=None):
        nuevo = t >= self.hasta
        self.hasta = max(self.hasta, t + (self.espera_s if s is None else s))
        if mapa:
            self.mapa_hasta = max(self.mapa_hasta, t + self.mapa_pausa_s)
        if nuevo:
            self.n[clave] += 1
        self.motivo = motivo
        # lo de antes del corte no se compara con lo de despues
        self.hist_u, self.hist_s = [], []
        return nuevo

    def unitree(self, t, x, y, yaw):
        """Odometria de Unitree. Devuelve el motivo si es un SALTO (reinicio / caida), si no None."""
        motivo = None
        if self.ult_u is not None:
            t0, x0, y0, a0 = self.ult_u
            dt = max(t - t0, 1e-3)
            d = math.hypot(x - x0, y - y0)
            da = abs(math.atan2(math.sin(yaw - a0), math.cos(yaw - a0)))
            # 60 Hz: 15 cm en un mensaje = 9 m/s. Con un hueco de datos se permite lo que da 2.5 m/s
            if d > max(self.salto_m, 2.5 * dt) or da > max(self.salto_yaw, 4.0 * dt):
                motivo = "la odometria de Unitree salto %.2f m / %.0f grados (reinicio o caida)" % (d, math.degrees(da))
                self._cortar(t, motivo, "saltos", mapa=True)
        self.ult_u = (t, x, y, yaw)
        self.hist_u.append((t, x, y))
        self._patina(t)
        return motivo

    def slam(self, t, x, y):
        self.hist_s.append((t, x, y))
        self._patina(t)

    def inclinacion(self, t, roll, pitch):
        self.incl = (roll, pitch)
        if abs(roll) > self.incl_max or abs(pitch) > self.incl_max:
            self._cortar(t, "inclinado %.0f / %.0f grados (escalon, borde o tropezon)" % (
                math.degrees(roll), math.degrees(pitch)), "inclinado", s=1.0)

    def golpe(self, t):
        self._cortar(t, "golpe o caida", "golpe", mapa=True, s=self.golpe_espera_s)

    def maniobra_escalera(self, t, activa):
        self.escalera = bool(activa)
        if activa:
            self._cortar(t, "maniobra de escalera", "escalera", s=1.0)

    def _patina(self, t):
        for h in (self.hist_u, self.hist_s):
            while h and t - h[0][0] > self.ventana_s + 0.5:
                h.pop(0)
        if len(self.hist_u) < 5 or len(self.hist_s) < 3:
            return
        if self.hist_u[-1][0] - self.hist_u[0][0] < self.ventana_s or self.hist_s[-1][0] - self.hist_s[0][0] < self.ventana_s:
            return
        du = math.hypot(self.hist_u[-1][1] - self.hist_u[0][1], self.hist_u[-1][2] - self.hist_u[0][2])
        ds = math.hypot(self.hist_s[-1][1] - self.hist_s[0][1], self.hist_s[-1][2] - self.hist_s[0][2])
        if du > self.patina_m and ds < self.patina_frac * du:
            self._cortar(t, "PATINA: Unitree dice %.2f m en %.1f s y el lidar %.2f m" % (du, self.ventana_s, ds),
                         "patina", mapa=True)
        # 09/11 noche: NO se corta cuando el lidar se mueve MAS que las patas ("lo movieron"): en los giros en el sitio
        # eso es justo el SLAM derrapando (GIRO EN EL SITIO: SLAM 36-71 cm, patas 8-46 cm) y ahi las patas son las que
        # tienen razon; cortarlas dejaba al SLAM solo y el mapa se roto (exploracion de las 20:03)

    def confiable(self, t):
        return t >= self.hasta and not self.escalera

    def mapa_ok(self, t):
        return t >= self.mapa_hasta
