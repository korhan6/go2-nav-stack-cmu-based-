"""Autocalibracion en vivo. No usa ROS (se prueba con pruebas/prueba_autocalib.py). La usan go2_patas y go2_sensores.

Mientras el perro camina se van midiendo y ajustando despacio, y con limites, cuatro cosas:
  1. La escala de las patas: la velocidad de Unitree contra la del SLAM, una por eje (adelante, de lado, giro).
     Si las patas y el SLAM dejan de coincidir (resbala, lo empujan, lo levantan) no se aprende de eso.
  2. La rotacion de la IMU del L1 contra la del cuerpo. Solo se ve moviendose en 2 ejes o mas. Tope 6 grados.
  3. El atraso de la IMU del cuerpo contra la del L1. Tope 0.25 s.
  4. El montaje del L1: con el perro quieto, el piso que ve el L1 contra la vertical de la IMU del cuerpo.
     Corrige rolido y cabeceo. Tope 1.5 grados alrededor de 'go2v2 calibrar-lidar'.

Se guarda solo en ~/.go2_v2/autocalib.yaml y autocalib_sensores.yaml y se carga al lanzar.
'go2v2 autocalib' muestra como va; 'go2v2 autocalib borrar' empieza de cero.
"""
import math
import os

import numpy as np


# Rotaciones

def skew(w):
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def exp_so3(w):
    """De un vector (eje por angulo) a una matriz de rotacion."""
    w = np.asarray(w, np.float64)
    angulo = float(np.linalg.norm(w))
    if angulo < 1e-12:
        return np.eye(3) + skew(w)
    K = skew(w / angulo)
    return np.eye(3) + math.sin(angulo) * K + (1.0 - math.cos(angulo)) * (K @ K)


def log_so3(R):
    """De una matriz de rotacion a un vector (eje por angulo)."""
    R = np.asarray(R, np.float64)
    coseno = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    angulo = math.acos(coseno)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if angulo < 1e-9:
        return v / 2.0
    return angulo / (2.0 * math.sin(angulo)) * v


def angulo_grados(R):
    return math.degrees(float(np.linalg.norm(log_so3(R))))


def ortonormal(R):
    """La rotacion de verdad mas cercana a R."""
    U, _, Vt = np.linalg.svd(np.asarray(R, np.float64))
    M = U @ Vt
    if np.linalg.det(M) < 0:
        U[:, -1] *= -1
        M = U @ Vt
    return M


def acercar(R, R_obj, frac, max_rad):
    """Mueve R hacia R_obj una fraccion del camino, sin pasarse de max_rad."""
    diferencia = log_so3(R_obj @ R.T)
    distancia = float(np.linalg.norm(diferencia))
    paso = min(frac * distancia, max_rad)
    if distancia < 1e-12:
        return R.copy()
    return ortonormal(exp_so3(diferencia / distancia * paso) @ R)


def acotar(R, R_ref, max_rad):
    """R, pero sin alejarse mas de max_rad de R_ref."""
    diferencia = log_so3(R @ R_ref.T)
    distancia = float(np.linalg.norm(diferencia))
    if distancia <= max_rad:
        return R
    return ortonormal(exp_so3(diferencia / distancia * max_rad) @ R_ref)


# 1. Escala de las patas

class EscalaPatas(object):
    """Encargada de medir cuanto hay que multiplicar la velocidad de Unitree para que coincida con el SLAM.
    slam() recibe la pose del L1, patas() la velocidad del centro del cuerpo y calidad() cuantos puntos encajan."""

    EJES = ("x", "y", "w")

    def __init__(self, ventana=0.4, retardo=0.15, sensor_x=0.3, v_min=0.12, w_min=0.25, ef_min=120,
                 tau=240.0, n_conf=(25, 15, 15), k_lim=(0.4, 3.0), res_max=0.12, res_rel=0.25, k0=None):
        self.ventana = ventana
        self.retardo = retardo              # se espera esto antes de mirar una ventana, la pose llega tarde
        self.sx = sensor_x
        self.v_min, self.w_min = v_min, w_min
        self.ef_min = ef_min
        self.tau = tau                      # cuanto tarda en olvidar (si cambia el piso, la escala se adapta)
        self.n_conf = dict(zip(self.EJES, n_conf))
        self.k_lim = k_lim
        self.res_max, self.res_rel = res_max, res_rel
        self.poses = []                     # (t, x, y, rumbo)
        self.vels = []                      # (t, vx, vy, giro)
        self.ef = []                        # (t, puntos que encajan)
        # por eje: suma de patas^2, patas*slam y slam^2
        self.S = {eje: [0.0, 0.0, 0.0] for eje in self.EJES}
        self.n = {eje: 0.0 for eje in self.EJES}
        self.k = {eje: (1.0 if k0 is None else float(k0.get(eje, 1.0))) for eje in self.EJES}
        self.cargada = k0 is not None
        if self.cargada:
            # la escala guardada cuenta como si ya hubiera visto n_conf ventanas: confiable desde el arranque
            for eje in self.EJES:
                peso = float(self.n_conf[eje])
                a2 = 0.25 if eje != "w" else 0.5
                self.S[eje] = [peso * a2, peso * a2 * self.k[eje], peso * a2 * self.k[eje] ** 2]
                self.n[eje] = peso
        self.rechazos = {eje: [] for eje in self.EJES}       # las ultimas 40 ventanas: 1 si no coincidia
        self.reinicios = 0
        self.res = {eje: [] for eje in self.EJES}            # diferencias recientes
        self.t_ult = None
        self.t_eval = None
        self.desacuerdo_desde = None
        self.ultimo_desacuerdo = -1e9
        self.muestras = 0
        self.descartadas = 0

    def slam(self, t, x, y, yaw):
        self.poses.append((t, x, y, yaw))

    def patas(self, t, vx, vy, wz):
        self.vels.append((t, vx, vy, wz))

    def calidad(self, t, efectivos):
        self.ef.append((t, efectivos))

    def _recortar(self, t):
        desde = t - 3.0
        self.poses = [p for p in self.poses if p[0] >= desde]
        self.vels = [v for v in self.vels if v[0] >= desde]
        self.ef = [e for e in self.ef if e[0] >= desde - 2.0]

    def _vel_slam(self, a, b):
        """La velocidad del centro del cuerpo segun el SLAM entre a y b, en los ejes del cuerpo."""
        poses = [p for p in self.poses if a <= p[0] <= b]
        if len(poses) < 4:
            return None
        poses = np.array(poses)
        t = poses[:, 0] - poses[:, 0].mean()
        if float(t.max() - t.min()) < 0.6 * self.ventana:
            return None
        rumbo = np.unwrap(poses[:, 3])
        A = np.c_[t, np.ones(len(t))]
        recta_x = np.linalg.lstsq(A, poses[:, 1], rcond=None)[0]
        recta_y = np.linalg.lstsq(A, poses[:, 2], rcond=None)[0]
        recta_rumbo = np.linalg.lstsq(A, rumbo, rcond=None)[0]
        vx_mundo, vy_mundo, giro = recta_x[0], recta_y[0], recta_rumbo[0]
        rumbo_medio = float(np.mean(rumbo))
        c, s = math.cos(rumbo_medio), math.sin(rumbo_medio)
        vx = c * vx_mundo + s * vy_mundo
        vy = -s * vx_mundo + c * vy_mundo
        # el L1 esta adelante del centro: al girar se mueve de costado
        vy -= self.sx * giro
        return vx, vy, giro

    def _vel_patas(self, a, b):
        """La velocidad promedio de las patas entre a y b, solo si camino parejo."""
        vels = [v for v in self.vels if a <= v[0] <= b]
        if len(vels) < 5:
            return None
        vels = np.array(vels)[:, 1:]
        if np.any(vels.std(0) > np.array([0.12, 0.10, 0.25])):
            return None                     # arranco, freno o cambio de direccion
        return vels.mean(0)

    def _ef_ok(self, a, b):
        puntos = [e[1] for e in self.ef if a - 0.5 <= e[0] <= b + 0.5]
        return len(puntos) > 0 and min(puntos) >= self.ef_min

    def paso(self, t):
        """Se llama unas 5 veces por segundo. Si hay una ventana nueva completa, aprende de ella."""
        self._recortar(t)
        hasta = t - self.retardo
        desde = hasta - self.ventana
        if self.t_eval is not None and desde < self.t_eval:
            return
        self.t_eval = hasta
        vel_patas = self._vel_patas(desde, hasta)
        vel_slam = self._vel_slam(desde, hasta)
        if vel_patas is None or vel_slam is None or not self._ef_ok(desde, hasta):
            return
        dt = 0.0 if self.t_ult is None else min(max(hasta - self.t_ult, 0.0), 2.0)
        self.t_ult = hasta
        olvido = math.exp(-dt / self.tau)
        aprendio = False
        no_coincide = False
        for i, eje in enumerate(self.EJES):
            pata, slam = float(vel_patas[i]), float(vel_slam[i])
            umbral = self.w_min if eje == "w" else self.v_min
            if abs(pata) < umbral:
                continue
            # tienen que ir para el mismo lado y con una escala posible (un salto del SLAM da cualquier cosa)
            if slam * pata <= 0 or not (self.k_lim[0] <= slam / pata <= self.k_lim[1]) or abs(slam) > (3.0 if eje == "w" else 2.0):
                no_coincide = True
                continue
            diferencia = slam - self.k[eje] * pata
            tolerancia = max(self.res_max * (2.0 if eje == "w" else 1.0), self.res_rel * abs(slam))
            rechazada = self.n[eje] >= self.n_conf[eje] and abs(diferencia) > tolerancia
            self.rechazos[eje] = (self.rechazos[eje] + [1 if rechazada else 0])[-40:]
            if rechazada:
                no_coincide = True          # resbalon, empujon o SLAM perdido: de esto no se aprende
                # si casi todo se rechaza, la escala estaba mal (otro piso, otra marcha): se mide de nuevo
                if len(self.rechazos[eje]) >= 20 and sum(self.rechazos[eje]) >= 0.7 * len(self.rechazos[eje]):
                    self.S[eje] = [0.0, 0.0, 0.0]
                    self.n[eje] = 0.0
                    self.rechazos[eje] = []
                    self.reinicios += 1
                continue
            for j in range(3):
                self.S[eje][j] *= olvido
            self.n[eje] *= olvido
            self.S[eje][0] += pata * pata
            self.S[eje][1] += pata * slam
            self.S[eje][2] += slam * slam
            self.n[eje] += 1.0
            if self.S[eje][0] > 1e-6:
                escala = self.S[eje][1] / self.S[eje][0]
                self.k[eje] = min(max(escala, self.k_lim[0]), self.k_lim[1])
            self.res[eje] = (self.res[eje] + [diferencia])[-40:]
            aprendio = True
        if no_coincide:
            self.descartadas += 1
            self.ultimo_desacuerdo = hasta
        if aprendio:
            self.muestras += 1

    def confiable(self, eje="x"):
        return self.n[eje] >= self.n_conf[eje] or self.cargada

    def rms(self, eje="x"):
        diferencias = self.res[eje]
        return float(np.sqrt(np.mean(np.square(diferencias)))) if diferencias else None

    def corregir(self, vx, vy, wz):
        """La velocidad de las patas ya multiplicada por la escala."""
        return self.k["x"] * vx, self.k["y"] * vy, self.k["w"] * wz

    def acuerdo(self, t, slam_v, patas_v):
        """True si ahora las patas (ya corregidas) y el SLAM coinciden. Se toleran 0.4 s de desacuerdo."""
        distancia = math.hypot(slam_v[0] - patas_v[0], slam_v[1] - patas_v[1])
        tolerancia = max(0.15, 0.35 * math.hypot(*slam_v))
        if distancia > tolerancia:
            self.desacuerdo_desde = self.desacuerdo_desde or t
        else:
            self.desacuerdo_desde = None
        return self.desacuerdo_desde is None or t - self.desacuerdo_desde < 0.4

    def estado(self):
        return {eje: {"k": round(self.k[eje], 3), "n": round(self.n[eje], 1),
                      "rms": None if self.rms(eje) is None else round(self.rms(eje), 3),
                      "confiable": bool(self.n[eje] >= self.n_conf[eje])} for eje in self.EJES}

    def a_dict(self):
        return {eje: float(self.k[eje]) for eje in self.EJES}


# 2 y 3. Rotacion y atraso de la IMU del L1

def excitacion(A):
    """Cuanto se movio en un segundo eje comparado con el principal. Cero = un solo eje (la rotacion no se ve)."""
    A = np.asarray(A, np.float64)
    if len(A) < 10:
        return 0.0
    valores = np.linalg.eigvalsh(A.T @ A / len(A))
    return float(math.sqrt(max(valores[1], 0.0) / max(valores[2], 1e-12)))


class ConsensoIMU(object):
    """Encargado de aceptar solo las comparaciones buenas de las dos IMU (las hace CruceIMU en patas.py)
    y decir cuanto corregir."""

    def __init__(self, corr_min=0.9, res_max=0.15, exc_min=0.15, max_grados=10.0, ganancia=0.5):
        self.corr_min, self.res_max, self.exc_min = corr_min, res_max, exc_min
        self.max_grados = max_grados
        self.ganancia = ganancia
        self.n_buenas = 0
        self.n_malas = 0
        self.ultima = None
        self.motivo = "sin medir: camina y gira"

    def medida(self, r):
        """Devuelve (rotacion a aplicar o None, atraso a corregir en segundos o None)."""
        self.ultima = r
        if r is None:
            return None, None
        if r.get("correlacion", 0) < self.corr_min:
            self.motivo = "poca coincidencia entre las IMU (%.2f): mas movimiento" % r.get("correlacion", 0)
            self.n_malas += 1
            return None, None
        atraso = r["atraso_ms"] / 1000.0
        R = r.get("R")
        if R is None or r.get("residuo", 1.0) > self.res_max:
            self.motivo = "las IMU no encajan bien (residuo %.3f)" % r.get("residuo", -1)
            self.n_malas += 1
            return None, atraso
        if r.get("excitacion", 0.0) < self.exc_min:
            # moviendose en un solo eje, la rotacion alrededor de ese eje sale cualquier cosa
            self.motivo = "solo se movio en un eje: camina (el paso balancea el cuerpo) y gira"
            return None, atraso
        R = ortonormal(np.asarray(R, np.float64).reshape(3, 3))
        grados = angulo_grados(R)
        if grados > self.max_grados:
            self.motivo = ("la IMU del L1 difiere %.0f grados de la del cuerpo: demasiado para corregir solo (avisale a "
                           "Claude)" % grados)
            self.n_malas += 1
            return None, atraso
        self.n_buenas += 1
        self.motivo = "ok (%.1f grados de diferencia)" % grados
        return exp_so3(self.ganancia * log_so3(R)), atraso


# 4. Montaje del L1 con el piso

def plano(p):
    """El plano que mejor pasa por los puntos: (normal hacia arriba, que tan disperso)."""
    centro = p.mean(0)
    _, s, Vt = np.linalg.svd(p - centro, full_matrices=False)
    normal = Vt[2]
    if normal[2] < 0:
        normal = -normal
    return normal, float(s[2] / math.sqrt(len(p)))


class MontajePiso(object):
    """Encargado de medir el montaje del L1 con el perro quieto: compara el piso de la nube con la vertical de la IMU
    del cuerpo y acumula la diferencia (rolido y cabeceo).

    El piso de cerca (0.45 a 0.7 m) el L1 lo ve en dos capas separadas unos 5 cm, asi que se usa el anillo de 0.9 a
    2.5 m. Una nube sola trae unos 60 puntos de ese piso, por eso se juntan varias nubes seguidas. Despues se hace un
    segundo ajuste solo con los puntos cerca del primero. Asi da 0.9 cm de dispersion y la misma medida cada segundo."""

    def __init__(self, anillo=(0.9, 2.5), banda=0.05, min_pts=250, res_max=0.012, tau=60.0, n_conf=20,
                 max_dif_grados=3.0, junta_s=1.0, hueco_s=0.3, recorte=0.025, min_frac=0.7):
        self.anillo, self.banda = anillo, banda
        self.min_pts, self.res_max = min_pts, res_max
        self.tau = tau
        self.n_conf = n_conf
        self.max_dif = math.radians(max_dif_grados)
        self.junta_s = junta_s              # cuantos segundos de nubes seguidas se juntan
        self.hueco_s = hueco_s              # si pasa mas que esto sin nube, se movio: se empieza de cero
        self.recorte = recorte              # el segundo ajuste usa los puntos a menos de esto del primero
        self.min_frac = min_frac            # si quedan menos que esto, el piso no es plano
        self.err = np.zeros(3)              # la rotacion que lleva el piso medido a la vertical
        self.n = 0.0
        self.t_ult = None
        self.junta = []                     # (t, puntos del piso) de las ultimas nubes
        self.motivo = "sin medir: deja el perro quieto en el piso"

    def medir(self, t, p, u, piso):
        """p es la nube en 'body', u la vertical segun la IMU del cuerpo y piso la altura del piso.
        Devuelve True si hubo una medida nueva."""
        u = np.asarray(u, np.float64)
        u = u / np.linalg.norm(u)
        p = np.asarray(p, np.float64)
        altura = p @ u
        horizontal = p - np.outer(altura, u)
        distancia = np.linalg.norm(horizontal, axis=1)
        del_piso = (distancia > self.anillo[0]) & (distancia < self.anillo[1]) & (np.abs(altura - piso) < self.banda)
        if self.junta and t - self.junta[-1][0] > self.hueco_s:
            self.junta = []                 # se movio en el medio: de nuevo
        self.junta.append((t, p[del_piso]))
        self.junta = [j for j in self.junta if t - j[0] <= self.junta_s]
        puntos = np.vstack([j[1] for j in self.junta])
        if len(puntos) < self.min_pts:
            self.motivo = "juntando piso (%d de %d puntos)" % (len(puntos), self.min_pts)
            return False
        self.junta = []
        normal, _ = plano(puntos)
        separacion = (puntos - puntos.mean(0)) @ normal
        cerca = puntos[np.abs(separacion) < self.recorte]
        if len(cerca) < max(self.min_frac * len(puntos), 3):
            self.motivo = "el piso no es plano aca (%.0f %% fuera de +-%.1f cm)" % (
                100 * (1 - len(cerca) / len(puntos)), 100 * self.recorte)
            return False
        normal, dispersion = plano(cerca)
        if dispersion > self.res_max:
            self.motivo = "el piso no es plano aca (%.1f cm)" % (100 * dispersion)
            return False
        error = np.cross(normal, u)
        seno = float(np.linalg.norm(error))
        if seno < 1e-12:
            error = np.zeros(3)
        else:
            error = error / seno * math.asin(min(1.0, seno))
        if float(np.linalg.norm(error)) > self.max_dif:
            self.motivo = "el piso esta inclinado %.1f grados (rampa?): no cuenta" % math.degrees(np.linalg.norm(error))
            return False
        dt = 0.1 if self.t_ult is None else min(max(t - self.t_ult, 0.0), 1.0)
        self.t_ult = t
        # al principio promedia todo; ya confiable, olvida despacio
        peso = dt / (self.tau + dt) if self.n >= self.n_conf else 1.0 / (self.n + 1.0)
        self.err = self.err + peso * (error - self.err)
        self.n += 1.0
        self.motivo = "ok"
        return True

    def confiable(self):
        return self.n >= self.n_conf

    def correccion(self):
        """La rotacion que hay que aplicarle a la nube para que el piso quede derecho."""
        return exp_so3(self.err)

    def grados(self):
        """(rolido, cabeceo) del error que queda, en grados."""
        return math.degrees(self.err[0]), math.degrees(self.err[1])


# Archivos

def guardar(ruta, d, cabecera=""):
    """Guarda un yaml simple (numeros, listas de numeros o texto). Escribe aparte y despues reemplaza."""
    temporal = ruta + ".tmp"
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    with open(temporal, "w") as f:
        if cabecera:
            for linea in cabecera.strip().splitlines():
                f.write("# %s\n" % linea)
        for clave, valor in d.items():
            if isinstance(valor, (list, tuple, np.ndarray)):
                f.write("%s: [%s]\n" % (clave, ", ".join("%.6f" % float(x) for x in np.asarray(valor).ravel())))
            elif isinstance(valor, str):
                f.write("%s: %s\n" % (clave, valor))
            else:
                f.write("%s: %.6f\n" % (clave, float(valor)))
    os.replace(temporal, ruta)


def leer(ruta):
    """Lee lo que escribe guardar(). Devuelve un dict, o None si no hay archivo."""
    try:
        datos = {}
        with open(ruta) as f:
            for linea in f:
                linea = linea.split("#")[0].strip()
                if not linea or ":" not in linea:
                    continue
                clave, valor = linea.split(":", 1)
                valor = valor.strip()
                if valor.startswith("["):
                    datos[clave.strip()] = [float(x) for x in valor.strip("[]").split(",") if x.strip()]
                else:
                    try:
                        datos[clave.strip()] = float(valor)
                    except ValueError:
                        datos[clave.strip()] = valor
        return datos
    except (OSError, ValueError):
        return None


# Giro en el sitio (diagnostico)

def circulo(xy):
    """El circulo que mejor pasa por los puntos: (centro, radio), o (None, None)."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    if len(xy) < 8:
        return None, None
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy ** 2).sum(axis=1)
    sol = np.linalg.lstsq(A, b, rcond=None)[0]
    radio2 = sol[2] + sol[:2] @ sol[:2]
    return (sol[:2], math.sqrt(radio2)) if radio2 > 0 else (None, None)


class GiroSitio(object):
    """Encargado de revisar cada giro en el sitio (90 grados o mas, casi sin avanzar) y decir por que el mapa se corre.
    Compara en ese giro:
      cuanto giro el SLAM contra la IMU del cuerpo,
      cuanto se movio el centro del cuerpo segun el SLAM y segun Unitree,
      que circulo hizo el L1 segun el SLAM (deberia ser unos 29 cm),
      y cuanto del giro FAST-LIO recibio la velocidad de las patas."""

    def __init__(self, sensor_x=0.3, l1_base=0.28945, w_on=0.3, v_max=0.15, quieto_s=0.8, min_grados=90.0,
                 max_s=90.0):
        self.sx, self.l1, self.w_on, self.v_max = sensor_x, l1_base, w_on, v_max
        self.quieto_s, self.min_rad, self.max_s = quieto_s, math.radians(min_grados), max_s
        self.v, self.u, self.s, self.ap = [], [], [], []   # patas, unitree, slam, aporte
        self.t_ini = None
        self.t_quieto = None
        self.ultimo = None
        self.n = 0

    def patas(self, t, vx, vy, wz):
        self.v.append((t, vx, vy, wz))

    def unitree(self, t, x, y, yaw):
        self.u.append((t, x, y, yaw))

    def slam(self, t, x, y, yaw):
        self.s.append((t, x, y, yaw))

    def aporte(self, t, usado):
        self.ap.append((t, 1.0 if usado else 0.0))

    def _recortar(self, t):
        desde = (self.t_ini - 1.0) if self.t_ini is not None else t - 2.0
        self.v = [x for x in self.v if x[0] >= desde]
        self.u = [x for x in self.u if x[0] >= desde]
        self.s = [x for x in self.s if x[0] >= desde]
        self.ap = [x for x in self.ap if x[0] >= desde]

    def paso(self, t, escala_imu=None):
        """Se llama unas 5 veces por segundo. Cuando termina un giro en el sitio devuelve el resultado."""
        self._recortar(t)
        ultimas = np.array([x[1:] for x in self.v if t - x[0] <= 0.3]) if self.v else np.zeros((0, 3))
        if len(ultimas) < 3:
            return None
        giro = abs(float(ultimas[:, 2].mean()))
        avance = float(np.hypot(ultimas[:, 0].mean(), ultimas[:, 1].mean()))
        if self.t_ini is None:
            if giro > self.w_on and avance < self.v_max:
                self.t_ini, self.t_quieto = t - 0.3, None   # empezo a girar en el sitio
            return None
        termino = avance > 0.25 or t - self.t_ini > self.max_s
        if giro < 0.1:
            self.t_quieto = self.t_quieto or t
            termino = termino or t - self.t_quieto >= self.quieto_s
        else:
            self.t_quieto = None
        if not termino:
            return None
        desde, hasta = self.t_ini - 0.2, t
        self.t_ini = None
        resultado = self.analizar(desde, hasta, escala_imu)
        if resultado is not None:
            self.ultimo = resultado
            self.n += 1
        return resultado

    def analizar(self, t0, t1, escala_imu=None):
        S = np.array([x for x in self.s if t0 <= x[0] <= t1])
        U = np.array([x for x in self.u if t0 <= x[0] <= t1])
        if len(S) < 10 or len(U) < 10:
            return None
        rumbo_slam, rumbo_unitree = np.unwrap(S[:, 3]), np.unwrap(U[:, 3])
        giro_s, giro_u = float(rumbo_slam[-1] - rumbo_slam[0]), float(rumbo_unitree[-1] - rumbo_unitree[0])
        if abs(giro_u) < self.min_rad:
            return None
        centro_slam = S[:, 1:3] - self.sx * np.c_[np.cos(rumbo_slam), np.sin(rumbo_slam)]
        mov_slam = np.hypot(*(centro_slam - centro_slam[0]).T)
        mov_unitree = np.hypot(*(U[:, 1:3] - U[0, 1:3]).T)
        # el circulo del L1 solo con la parte que gira (sin el arranque ni la parada)
        vel_giro = np.abs(np.gradient(rumbo_slam, S[:, 0]))
        _, radio = circulo(S[vel_giro > 0.2, 1:3])
        usados = [x[1] for x in self.ap if t0 <= x[0] <= t1]
        aporte = float(np.mean(usados)) if usados else None
        err = giro_s / giro_u - 1.0 if abs(giro_u) > 1e-6 else 0.0
        r = {"grados": round(math.degrees(abs(giro_u)), 0), "giro_slam_err_pct": round(100 * err, 1),
             "centro_slam_max_cm": round(100 * float(mov_slam.max()), 1),
             "centro_slam_fin_cm": round(100 * float(mov_slam[-1]), 1),
             "centro_patas_max_cm": round(100 * float(mov_unitree.max()), 1),
             "centro_patas_fin_cm": round(100 * float(mov_unitree[-1]), 1),
             "radio_l1_cm": None if radio is None else round(100 * radio, 1),
             "patas_a_fastlio_pct": None if aporte is None else round(100 * aporte, 0),
             "escala_imu_l1": None if escala_imu is None else round(float(escala_imu), 4)}
        # la causa mas probable, de la mas fuerte a la mas debil
        if r["centro_slam_max_cm"] < 5.0 and abs(err) < 0.015:
            causa = "BIEN: el SLAM giro en el sitio (no se corrio)"
        elif r["centro_patas_max_cm"] > 4.0 and r["centro_patas_max_cm"] > 0.6 * r["centro_slam_max_cm"]:
            causa = ("el perro DE VERDAD no gira sobre su centro (las patas tambien dicen %.0f cm): no es el SLAM"
                     % r["centro_patas_max_cm"])
        elif escala_imu is not None and abs(escala_imu - 1.0) > 0.015 and abs(err) > 0.01:
            causa = ("la IMU del L1 mide el giro %.1f %% %s que la del cuerpo: el rumbo del SLAM se corre al girar"
                     % (100 * abs(escala_imu - 1.0), "MENOS" if escala_imu > 1.0 else "MAS"))
        elif abs(err) >= 0.015:
            causa = ("el SLAM giro %.1f %% %s que la IMU del cuerpo (y la del L1 coincide): rumbo (tiempo de la nube / montaje "
                     "del L1)" % (100 * abs(err), "de MAS" if err > 0 else "de MENOS"))
        elif radio is not None and abs(radio - self.l1) > 0.04:
            causa = ("el L1 da un circulo de %.0f cm en vez de %.0f: no ve bien donde esta el L1 respecto del giro (brazo de "
                     "palanca: velocidad de las patas / extrinseca)" % (100 * radio, 100 * self.l1))
        else:
            causa = ("el rumbo y el circulo estan bien pero se va corriendo de a poco: deriva con poca pared a la vista "
                     "(patas a FAST-LIO %s del giro)" % ("-" if aporte is None else "%.0f %%" % (100 * aporte)))
        r["causa"] = causa
        r["texto"] = ("GIRO EN EL SITIO (%.0f grados): el SLAM movio el centro %.0f cm (termino a %.0f), las patas %.0f cm; "
                      "el SLAM giro %+.1f %% contra la IMU del cuerpo%s; circulo del L1 %s; patas a FAST-LIO %s -> %s" % (
                          r["grados"], r["centro_slam_max_cm"], r["centro_slam_fin_cm"], r["centro_patas_max_cm"],
                          r["giro_slam_err_pct"],
                          "" if escala_imu is None else " (IMU L1/cuerpo %+.1f %%)" % (100 * (1.0 / escala_imu - 1.0)),
                          "-" if radio is None else "%.0f cm" % (100 * radio),
                          "-" if aporte is None else "%.0f %%" % (100 * aporte), causa))
        return r
