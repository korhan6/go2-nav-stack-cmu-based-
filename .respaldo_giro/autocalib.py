"""AUTOCALIBRACION EN VIVO (31/10). Sin ROS: se prueba sola (pruebas/prueba_autocalib.py). La usan go2_patas y go2_sensores.

Mientras el perro camina (manejado o solo) se miden y se AJUSTAN EN VIVO, con limites y despacio, los numeros que antes
habia que adivinar o medir aparte:

  1) ESCALA DE LAS PATAS (go2_patas). La velocidad que da Unitree (/sportmodestate) contra la del SLAM, en ventanas de
     0.4 s caminando parejo, con el SLAM bien agarrado (muchos puntos que encajan). Una escala por eje: adelante, de lado
     y giro (la v1 tuvo que multiplicar por 1.84 a mano). Con la escala CONFIABLE, go2_patas le pasa a FAST-LIO la
     velocidad ya corregida (/go2/vel_patas_slam): ayuda en pasillos, donde el lidar no ve el avance. Si las patas y el
     SLAM dejan de coincidir (resbala en el porcelanato, lo empujan, lo levantan) se corta ese aporte hasta que vuelvan.
  2) ROTACION DE LA IMU DEL L1 (go2_sensores, con la medida de go2_patas). La IMU del L1 ya girada al cuerpo se compara
     con la IMU del CUERPO (giroscopios, con el tiempo alineado): lo que sobre es error de la rotacion y se corrige de a
     poco (lazo cerrado: la medida siguiente sale sobre la IMU ya corregida). Solo con movimiento en 2+ ejes (con un
     solo eje esa rotacion no se puede ver), tope 6 grados de la nominal (medida 3 veces).
  3) ATRASO de la IMU del cuerpo respecto del L1 (go2_patas): sus sellos se corren (lo usa imu:=cuerpo; tope 0.25 s).
  4) MONTAJE DEL L1 (go2_sensores): con el perro QUIETO, el piso que ve el L1 contra la vertical de la IMU del cuerpo.
     Corrige rolido y cabeceo (el rumbo no se ve con el piso). Los pisos de una casa estan nivelados en +-0.3 grados:
     promediado en muchos lugares queda el montaje. Tope 1.5 grados alrededor de 'go2v2 calibrar-lidar'.

Todo se GUARDA solo (~/.go2_v2/autocalib.yaml y autocalib_sensores.yaml) y se carga al lanzar: el perro arranca
calibrado y sigue afinando. 'go2v2 autocalib' muestra como va y que movimiento falta. 'go2v2 autocalib borrar' = de cero.
"""
import math
import os

import numpy as np


# ---------------------------------------------------------------------------------------------------------- rotaciones
def skew(w):
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def exp_so3(w):
    w = np.asarray(w, np.float64)
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3) + skew(w)
    K = skew(w / th)
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def log_so3(R):
    R = np.asarray(R, np.float64)
    c = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    th = math.acos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-9:
        return v / 2.0
    return th / (2.0 * math.sin(th)) * v


def angulo_grados(R):
    return math.degrees(float(np.linalg.norm(log_so3(R))))


def ortonormal(R):
    U, _, Vt = np.linalg.svd(np.asarray(R, np.float64))
    M = U @ Vt
    if np.linalg.det(M) < 0:
        U[:, -1] *= -1
        M = U @ Vt
    return M


def acercar(R, R_obj, frac, max_rad):
    """R movida hacia R_obj una fraccion 'frac' del camino, a lo sumo 'max_rad'."""
    d = log_so3(R_obj @ R.T)
    n = float(np.linalg.norm(d))
    paso = min(frac * n, max_rad)
    if n < 1e-12:
        return R.copy()
    return ortonormal(exp_so3(d / n * paso) @ R)


def acotar(R, R_ref, max_rad):
    """R pero a lo sumo 'max_rad' de R_ref."""
    d = log_so3(R @ R_ref.T)
    n = float(np.linalg.norm(d))
    if n <= max_rad:
        return R
    return ortonormal(exp_so3(d / n * max_rad) @ R_ref)


# ------------------------------------------------------------------------------------------------- 1) escala de patas
class EscalaPatas(object):
    """Escala de la velocidad de las patas (Unitree) contra el SLAM. Entradas con la hora de la laptop (s):
    slam(t, x, y, yaw) = pose del L1 (FAST-LIO); patas(t, vx, vy, wz) = velocidad del CENTRO del cuerpo en sus ejes;
    calidad(t, efectivos) = puntos que encajan en FAST-LIO."""

    EJES = ("x", "y", "w")

    def __init__(self, ventana=0.4, retardo=0.15, sensor_x=0.3, v_min=0.12, w_min=0.25, ef_min=120,
                 tau=240.0, n_conf=(25, 15, 15), k_lim=(0.4, 3.0), res_max=0.12, res_rel=0.25, k0=None):
        self.ventana = ventana
        self.retardo = retardo              # s: se espera esto antes de usar una ventana (la pose llega tarde)
        self.sx = sensor_x
        self.v_min, self.w_min = v_min, w_min
        self.ef_min = ef_min
        self.tau = tau                      # s de olvido (si cambia el piso o la marcha, la escala se adapta)
        self.n_conf = dict(zip(self.EJES, n_conf))
        self.k_lim = k_lim
        self.res_max, self.res_rel = res_max, res_rel
        self.poses = []                     # (t, x, y, yaw)
        self.vels = []                      # (t, vx, vy, wz)
        self.ef = []                        # (t, efectivos)
        self.S = {e: [0.0, 0.0, 0.0] for e in self.EJES}     # sum(w a^2), sum(w a b), sum(w b^2)  (a = patas, b = slam)
        self.n = {e: 0.0 for e in self.EJES}
        self.k = {e: (1.0 if k0 is None else float(k0.get(e, 1.0))) for e in self.EJES}
        self.cargada = k0 is not None
        if self.cargada:
            # la guardada entra como 'n_conf' ventanas ya vistas: confiable desde el arranque y lo nuevo la va afinando
            for e in self.EJES:
                w = float(self.n_conf[e])
                a2 = 0.25 if e != "w" else 0.5
                self.S[e] = [w * a2, w * a2 * self.k[e], w * a2 * self.k[e] ** 2]
                self.n[e] = w
        self.rechazos = {e: [] for e in self.EJES}           # 1 = ventana descartada por no coincidir (ultimas 40)
        self.reinicios = 0
        self.res = {e: [] for e in self.EJES}                # residuos recientes (m/s, rad/s)
        self.t_ult = None
        self.t_eval = None
        self.desacuerdo_desde = None
        self.ultimo_desacuerdo = -1e9
        self.muestras = 0
        self.descartadas = 0

    # entradas
    def slam(self, t, x, y, yaw):
        self.poses.append((t, x, y, yaw))

    def patas(self, t, vx, vy, wz):
        self.vels.append((t, vx, vy, wz))

    def calidad(self, t, efectivos):
        self.ef.append((t, efectivos))

    def _recortar(self, t):
        h = t - 3.0
        self.poses = [p for p in self.poses if p[0] >= h]
        self.vels = [v for v in self.vels if v[0] >= h]
        self.ef = [e for e in self.ef if e[0] >= h - 2.0]

    # velocidad del SLAM (centro del cuerpo, ejes del cuerpo) en [a, b]
    def _vel_slam(self, a, b):
        P = [p for p in self.poses if a <= p[0] <= b]
        if len(P) < 4:
            return None
        P = np.array(P)
        t = P[:, 0] - P[:, 0].mean()
        if float(t.max() - t.min()) < 0.6 * self.ventana:
            return None
        yaw = np.unwrap(P[:, 3])
        A = np.c_[t, np.ones(len(t))]
        cx = np.linalg.lstsq(A, P[:, 1], rcond=None)[0]
        cy = np.linalg.lstsq(A, P[:, 2], rcond=None)[0]
        cw = np.linalg.lstsq(A, yaw, rcond=None)[0]
        vxw, vyw, wz = cx[0], cy[0], cw[0]
        ym = float(np.mean(yaw))
        c, s = math.cos(ym), math.sin(ym)
        vx = c * vxw + s * vyw
        vy = -s * vxw + c * vyw
        # el L1 esta 'sx' delante del centro: girando, el L1 se mueve de costado sx * w
        vy -= self.sx * wz
        return vx, vy, wz

    def _vel_patas(self, a, b):
        V = [v for v in self.vels if a <= v[0] <= b]
        if len(V) < 5:
            return None
        V = np.array(V)[:, 1:]
        if np.any(V.std(0) > np.array([0.12, 0.10, 0.25])):
            return None                     # no camina parejo (arranca, frena, cambia de direccion)
        return V.mean(0)

    def _ef_ok(self, a, b):
        E = [e[1] for e in self.ef if a - 0.5 <= e[0] <= b + 0.5]
        return len(E) > 0 and min(E) >= self.ef_min

    def paso(self, t):
        """Llamar ~5 Hz. Agrega una ventana si hay una nueva completa."""
        self._recortar(t)
        b = t - self.retardo
        a = b - self.ventana
        if self.t_eval is not None and a < self.t_eval:
            return
        self.t_eval = b
        vp = self._vel_patas(a, b)
        vs = self._vel_slam(a, b)
        if vp is None or vs is None or not self._ef_ok(a, b):
            return
        dt = 0.0 if self.t_ult is None else min(max(b - self.t_ult, 0.0), 2.0)
        self.t_ult = b
        olvido = math.exp(-dt / self.tau)
        alguno = False
        mal = False
        for i, e in enumerate(self.EJES):
            pa, sl = float(vp[i]), float(vs[i])
            umbral = self.w_min if e == "w" else self.v_min
            if abs(pa) < umbral:
                continue
            # cordura: mismo sentido y una escala posible (un salto del SLAM dentro de la ventana da cualquier cosa)
            if sl * pa <= 0 or not (self.k_lim[0] <= sl / pa <= self.k_lim[1]) or abs(sl) > (3.0 if e == "w" else 2.0):
                mal = True
                continue
            res = sl - self.k[e] * pa
            lim = max(self.res_max * (2.0 if e == "w" else 1.0), self.res_rel * abs(sl))
            rechazo = self.n[e] >= self.n_conf[e] and abs(res) > lim
            self.rechazos[e] = (self.rechazos[e] + [1 if rechazo else 0])[-40:]
            if rechazo:
                mal = True                  # no coincide: resbalon / empujon / SLAM perdido: no se aprende de esto
                # casi TODO rechazado (la guardada era de otro piso / otra marcha, o empezo mal): se mide de nuevo
                if len(self.rechazos[e]) >= 20 and sum(self.rechazos[e]) >= 0.7 * len(self.rechazos[e]):
                    self.S[e] = [0.0, 0.0, 0.0]
                    self.n[e] = 0.0
                    self.rechazos[e] = []
                    self.reinicios += 1
                continue
            for j in range(3):
                self.S[e][j] *= olvido
            self.n[e] *= olvido
            self.S[e][0] += pa * pa
            self.S[e][1] += pa * sl
            self.S[e][2] += sl * sl
            self.n[e] += 1.0
            if self.S[e][0] > 1e-6:
                k = self.S[e][1] / self.S[e][0]
                self.k[e] = min(max(k, self.k_lim[0]), self.k_lim[1])
            self.res[e] = (self.res[e] + [res])[-40:]
            alguno = True
        if mal:
            self.descartadas += 1
            self.ultimo_desacuerdo = b
        if alguno:
            self.muestras += 1

    def confiable(self, eje="x"):
        return self.n[eje] >= self.n_conf[eje] or self.cargada

    def rms(self, eje="x"):
        r = self.res[eje]
        return float(np.sqrt(np.mean(np.square(r)))) if r else None

    def corregir(self, vx, vy, wz):
        """La velocidad de las patas con la escala medida (para el SLAM)."""
        return self.k["x"] * vx, self.k["y"] * vy, self.k["w"] * wz

    def acuerdo(self, t, slam_v, patas_v):
        """True si ahora mismo las patas (ya corregidas) y el SLAM coinciden (si no: resbala, lo empujan...).
        slam_v / patas_v: (vx, vy) del centro del cuerpo."""
        d = math.hypot(slam_v[0] - patas_v[0], slam_v[1] - patas_v[1])
        lim = max(0.15, 0.35 * math.hypot(*slam_v))
        if d > lim:
            self.desacuerdo_desde = self.desacuerdo_desde or t
        else:
            self.desacuerdo_desde = None
        return self.desacuerdo_desde is None or t - self.desacuerdo_desde < 0.4

    def estado(self):
        return {e: {"k": round(self.k[e], 3), "n": round(self.n[e], 1), "rms": (None if self.rms(e) is None else
                                                                                round(self.rms(e), 3)),
                    "confiable": bool(self.n[e] >= self.n_conf[e])} for e in self.EJES}

    def a_dict(self):
        return {e: float(self.k[e]) for e in self.EJES}


# --------------------------------------------------------------------------------- 2-3) rotacion y atraso de la IMU
def excitacion(A):
    """De los giros (n, 3): la segunda direccion de movimiento relativa a la primera (0 = un solo eje: la rotacion
    alrededor de ese eje no se puede medir)."""
    A = np.asarray(A, np.float64)
    if len(A) < 10:
        return 0.0
    w = np.linalg.eigvalsh(A.T @ A / len(A))
    return float(math.sqrt(max(w[1], 0.0) / max(w[2], 1e-12)))


class ConsensoIMU(object):
    """Acepta las medidas de CruceIMU (patas.py) solo si son buenas y da la correccion a aplicar.
    Una medida: dict con atraso_ms, correlacion, R (3x3: L1 publicada -> cuerpo), residuo, excitacion."""

    def __init__(self, corr_min=0.9, res_max=0.15, exc_min=0.15, max_grados=10.0, ganancia=0.5):
        self.corr_min, self.res_max, self.exc_min = corr_min, res_max, exc_min
        self.max_grados = max_grados
        self.ganancia = ganancia
        self.n_buenas = 0
        self.n_malas = 0
        self.ultima = None
        self.motivo = "sin medir: camina y gira"

    def medida(self, r):
        """Devuelve (rotacion a aplicar o None, atraso a corregir en s o None)."""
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
            # con un solo eje la rotacion alrededor de ese eje no se ve (Procrustes da cualquier cosa)
            self.motivo = "solo se movio en un eje: camina (el paso balancea el cuerpo) y gira"
            return None, atraso
        R = ortonormal(np.asarray(R, np.float64).reshape(3, 3))
        ang = angulo_grados(R)
        if ang > self.max_grados:
            self.motivo = ("la IMU del L1 difiere %.0f grados de la del cuerpo: demasiado para corregir solo (avisale a "
                           "Claude)" % ang)
            self.n_malas += 1
            return None, atraso
        self.n_buenas += 1
        self.motivo = "ok (%.1f grados de diferencia)" % ang
        return exp_so3(self.ganancia * log_so3(R)), atraso


# ------------------------------------------------------------------------------------------- 4) montaje del L1 (piso)
def plano(p):
    """Plano por minimos cuadrados: (normal hacia +z, residuo rms)."""
    c = p.mean(0)
    _, s, Vt = np.linalg.svd(p - c, full_matrices=False)
    n = Vt[2]
    if n[2] < 0:
        n = -n
    return n, float(s[2] / math.sqrt(len(p)))


class MontajePiso(object):
    """Con el perro QUIETO: la normal del piso en la nube ('body') contra la vertical de la IMU del cuerpo. Acumula la
    diferencia (rolido, cabeceo del montaje) y da la correccion. Solo pisos bien vistos y planos."""

    def __init__(self, anillo=(0.45, 1.6), banda=0.05, min_pts=120, res_max=0.012, tau=60.0, n_conf=20,
                 max_dif_grados=3.0):
        self.anillo, self.banda = anillo, banda
        self.min_pts, self.res_max = min_pts, res_max
        self.tau = tau
        self.n_conf = n_conf
        self.max_dif = math.radians(max_dif_grados)
        self.err = np.zeros(3)              # rotacion (eje * angulo) que lleva la normal medida a la vertical
        self.n = 0.0
        self.t_ult = None
        self.motivo = "sin medir: deja el perro quieto en el piso"

    def medir(self, t, p, u, piso):
        """p: nube (n, 3) en 'body'; u: vertical (cuerpo) de la IMU del cuerpo; piso: altura del piso (nivelado)."""
        u = np.asarray(u, np.float64)
        u = u / np.linalg.norm(u)
        h = p @ u
        hz = p - np.outer(h, u)
        rh = np.linalg.norm(hz, axis=1)
        k = (rh > self.anillo[0]) & (rh < self.anillo[1]) & (np.abs(h - piso) < self.banda)
        if int(k.sum()) < self.min_pts:
            self.motivo = "poco piso a la vista (%d puntos)" % int(k.sum())
            return False
        n, res = plano(p[k])
        if res > self.res_max:
            self.motivo = "el piso no es plano aca (%.1f cm)" % (100 * res)
            return False
        e = np.cross(n, u)
        s = float(np.linalg.norm(e))
        if s < 1e-12:
            e = np.zeros(3)
        else:
            e = e / s * math.asin(min(1.0, s))
        if float(np.linalg.norm(e)) > self.max_dif:
            self.motivo = "el piso esta inclinado %.1f grados (rampa?): no cuenta" % math.degrees(np.linalg.norm(e))
            return False
        dt = 0.1 if self.t_ult is None else min(max(t - self.t_ult, 0.0), 1.0)
        self.t_ult = t
        a = dt / (self.tau + dt) if self.n >= self.n_conf else 1.0 / (self.n + 1.0)
        self.err = self.err + a * (e - self.err)
        self.n += 1.0
        self.motivo = "ok"
        return True

    def confiable(self):
        return self.n >= self.n_conf

    def correccion(self):
        """Rotacion a aplicar a la nube para que el piso quede perpendicular a la vertical."""
        return exp_so3(self.err)

    def grados(self):
        """(rolido, cabeceo) del error que queda, en grados."""
        return math.degrees(self.err[0]), math.degrees(self.err[1])


# -------------------------------------------------------------------------------------------------------- archivos
def guardar(ruta, d, cabecera=""):
    """yaml simple (claves: numeros o listas de numeros). Escritura atomica."""
    tmp = ruta + ".tmp"
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    with open(tmp, "w") as f:
        if cabecera:
            for l in cabecera.strip().splitlines():
                f.write("# %s\n" % l)
        for k, v in d.items():
            if isinstance(v, (list, tuple, np.ndarray)):
                f.write("%s: [%s]\n" % (k, ", ".join("%.6f" % float(x) for x in np.asarray(v).ravel())))
            elif isinstance(v, str):
                f.write("%s: %s\n" % (k, v))
            else:
                f.write("%s: %.6f\n" % (k, float(v)))
    os.replace(tmp, ruta)


def leer(ruta):
    """dict o None."""
    try:
        d = {}
        with open(ruta) as f:
            for l in f:
                l = l.split("#")[0].strip()
                if not l or ":" not in l:
                    continue
                k, v = l.split(":", 1)
                v = v.strip()
                if v.startswith("["):
                    d[k.strip()] = [float(x) for x in v.strip("[]").split(",") if x.strip()]
                else:
                    try:
                        d[k.strip()] = float(v)
                    except ValueError:
                        d[k.strip()] = v
        return d
    except (OSError, ValueError):
        return None
