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
    diferencia (rolido, cabeceo del montaje) y da la correccion. Solo pisos bien vistos y planos.

    04/11: con el L1 de verdad NUNCA media ('el piso no es plano aca (2.4 cm)' en todas las nubes; probado con las nubes
    quietas del 01/11, diagnostico/quietas_giro_20261101_210021: 241 de 241 rechazadas). El piso CERCA (0.45-0.7 m) sale
    en dos capas ~5 cm separadas (el L1 de cerca / reflejos del porcelanato): rms 2.9 cm ahi; de 0.9 m en adelante 1 cm.
    Ahora: anillo 0.9-2.5 m, los puntos de varias nubes SEGUIDAS juntos (una sola trae ~60 de ese piso) y el plano con
    los que quedan a menos de 'recorte' del primer ajuste. Con esas nubes: rms 0.9 cm y la misma medida (+-0.05 grados)
    en cada segundo del mismo lugar."""

    def __init__(self, anillo=(0.9, 2.5), banda=0.05, min_pts=250, res_max=0.012, tau=60.0, n_conf=20,
                 max_dif_grados=3.0, junta_s=1.0, hueco_s=0.3, recorte=0.025, min_frac=0.7):
        self.anillo, self.banda = anillo, banda
        self.min_pts, self.res_max = min_pts, res_max
        self.tau = tau
        self.n_conf = n_conf
        self.max_dif = math.radians(max_dif_grados)
        self.junta_s = junta_s              # s de nubes seguidas (perro quieto) que se juntan
        self.hueco_s = hueco_s              # sin nube por mas que esto (dejo de estar quieto): se empieza de 0
        self.recorte = recorte              # m: segundo ajuste solo con los puntos a menos de esto del primero
        self.min_frac = min_frac            # si el recorte deja menos que esto: no es un piso plano
        self.err = np.zeros(3)              # rotacion (eje * angulo) que lleva la normal medida a la vertical
        self.n = 0.0
        self.t_ult = None
        self.junta = []                     # [(t, puntos del piso)] de las ultimas nubes
        self.motivo = "sin medir: deja el perro quieto en el piso"

    def medir(self, t, p, u, piso):
        """p: nube (n, 3) en 'body'; u: vertical (cuerpo) de la IMU del cuerpo; piso: altura del piso (nivelado).
        True = hubo medida nueva (cuando juntando nubes seguidas hay piso suficiente)."""
        u = np.asarray(u, np.float64)
        u = u / np.linalg.norm(u)
        p = np.asarray(p, np.float64)
        h = p @ u
        hz = p - np.outer(h, u)
        rh = np.linalg.norm(hz, axis=1)
        k = (rh > self.anillo[0]) & (rh < self.anillo[1]) & (np.abs(h - piso) < self.banda)
        if self.junta and t - self.junta[-1][0] > self.hueco_s:
            self.junta = []                 # no eran seguidas (se movio en el medio): de nuevo
        self.junta.append((t, p[k]))
        self.junta = [j for j in self.junta if t - j[0] <= self.junta_s]
        q = np.vstack([j[1] for j in self.junta])
        if len(q) < self.min_pts:
            self.motivo = "juntando piso (%d de %d puntos)" % (len(q), self.min_pts)
            return False
        self.junta = []
        n, _ = plano(q)
        d = (q - q.mean(0)) @ n
        q2 = q[np.abs(d) < self.recorte]
        if len(q2) < max(self.min_frac * len(q), 3):
            self.motivo = "el piso no es plano aca (%.0f %% fuera de +-%.1f cm)" % (100 * (1 - len(q2) / len(q)),
                                                                                   100 * self.recorte)
            return False
        n, res = plano(q2)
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



# --------------------------------------------------------------------------------- 4) giro en el sitio (diagnostico)
def circulo(xy):
    """Circulo por minimos cuadrados -> (centro (2,), radio) o (None, None)."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    if len(xy) < 8:
        return None, None
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy ** 2).sum(axis=1)
    s = np.linalg.lstsq(A, b, rcond=None)[0]
    r2 = s[2] + s[:2] @ s[:2]
    return (s[:2], math.sqrt(r2)) if r2 > 0 else (None, None)


class GiroSitio(object):
    """01/11 tarde (5): "giro el perro en su sitio y se corre en el mapa". Cada vez que GIRA EN EL SITIO (>= 'min_grados',
    las patas casi sin trasladarse) compara, en ese giro:
      * cuanto giro el SLAM contra la IMU del cuerpo (Unitree: no deriva en un giro);
      * cuanto se movio el CENTRO del cuerpo segun el SLAM (el L1 0.3 m adelante) y segun la odometria de Unitree;
      * que circulo hizo el L1 segun el SLAM (girando sobre el centro: ~29 cm);
      * cuanto del giro FAST-LIO recibio la velocidad de las patas.
    y dice la causa probable (cada una tiene un arreglo distinto). Entradas con la misma hora (s)."""

    def __init__(self, sensor_x=0.3, l1_base=0.28945, w_on=0.3, v_max=0.15, quieto_s=0.8, min_grados=90.0,
                 max_s=90.0):
        self.sx, self.l1, self.w_on, self.v_max = sensor_x, l1_base, w_on, v_max
        self.quieto_s, self.min_rad, self.max_s = quieto_s, math.radians(min_grados), max_s
        self.v, self.u, self.s, self.ap = [], [], [], []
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
        h = (self.t_ini - 1.0) if self.t_ini is not None else t - 2.0
        self.v = [x for x in self.v if x[0] >= h]
        self.u = [x for x in self.u if x[0] >= h]
        self.s = [x for x in self.s if x[0] >= h]
        self.ap = [x for x in self.ap if x[0] >= h]

    def paso(self, t, escala_imu=None):
        """Llamar ~5 Hz. Al terminar un giro en el sitio devuelve el resultado (dict con 'texto'), si no None."""
        self._recortar(t)
        V = np.array([x[1:] for x in self.v if t - x[0] <= 0.3]) if self.v else np.zeros((0, 3))
        if len(V) < 3:
            return None
        w = abs(float(V[:, 2].mean()))
        tr = float(np.hypot(V[:, 0].mean(), V[:, 1].mean()))
        if self.t_ini is None:
            if w > self.w_on and tr < self.v_max:
                self.t_ini, self.t_quieto = t - 0.3, None
            return None
        fin = tr > 0.25 or t - self.t_ini > self.max_s
        if w < 0.1:
            self.t_quieto = self.t_quieto or t
            fin = fin or t - self.t_quieto >= self.quieto_s
        else:
            self.t_quieto = None
        if not fin:
            return None
        t0, t1 = self.t_ini - 0.2, t
        self.t_ini = None
        r = self.analizar(t0, t1, escala_imu)
        if r is not None:
            self.ultimo = r
            self.n += 1
        return r

    def analizar(self, t0, t1, escala_imu=None):
        S = np.array([x for x in self.s if t0 <= x[0] <= t1])
        U = np.array([x for x in self.u if t0 <= x[0] <= t1])
        if len(S) < 10 or len(U) < 10:
            return None
        ys, yu = np.unwrap(S[:, 3]), np.unwrap(U[:, 3])
        giro_s, giro_u = float(ys[-1] - ys[0]), float(yu[-1] - yu[0])
        if abs(giro_u) < self.min_rad:
            return None
        cs = S[:, 1:3] - self.sx * np.c_[np.cos(ys), np.sin(ys)]
        d_s = np.hypot(*(cs - cs[0]).T)
        d_u = np.hypot(*(U[:, 1:3] - U[0, 1:3]).T)
        # el circulo del L1 solo con la parte que gira (sin el arranque ni la parada)
        wv = np.abs(np.gradient(ys, S[:, 0]))
        _, radio = circulo(S[wv > 0.2, 1:3])
        A = [x[1] for x in self.ap if t0 <= x[0] <= t1]
        aporte = float(np.mean(A)) if A else None
        err = giro_s / giro_u - 1.0 if abs(giro_u) > 1e-6 else 0.0
        r = {"grados": round(math.degrees(abs(giro_u)), 0), "giro_slam_err_pct": round(100 * err, 1),
             "centro_slam_max_cm": round(100 * float(d_s.max()), 1), "centro_slam_fin_cm": round(100 * float(d_s[-1]), 1),
             "centro_patas_max_cm": round(100 * float(d_u.max()), 1), "centro_patas_fin_cm": round(100 * float(d_u[-1]), 1),
             "radio_l1_cm": None if radio is None else round(100 * radio, 1),
             "patas_a_fastlio_pct": None if aporte is None else round(100 * aporte, 0),
             "escala_imu_l1": None if escala_imu is None else round(float(escala_imu), 4)}
        # causa probable (en este orden: la mas fuerte primero)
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
