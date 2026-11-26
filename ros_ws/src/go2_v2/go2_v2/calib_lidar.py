"""CALIBRACION DEL L1 contra el cuerpo del Go2 (sin ROS: se prueba sola, pruebas/prueba_calib_lidar.py). La usan
'go2v2 calibrar-lidar' (calibrar_lidar_nodo.py) y go2_sensores (aplica lo guardado en ~/.go2_v2/calib_lidar.yaml).

30/10 noche. Por que importa (simulado con FAST-LIO de verdad, pruebas/sim_giro_fastlio.py): si el L1 esta montado unos
grados distinto de lo que dice el URDF de Unitree (15.1 grados para abajo), la nube queda torcida respecto de la IMU del
cuerpo. En una pieza cerrada FAST-LIO lo absorbe, pero en un pasillo (o con una sola pared a la vista) girar en el
sitio con el L1 torcido 3 grados corria la pose 3 METROS. Las tolerancias de montaje de 1-2 grados son normales.

Que mide (perro DE PIE y quieto en un piso plano, mejor en 3-4 rumbos distintos):
  * MONTAJE (rolido y cabeceo del L1): el piso visto por el L1 tiene que ser perpendicular a la gravedad que mide la
    IMU del cuerpo. La diferencia es el error de montaje MAS la pendiente del piso; girando el perro, la pendiente del
    piso gira con el rumbo y el error de montaje no: con 2+ rumbos se separan (minimos cuadrados).
    El rumbo del L1 (yaw) no se puede ver con el piso (y no corre la pose al girar): queda en 0.
  * DISTANCIAS: las paredes (planos verticales) a su distancia del L1. Contra una cinta: 'ancho' (entre dos paredes
    paralelas, no depende de donde esta el centro del L1) o 'pared' (de la pared al centro del domo del L1).
  * RUIDO: espesor del piso y de las paredes (cm), puntos sueltos cerca del perro (domo sucio / reflejos), puntos BAJO
    el piso (pisos brillantes: reflejos que el mapa de terreno puede tomar como pozo o borde).
Correccion que aplica go2_sensores:  p_body = R_montaje (R_nominal p_L1),  y antes el rango:  p_L1 *= (r - sesgo) / r.
"""
import math

import numpy as np


# ------------------------------------------------------------------------------------------------------ rotaciones
def rot_vec(w):
    """Rotacion de un vector de rotacion w (rad) (Rodrigues)."""
    w = np.asarray(w, np.float64)
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def rot_rpy(roll, pitch, yaw):
    """R = Rz(yaw) Ry(pitch) Rx(roll) (radianes)."""
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw),
                              math.sin(yaw))
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def rpy_de(R):
    """(roll, pitch, yaw) en radianes de R = Rz Ry Rx."""
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    return math.atan2(R[2, 1], R[2, 2]), pitch, math.atan2(R[1, 0], R[0, 0])


# ------------------------------------------------------------------------------------------------------ planos
def ajustar_plano(p):
    """Plano por minimos cuadrados (SVD): (normal unitaria, d) con n.p = d, y el rms (m)."""
    c = p.mean(0)
    _, _, vt = np.linalg.svd(p - c, full_matrices=False)
    n = vt[2]
    d = float(n @ c)
    rms = float(np.sqrt(np.mean((p @ n - d) ** 2)))
    return n, d, rms


def ransac_plano(p, rng, iteraciones=300, tol=0.02, normal_cerca=None, max_angulo=None):
    """El plano con mas puntos a menos de 'tol' (RANSAC + ajuste final). normal_cerca/max_angulo (grados): solo planos
    con la normal a menos de max_angulo de normal_cerca (o perpendicular si max_angulo < 0: planos verticales)."""
    if len(p) < 20:
        return None
    mejor, mejor_k = None, 0
    for _ in range(iteraciones):
        i = rng.choice(len(p), 3, replace=False)
        a, b, c = p[i]
        n = np.cross(b - a, c - a)
        nn = float(np.linalg.norm(n))
        if nn < 1e-9:
            continue
        n /= nn
        if normal_cerca is not None:
            ang = math.degrees(math.acos(min(1.0, abs(float(n @ normal_cerca)))))
            if max_angulo >= 0 and ang > max_angulo:
                continue
            if max_angulo < 0 and abs(90.0 - ang) > -max_angulo:
                continue
        dentro = np.abs(p @ n - n @ a) < tol
        k = int(dentro.sum())
        if k > mejor_k:
            mejor, mejor_k = dentro, k
    if mejor is None or mejor_k < 20:
        return None
    n, d, rms = ajustar_plano(p[mejor])
    # refinado con una banda mas ancha (2.5 sigma del ruido): con la banda de RANSAC justa el ruido queda recortado de
    # un lado y el plano sale corrido ~5 mm
    ancho = max(2.0 * tol, 0.04)
    for _ in range(3):
        dentro = np.abs(p @ n - d) < ancho
        if dentro.sum() < 20:
            break
        n, d, rms = ajustar_plano(p[dentro])
    if normal_cerca is not None and n @ normal_cerca < 0:
        n, d = -n, -d
    return {"n": n, "d": d, "rms": rms, "dentro": dentro, "k": int(dentro.sum())}


def piso(p, rng, alto_aprox=0.32):
    """El piso en la nube 'body' (perro parado): plano casi horizontal debajo del L1, entre 0.5 y 2.5 m."""
    r = np.hypot(p[:, 0], p[:, 1])
    cand = p[(r > 0.5) & (r < 2.5) & (p[:, 2] < -0.12) & (p[:, 2] > -alto_aprox - 0.35)]
    if len(cand) > 6000:
        cand = cand[rng.choice(len(cand), 6000, replace=False)]
    pl = ransac_plano(cand, rng, tol=0.02, normal_cerca=np.array([0.0, 0.0, 1.0]), max_angulo=12.0)
    if pl is None:
        return None
    pl["alto"] = abs(pl["d"])                                        # el L1 sobre el piso (m)
    pl["puntos"] = len(cand)
    return pl


def paredes(p, n_piso, d_piso, rng, max_paredes=4, tol=0.025, alto=(0.25, 1.5), r_max=6.0):
    """Planos VERTICALES (paredes) en la franja 'alto' sobre el piso: [dict n (normal del L1 hacia la pared), dist (del
    L1 al plano, m), rms, puntos, direccion (grados, 0 = adelante)]."""
    h = p @ n_piso - d_piso
    r = np.hypot(p[:, 0], p[:, 1])
    q = p[(h > alto[0]) & (h < alto[1]) & (r > 0.3) & (r < r_max)]
    if len(q) > 8000:
        q = q[rng.choice(len(q), 8000, replace=False)]
    out = []
    for _ in range(max_paredes):
        pl = ransac_plano(q, rng, tol=tol, normal_cerca=n_piso, max_angulo=-8.0)
        if pl is None or pl["k"] < 60:
            break
        n, d = pl["n"], pl["d"]
        if d < 0:
            n, d = -n, -d                                   # normal desde el L1 hacia la pared
        # un error de RANGO corre cada punto a lo largo de SU rayo: la pared se corre eso x el coseno de la incidencia
        qi = q[pl["dentro"]]
        cos = float(np.mean(np.abs(qi @ n) / np.maximum(np.linalg.norm(qi, axis=1), 1e-6)))
        out.append({"n": n, "dist": d, "rms": pl["rms"], "puntos": pl["k"], "cos": cos,
                    "direccion": math.degrees(math.atan2(n[1], n[0]))})
        q = q[~pl["dentro"]]
    return out


def nombre_direccion(g):
    g = (g + 180.0) % 360.0 - 180.0
    if -45 <= g <= 45:
        return "ADELANTE"
    if 45 < g <= 135:
        return "IZQUIERDA"
    if -135 <= g < -45:
        return "DERECHA"
    return "ATRAS"


def ancho_entre(paredes_):
    """Dos paredes paralelas (normales opuestas, < 4 grados): (ancho = d1 + d2, i, j, cos1 + cos2) del par con mas
    puntos. sesgo del rango = (ancho - cinta) / (cos1 + cos2)."""
    mejor = None
    for i in range(len(paredes_)):
        for j in range(i + 1, len(paredes_)):
            a, b = paredes_[i], paredes_[j]
            if a["n"] @ b["n"] < -math.cos(math.radians(4.0)):
                k = a["puntos"] + b["puntos"]
                if mejor is None or k > mejor[4]:
                    mejor = (a["dist"] + b["dist"], i, j, a["cos"] + b["cos"], k)
    return None if mejor is None else mejor[:4]


# ------------------------------------------------------------------------------------------------------ montaje
def error_vista(n_piso, arriba):
    """Rotacion chica (rx, ry) en rad que lleva la normal del piso (nube) a la vertical de la IMU: lo que habria que
    girar la nube. Incluye el error de montaje y la pendiente del piso."""
    n = np.asarray(n_piso, np.float64) / np.linalg.norm(n_piso)
    a = np.asarray(arriba, np.float64) / np.linalg.norm(arriba)
    if n[2] < 0:
        n = -n
    w = np.cross(n, a)
    return w[:2]


def montaje(vistas):
    """vistas: [(rx, ry, rumbo)] (error_vista + el rumbo del perro en rad). Modelo: e = m + Rz(-rumbo) s, m = error de
    montaje (fijo al perro), s = pendiente del piso (fija al mundo). Devuelve dict: roll, pitch (rad) a corregir,
    pendiente (grados), separados (bool: hubo rumbos suficientes para separar el piso), residuo (grados)."""
    E = np.array([[v[0], v[1]] for v in vistas], np.float64)
    ang = np.array([v[2] for v in vistas], np.float64)
    if len(vistas) == 0:
        return None
    # cuanto se reparten los rumbos (longitud media del vector de rumbos: 1 = todos iguales, 0 = repartidos)
    R = float(np.hypot(np.cos(ang).mean(), np.sin(ang).mean()))
    separados = len(vistas) >= 2 and R < 0.75
    if separados:
        A = np.zeros((2 * len(vistas), 4))
        b = E.reshape(-1)
        for k, a in enumerate(ang):
            c, s = math.cos(-a), math.sin(-a)
            A[2 * k] = [1, 0, c, -s]
            A[2 * k + 1] = [0, 1, s, c]
        x, *_ = np.linalg.lstsq(A, b, rcond=None)
        m, sl = x[:2], x[2:]
        res = b - A @ x
    else:
        m, sl = E.mean(0), np.zeros(2)
        res = (E - m).reshape(-1)
    return {"roll": float(m[0]), "pitch": float(m[1]), "pendiente_grados": math.degrees(float(np.linalg.norm(sl))),
            "separados": bool(separados), "residuo_grados": math.degrees(float(np.sqrt(np.mean(res ** 2)))),
            "vistas": len(vistas), "reparto": round(1.0 - R, 2)}


# ------------------------------------------------------------------------------------------------------ ruido
def ruido(p, n_piso, d_piso, celda=0.05):
    """Puntos sueltos cerca (0.25-0.8 m del L1, sobre el piso: domo sucio / reflejos) y puntos BAJO el piso (r < 4 m,
    mas de 6 cm abajo: reflejos de un piso brillante). Devuelve dict con cuentas totales (dividir por las nubes)."""
    h = p @ n_piso - d_piso
    r = np.hypot(p[:, 0], p[:, 1])
    bajo = int(((h < -0.06) & (r > 0.4) & (r < 4.0)).sum())
    cerca = p[(r > 0.25) & (r < 0.8) & (h > 0.05)]
    sueltos = 0
    if len(cerca):
        c = np.floor(cerca / celda).astype(np.int64)
        clave = (c[:, 0] * 73856093) ^ (c[:, 1] * 19349663) ^ (c[:, 2] * 83492791)
        uni, cnt = np.unique(clave, return_counts=True)
        tot = np.zeros(len(cerca), np.int64)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for dk in (-1, 0, 1):
                    v = ((c[:, 0] + di) * 73856093) ^ ((c[:, 1] + dj) * 19349663) ^ ((c[:, 2] + dk) * 83492791)
                    pos = np.clip(np.searchsorted(uni, v), 0, len(uni) - 1)
                    tot += np.where(uni[pos] == v, cnt[pos], 0)
        sueltos = int((tot <= 1).sum())
    return {"bajo_piso": bajo, "sueltos_cerca": sueltos, "cerca": int(len(cerca))}


# ------------------------------------------------------------------------------------------------------ guardar / leer
# 01/11: una correccion de rango NO CREIBLE se descarta al leer (go2_sensores y calibrar-ancho). La tabla tenia '118 cm -18.1'
# (medido contra otra cosa: las piernas, otro punto): np.interp la aplica a TODO lo que esta a mas de 1.18 m -> las paredes
# 18 cm mas cerca, una puerta de 80 cm vista desde 1 m de 70 cm, el piso como un tazon (5 cm abajo cerca, 6 cm arriba a 1.2 m:
# las 'escaleras subida a 1.5 m' y los bordes que no existen). El L1 mide +-2 cm; de cerca (< 0.9 m) se acepta mas (el 31/10
# se midieron 12 cm a 0.4 m).
CORR_MAX_CERCA, CORR_MAX_LEJOS, LEJOS_DESDE = 0.15, 0.06, 0.9      # m


def tabla_creible(tabla):
    """[(rango, correccion)] -> (las creibles, las descartadas)."""
    ok, mal = [], []
    for r, c in tabla or []:
        (ok if abs(c) <= (CORR_MAX_LEJOS if r >= LEJOS_DESDE else CORR_MAX_CERCA) else mal).append((float(r), float(c)))
    return ok, mal


def leer(ruta):
    """~/.go2_v2/calib_lidar.yaml -> dict (roll, pitch, yaw en grados; sesgo en m) o None."""
    try:
        import yaml
        with open(ruta) as f:
            d = yaml.safe_load(f) or {}
        t = d.get("rango_tabla_m") or []
        tabla, descartada = tabla_creible([(float(t[i]), float(t[i + 1])) for i in range(0, len(t) - 1, 2)])
        return {"roll": float(d.get("montaje_roll_grados", 0.0)), "pitch": float(d.get("montaje_pitch_grados", 0.0)),
                "yaw": float(d.get("montaje_yaw_grados", 0.0)), "sesgo": float(d.get("rango_sesgo_m", 0.0)),
                "tabla": tabla, "tabla_descartada": descartada}
    except Exception:          # sin archivo, yaml roto, claves raras: sin correccion
        return None


def escribir(ruta, roll_g, pitch_g, yaw_g, sesgo_m, info, tabla=None):
    import datetime
    import os
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    lineas = ["# go2v2 calibrar-lidar, %s" % datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
              "# lo aplica go2_sensores al lanzar: p_body = R(montaje) R_nominal p_L1; rango corregido por el sesgo",
              "# borrar este archivo = sin correccion (como antes)",
              "montaje_roll_grados: %.3f" % roll_g, "montaje_pitch_grados: %.3f" % pitch_g,
              "montaje_yaw_grados: %.3f" % yaw_g, "rango_sesgo_m: %.4f" % sesgo_m]
    if tabla:
        # 31/10 21:20: correccion del rango segun el rango (pares rango_medido, cuanto_sumar; m). 'go2v2 calibrar-ancho' L
        lineas.append("rango_tabla_m: [%s]" % ", ".join("%.4f, %.4f" % (r, c) for r, c in sorted(tabla)))
    for k, v in info.items():
        lineas.append("# %s: %s" % (k, v))
    tmp = ruta + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(lineas) + "\n")
    os.replace(tmp, ruta)


def ruta_en_uso(ruta_calib):
    """31/10 22:45: lo que go2_sensores APLICA de verdad (lo que leyo al lanzar), al lado de calib_lidar.yaml. La tecla L
    de calibrar-ancho lo usa para volver al rango crudo: el calib_lidar.yaml puede haber cambiado despues de lanzar (cada L
    lo reescribe) y entonces invertir con el archivo da cualquier cosa (asi salio mal la tabla de las 22:30)."""
    import os
    return os.path.join(os.path.dirname(os.path.expanduser(ruta_calib)) or ".", ".rango_en_uso.yaml")


def escribir_en_uso(ruta_calib, sesgo_m, tabla):
    import datetime
    import os
    ruta = ruta_en_uso(ruta_calib)
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    tmp = ruta + ".tmp"
    with open(tmp, "w") as f:
        f.write("# lo que aplica go2_sensores desde %s (lo reescribe al lanzar; no editar)\n"
                % datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        f.write("rango_sesgo_m: %.4f\n" % float(sesgo_m))
        f.write("rango_tabla_m: [%s]\n" % ", ".join("%.4f, %.4f" % (r, c) for r, c in sorted(tabla or [])))
    os.replace(tmp, ruta)


def leer_en_uso(ruta_calib):
    """{'sesgo', 'tabla'} que aplica go2_sensores, o None (go2_sensores viejo, de antes de las 22:45: no lo escribia)."""
    try:
        import yaml
        with open(ruta_en_uso(ruta_calib)) as f:
            d = yaml.safe_load(f) or {}
        t = d.get("rango_tabla_m") or []
        return {"sesgo": float(d.get("rango_sesgo_m", 0.0)),
                "tabla": [(float(t[i]), float(t[i + 1])) for i in range(0, len(t) - 1, 2)]}
    except Exception:
        return None


def matriz_correccion(c):
    """dict de leer() -> rotacion 3x3 a aplicar en 'body' (identidad si None)."""
    if not c:
        return np.eye(3)
    return rot_rpy(math.radians(c["roll"]), math.radians(c["pitch"]), math.radians(c["yaw"]))
