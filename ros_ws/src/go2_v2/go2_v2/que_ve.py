"""'go2v2 que-ve': QUE CREE EL PERRO QUE TIENE DELANTE y POR QUE NO AVANZA, en vivo (2 veces por segundo).

30/10 noche: "algo puede estar a 2 m y ya empieza a renegarse para ir hacia adelante". Hay CINCO cosas distintas que pueden
frenarlo y cada una se arregla distinto; esto dice cual es:
  * el GUARDIAN (parado_por: SLAM dudoso, deriva, no ubicado, datos viejos...) o su FRENO DE CERCANIA (algo pegado);
  * el PLANIFICADOR LOCAL: 'bloqueado' (ningun camino libre para el cuerpo) o 'sin_avance' (ninguno acerca a la meta);
  * la RUTA (A*): 'sin_ruta' (la grilla tiene el paso cerrado);
  * la UBICACION en el mapa guardado (perdido);
y muestra lo que hay en el PASILLO DEL CUERPO delante (0.36 m de ancho + 5 cm por lado, hasta 3 m), segun:
  terreno = lo que usa el planificador (/terrain_map_go2: altura sobre el piso; 1.3 bajada, 1.4 BORDE, 1.5 sin datos)
  nube    = lo que el L1 ve AHORA (lo que usa el freno del guardian)
Con 'f' + Enter (o al salir) guarda una FOTO desde arriba (PNG) y todo queda en un registro (JSONL) en
~/.go2_v2/que_ve: 'go2v2 que-ve' los copia a ~/go2v2/diagnostico para mandarlos.
"""
import json
import math
import os
import select
import struct
import sys
import time
import zlib

import numpy as np

LARGO, ANCHO = 0.70, 0.36            # el cuerpo del Go2 (como el freno del guardian)
NARIZ = LARGO / 2
SENSOR_X = 0.3                       # el L1 esta 0.3 m delante del centro del cuerpo
COD_BAJADA, COD_BORDE, COD_SIN_DATOS = 1.3, 1.4, 1.5


# ------------------------------------------------------------------------------------------------------ analisis
def al_cuerpo(xy, pose):
    """(n, 2) del mapa -> marco del CENTRO del cuerpo (x adelante, y izquierda). pose = (x, y, yaw) del L1."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    cx, cy = x - SENSOR_X * c, y - SENSOR_X * s
    dx, dy = xy[:, 0] - cx, xy[:, 1] - cy
    return np.c_[c * dx + s * dy, -s * dx + c * dy]


def _sueltos(xy, celda=0.05, min_vecinos=3):
    """Mascara: puntos SIN compania (menos de min_vecinos en su celda y las 8 vecinas): el planificador los ignora."""
    if len(xy) == 0:
        return np.zeros(0, bool)
    c = np.floor(xy / celda).astype(np.int64)
    clave = c[:, 0] * 1000003 + c[:, 1]
    uni, cnt = np.unique(clave, return_counts=True)
    tot = np.zeros(len(xy), np.int64)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            v = (c[:, 0] + di) * 1000003 + (c[:, 1] + dj)
            pos = np.clip(np.searchsorted(uni, v), 0, len(uni) - 1)
            tot += np.where(uni[pos] == v, cnt[pos], 0)
    return tot < min_vecinos


def clases_terreno(t_xyzh, pose, altura_obs=0.3, altura_max=0.8, altura_baja=0.18, cerca_bajo=0.8):
    """El terreno (n, 4) -> dict de clase -> (m, 3) [x, y, altura] en el marco del cuerpo. Mismas reglas que
    planlocal.obstaculos_de_terreno: 'obstaculo' (medido y con compania), 'suelto' (medido sin compania: no cuenta),
    'borde', 'bajada', 'sin_datos', 'piso'."""
    out = {k: np.zeros((0, 3)) for k in ("obstaculo", "suelto", "borde", "bajada", "sin_datos", "piso")}
    if t_xyzh is None or len(t_xyzh) == 0 or pose is None:
        return out
    b = al_cuerpo(t_xyzh[:, :2].astype(np.float64), pose)
    h = t_xyzh[:, 3].astype(np.float64)
    cod = lambda c: np.abs(h - c) < 0.02  # noqa: E731
    d2 = b[:, 0] ** 2 + b[:, 1] ** 2
    medido = ((h >= altura_obs) & (h <= altura_max)) | ((h >= altura_baja) & (h < altura_obs) & (d2 <= cerca_bajo ** 2))
    medido &= ~(cod(COD_BAJADA) | cod(COD_BORDE) | cod(COD_SIN_DATOS))
    m = np.c_[b, h]
    suelto = np.zeros(len(h), bool)
    idx = np.flatnonzero(medido)
    suelto[idx] = _sueltos(b[idx])
    out["obstaculo"] = m[medido & ~suelto]
    out["suelto"] = m[medido & suelto]
    out["borde"] = m[cod(COD_BORDE)]
    out["bajada"] = m[cod(COD_BAJADA)]
    out["sin_datos"] = m[cod(COD_SIN_DATOS)]
    out["piso"] = m[(h < altura_baja) & ~medido]
    return out


def nube_obstaculos(p_body, alto_min=0.25):
    """La nube del L1 de AHORA ('body': el L1 enderezado) -> (m, 3) [x, y, altura] en el marco del CENTRO del cuerpo,
    altura contra el piso de la misma nube (como el freno del guardian), y cuantos puntos SUELTOS hay cerca."""
    if p_body is None or len(p_body) == 0:
        return np.zeros((0, 3)), 0, None
    p = p_body[np.einsum("ij,ij->i", p_body, p_body) > 0.22 * 0.22]     # 31/10: el propio perro (como el guardian)
    if len(p) == 0:
        return np.zeros((0, 3)), 0, None
    xc, yc = p[:, 0] + SENSOR_X, p[:, 1]
    r2 = xc * xc + yc * yc
    cerca = r2 < 1.44
    if cerca.sum() < 10:
        return np.zeros((0, 3)), 0, None
    piso = float(np.clip(np.percentile(p[cerca, 2], 10), -0.45, -0.10))
    h = p[:, 2] - piso
    k = (h > alto_min) & (h < 1.2) & (r2 < 3.5 ** 2)
    xy = np.c_[xc[k], yc[k]]
    s = _sueltos(xy)
    return np.c_[xy[~s], h[k][~s]], int((s & (np.hypot(xy[:, 0], xy[:, 1]) < 1.2)).sum()), piso


def mas_cerca_delante(m, margen=0.05, hasta=3.0):
    """Lo mas cercano en el PASILLO del cuerpo delante: (distancia desde la nariz, altura, cuantos) o None."""
    if len(m) == 0:
        return None
    k = (m[:, 0] > NARIZ) & (m[:, 0] < NARIZ + hasta) & (np.abs(m[:, 1]) < ANCHO / 2 + margen)
    if not k.any():
        return None
    q = m[k]
    i = int(np.argmin(q[:, 0]))
    junto = np.abs(q[:, 0] - q[i, 0]) < 0.1
    return round(float(q[i, 0] - NARIZ), 2), round(float(np.median(q[junto, 2])), 2), int(junto.sum())


def mas_cerca_alrededor(m):
    """Lo mas cercano al CUERPO (distancia al rectangulo) en cualquier direccion: (dist, direccion, x, y) o None."""
    if len(m) == 0:
        return None
    dx = np.maximum(np.abs(m[:, 0]) - NARIZ, 0.0)
    dy = np.maximum(np.abs(m[:, 1]) - ANCHO / 2, 0.0)
    d = np.hypot(dx, dy)
    i = int(np.argmin(d))
    a = math.degrees(math.atan2(m[i, 1], m[i, 0]))
    lado = "adelante" if -45 <= a <= 45 else "izquierda" if 45 < a <= 135 else "derecha" if -135 <= a < -45 else "atras"
    return round(float(d[i]), 2), lado, round(float(m[i, 0]), 2), round(float(m[i, 1]), 2)


def analizar(terreno, pose, nube_body):
    c = clases_terreno(terreno, pose)
    n_obs, n_sueltos_nube, piso_nube = nube_obstaculos(nube_body)
    return {
        "terreno_obstaculo": mas_cerca_delante(c["obstaculo"]),
        "terreno_borde": mas_cerca_delante(c["borde"]),
        "terreno_bajada": mas_cerca_delante(c["bajada"]),
        "terreno_sin_datos": mas_cerca_delante(c["sin_datos"]),
        "terreno_sueltos_delante": mas_cerca_delante(c["suelto"]),
        "alrededor_obstaculo": mas_cerca_alrededor(c["obstaculo"]),
        "alrededor_borde": mas_cerca_alrededor(c["borde"]),
        "nube_delante": mas_cerca_delante(n_obs),
        "nube_sueltos_cerca": n_sueltos_nube,
        "piso_nube": None if piso_nube is None else round(piso_nube, 3),
        "_clases": c, "_nube": n_obs,
    }


def veredicto(est, an):
    """Por que no avanza (texto) a partir de los estados de los nodos y del analisis."""
    g = est.get("guardian") or {}
    pl = est.get("planlocal") or {}
    me = est.get("metas") or {}
    ub = est.get("ubicar") or {}
    if g.get("pausa"):
        return "PAUSA (CIRCULO del control o 'go2v2 pausa')"
    if g.get("acostado") or g.get("bloqueado"):
        return "el perro esta acostado o bloqueado"
    if g.get("parado_por"):
        return "el GUARDIAN no lo deja: %s" % g["parado_por"]
    if ub and ub.get("modo") not in (None, "ubicado"):
        return "NO SABE DONDE ESTA en el mapa guardado (%s: %s)" % (ub.get("modo"), ub.get("motivo"))
    if g.get("freno"):
        q = an.get("nube_delante") if g["freno"] == "adelante" else None
        extra = " (nube del L1: algo a %.2f m de la nariz, %.2f m de alto)" % (q[0], q[1]) if q else ""
        return "FRENO DE CERCANIA del guardian: algo pegado %s%s" % (g["freno"], extra)
    if me.get("modo") == "sin_ruta":
        return "A* NO ENCUENTRA RUTA a la meta: en la grilla el paso esta cerrado (puerta angosta, fantasmas). Mira /go2/grilla"
    m = pl.get("motivo")
    if m == "bloqueado":
        a = an.get("alrededor_obstaculo")
        b = an.get("alrededor_borde")
        partes = []
        if a:
            partes.append("obstaculo medido a %.2f m %s" % (a[0], a[1]))
        if b:
            partes.append("BORDE (salto del piso, codigo 1.4) a %.2f m %s" % (b[0], b[1]))
        return ("PLANIFICADOR: ningun camino deja %s de holgura al cuerpo%s" %
                ("5 cm", (": " + ", ".join(partes)) if partes else ""))
    if m == "sin_avance":
        d = []
        for k, nom in (("terreno_obstaculo", "obstaculo"), ("terreno_borde", "BORDE (salto del piso)"),
                       ("terreno_bajada", "bajada")):
            q = an.get(k)
            if q and k == "terreno_obstaculo":
                d.append("%s a %.2f m de la nariz (%.2f m de alto, %d puntos)" % (nom, q[0], q[1], q[2]))
            elif q:
                d.append("%s a %.2f m de la nariz" % (nom, q[0]))
        return ("PLANIFICADOR: ningun camino libre lo ACERCA a la meta%s" % ((": delante hay " + "; ".join(d)) if d else
                " (la meta queda detras de algo o al costado sin lugar para girar)"))
    if m in ("sin_pose", "sin_terreno"):
        return "PLANIFICADOR sin datos: %s" % m
    if m == "en_meta" or g.get("en_meta"):
        return "llego a la meta"
    if g.get("moviendo"):
        return "avanza"
    if pl.get("motivo") is None and not me.get("meta"):
        return "sin meta (mandale una con RViz o 'go2v2 ir X Y')"
    return "quieto (sin orden del seguidor de caminos)"


# ------------------------------------------------------------------------------------------------------ foto
def _png(rgb):
    """(alto, ancho, 3) uint8 -> bytes PNG (sin dependencias)."""
    h, w, _ = rgb.shape
    crudo = b"".join(b"\x00" + rgb[i].tobytes() for i in range(h))

    def bloque(tipo, datos):
        return struct.pack(">I", len(datos)) + tipo + datos + struct.pack(">I", zlib.crc32(tipo + datos) & 0xffffffff)
    return (b"\x89PNG\r\n\x1a\n" + bloque(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + bloque(b"IDAT", zlib.compress(crudo, 6)) + bloque(b"IEND", b""))


def foto(an, camino=None, ruta_cuerpo=None, way_cuerpo=None, lado=8.0, px=0.02):
    """Vista desde ARRIBA centrada en el perro (adelante = arriba de la imagen). Colores: gris piso, ROJO obstaculo,
    rosa punto suelto (no cuenta), NARANJA borde (1.4), VIOLETA bajada, AMARILLO sin datos, CELESTE nube del L1 de
    ahora, VERDE el camino del planificador, LILA la ruta de A*, blanco el cuerpo, anillos cada 1 m."""
    n = int(lado / px)
    img = np.full((n, n, 3), 18, np.uint8)
    c0 = n // 2

    def pinta(m, color, r=1):
        if m is None or len(m) == 0:
            return
        fil = (c0 - np.round(m[:, 0] / px)).astype(np.int64)
        col = (c0 - np.round(m[:, 1] / px)).astype(np.int64)
        for di in range(-r + 1, r):
            for dj in range(-r + 1, r):
                ok = (fil + di >= 0) & (fil + di < n) & (col + dj >= 0) & (col + dj < n)
                img[fil[ok] + di, col[ok] + dj] = color
    yy, xx = np.mgrid[0:n, 0:n]
    rr = np.hypot(yy - c0, xx - c0) * px
    for k in (1, 2, 3):
        img[np.abs(rr - k) < px * 0.6] = (60, 60, 60)
    c = an.get("_clases", {})
    pinta(c.get("piso"), (70, 70, 70))
    pinta(c.get("sin_datos"), (200, 190, 40), 2)
    pinta(c.get("bajada"), (150, 70, 200), 2)
    pinta(c.get("borde"), (255, 140, 0), 2)
    pinta(c.get("suelto"), (255, 150, 190), 2)
    pinta(c.get("obstaculo"), (230, 40, 40), 2)
    pinta(an.get("_nube"), (60, 210, 255), 1)
    if ruta_cuerpo is not None:
        pinta(np.c_[ruta_cuerpo, np.zeros(len(ruta_cuerpo))], (190, 120, 255), 2)
    if camino is not None:
        pinta(np.c_[camino, np.zeros(len(camino))], (40, 230, 90), 2)
    if way_cuerpo is not None:
        pinta(np.array([[way_cuerpo[0], way_cuerpo[1], 0.0]]), (255, 0, 255), 5)
    # el cuerpo
    for x in np.arange(-NARIZ, NARIZ, px / 2):
        pinta(np.array([[x, ANCHO / 2, 0], [x, -ANCHO / 2, 0]]), (255, 255, 255))
    for y in np.arange(-ANCHO / 2, ANCHO / 2, px / 2):
        pinta(np.array([[NARIZ, y, 0], [-NARIZ, y, 0]]), (255, 255, 255))
    pinta(np.array([[NARIZ + 0.03, 0.0, 0.0]]), (255, 255, 255), 3)
    big = np.repeat(np.repeat(img, 2, axis=0), 2, axis=1)
    return _png(big)


# ------------------------------------------------------------------------------------------------------ nodo
def main():
    import rclpy
    from geometry_msgs.msg import PointStamped
    from nav_msgs.msg import Odometry, Path
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import String

    from .filtros import xyz_de_nube

    def xyz_campos(m, campos_q=("x", "y", "z")):
        n = m.width * m.height
        f = {x.name: x.offset for x in m.fields}
        if n == 0 or not all(c in f for c in campos_q):
            return None
        crudo = np.frombuffer(bytes(m.data), np.uint8, count=n * m.point_step).reshape(n, m.point_step)
        return np.stack([np.ascontiguousarray(crudo[:, f[c]:f[c] + 4]).view(np.float32)[:, 0] for c in campos_q], 1)

    class QueVe(Node):
        def __init__(self):
            super().__init__("go2_que_ve")
            self.est = {}
            self.terreno = None
            self.nube = None
            self.pose = None
            self.camino = None
            self.ruta = None
            self.way = None
            for nom, top in (("guardian", "/go2/guardian_estado"), ("planlocal", "/go2/planlocal_estado"),
                             ("metas", "/go2/metas_estado"), ("ubicar", "/go2/ubicar_estado"),
                             ("fastlio", "/go2/fastlio_estado"), ("patas", "/go2/patas_estado"),
                             ("sensores", "/go2/sensores_estado")):
                self.create_subscription(String, top, lambda m, k=nom: self._json(k, m), 5)
            self.create_subscription(PointCloud2, "/terrain_map_go2", self.cb_terreno, 2)
            self.create_subscription(PointCloud2, "/utlidar/transformed_cloud", self.cb_nube, qos_profile_sensor_data)
            self.create_subscription(Odometry, "/state_estimation", self.cb_odom, qos_profile_sensor_data)
            self.create_subscription(Path, "/path", self.cb_path, 5)
            self.create_subscription(Path, "/go2/ruta", self.cb_ruta, 5)
            self.create_subscription(PointStamped, "/way_point", self.cb_way, 5)

        def _json(self, k, m):
            try:
                self.est[k] = json.loads(m.data)
            except ValueError:
                pass

        def cb_terreno(self, m):
            self.terreno = xyz_campos(m, ("x", "y", "z", "intensity"))

        def cb_nube(self, m):
            n = m.width * m.height
            f = {x.name: x.offset for x in m.fields}
            if n and all(c in f for c in "xyz"):
                self.nube, _ = xyz_de_nube(m.data, n, m.point_step, [f[c] for c in "xyz"])

        def cb_odom(self, m):
            p, q = m.pose.pose.position, m.pose.pose.orientation
            self.pose = (p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

        def cb_path(self, m):
            self.camino = np.array([[p.pose.position.x, p.pose.position.y] for p in m.poses]) if m.poses else None

        def cb_ruta(self, m):
            self.ruta = np.array([[p.pose.position.x, p.pose.position.y] for p in m.poses]) if m.poses else None

        def cb_way(self, m):
            self.way = (m.point.x, m.point.y)

    rclpy.init()
    nodo = QueVe()
    carpeta = os.path.expanduser("~/.go2_v2/que_ve")
    os.makedirs(carpeta, exist_ok=True)
    sello = time.strftime("%Y%m%d_%H%M%S")
    registro = open(os.path.join(carpeta, "que_ve_%s.jsonl" % sello), "w")
    tty = sys.stdin.isatty()
    ultimo_an = None
    n_fotos = 0

    def guardar_foto(an):
        nonlocal n_fotos
        pose = nodo.pose
        ruta_c = way_c = None
        if pose is not None and nodo.ruta is not None and len(nodo.ruta):
            ruta_c = al_cuerpo(nodo.ruta, pose)
        if pose is not None and nodo.way is not None:
            way_c = al_cuerpo(np.array([nodo.way]), pose)[0]
        cam = None
        if nodo.camino is not None and len(nodo.camino):
            cam = nodo.camino.copy()            # /path ya esta en 'vehicle' = centro del cuerpo
        n_fotos += 1
        ruta = os.path.join(carpeta, "que_ve_%s_%d.png" % (sello, n_fotos))
        with open(ruta, "wb") as f:
            f.write(foto(an, cam, ruta_c, way_c))
        return ruta

    print("go2v2 que-ve: Ctrl+C sale (y guarda una foto). %s" % ("'f' + Enter = foto ahora" if tty else ""))
    t_sig = time.monotonic()
    try:
        while rclpy.ok():
            rclpy.spin_once(nodo, timeout_sec=0.05)
            if time.monotonic() < t_sig:
                continue
            t_sig = time.monotonic() + 0.5
            pose = nodo.pose
            an = analizar(nodo.terreno, pose, nodo.nube)
            ultimo_an = an
            ver = veredicto(nodo.est, an)
            e = nodo.est
            g, pl, me, fl, ub = (e.get(k) or {} for k in ("guardian", "planlocal", "metas", "fastlio", "ubicar"))
            lineas = [time.strftime("%H:%M:%S") + "  go2v2 que-ve",
                      "POSE      %s   SLAM: %s puntos encajan, quieto=%s%s" % (
                          "x %.2f y %.2f rumbo %.0f" % (pose[0], pose[1], math.degrees(pose[2])) if pose else "SIN POSE",
                          fl.get("efectivos"), fl.get("quieto"),
                          (", ubicado %s (coincide %s)" % (ub.get("modo"), ub.get("coincide"))) if ub else ""),
                      "META      %s | a %s m | ruta %s m" % (me.get("modo"), me.get("distancia"), me.get("ruta_m")),
                      "PLANLOCAL %s | camino %s m, giro %s | holgura %s m | puede girar %s" % (
                          pl.get("motivo"), pl.get("largo"), pl.get("giro"), pl.get("holgura"), pl.get("puede_girar")),
                      "GUARDIAN  %s | orden %s | freno %s | parado por: %s" % (
                          "CAMINA" if g.get("moviendo") else "quieto", g.get("orden"), g.get("freno"), g.get("parado_por")),
                      "DELANTE (pasillo del cuerpo, desde la nariz):"]
            for k, nom in (("terreno_obstaculo", "terreno: obstaculo"), ("terreno_borde", "terreno: BORDE 1.4"),
                           ("terreno_bajada", "terreno: bajada 1.3"), ("terreno_sin_datos", "terreno: sin datos"),
                           ("terreno_sueltos_delante", "terreno: suelto (no cuenta)"), ("nube_delante", "nube L1 ahora")):
                q = an.get(k)
                if q is None:
                    txt = "-"
                elif k in ("terreno_borde", "terreno_bajada", "terreno_sin_datos"):
                    txt = "a %.2f m" % q[0]
                else:
                    txt = "a %.2f m (alto %.2f m, %d puntos)" % q
                lineas.append("  %-28s %s" % (nom, txt))
            lineas.append("  puntos sueltos pegados al perro (nube): %d" % an["nube_sueltos_cerca"])
            lineas.append("POR QUE: " + ver)
            if tty:
                sys.stdout.write("\033[2J\033[H" + "\n".join(lineas) + "\n")
            else:
                sys.stdout.write(" | ".join(lineas[3:5] + [lineas[-1]]) + "\n")
            sys.stdout.flush()
            reg = {k: v for k, v in an.items() if not k.startswith("_")}
            reg.update({"t": time.time(), "pose": pose, "por_que": ver, "planlocal": pl, "guardian_freno": g.get("freno"),
                        "parado_por": g.get("parado_por"), "metas": me.get("modo"), "ubicar": ub.get("modo")})
            registro.write(json.dumps(reg) + "\n")
            registro.flush()
            if tty and select.select([sys.stdin], [], [], 0)[0]:
                if sys.stdin.readline().strip().lower().startswith("f"):
                    print("foto: " + guardar_foto(an))
                    time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        if ultimo_an is not None:
            print("\nfoto: " + guardar_foto(ultimo_an))
        print("registro: " + registro.name)
        registro.close()
        nodo.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
