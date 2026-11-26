"""Modo exterior: navegación al aire libre siguiendo caminos por rugosidad.

El L1 LiDAR mide la RUGOSIDAD del suelo: en concreto/asfalto los puntos del
suelo tienen variación de z < 1.5 cm; en césped ~4 cm; en tierra con piedras >4 cm.

El robot detecta el CAMINO (lo más liso) y lo sigue sin meterse entre los árboles.

Para mapear: avanza por el camino detectado, eligiendo siempre el frente de
exploración sobre la superficie lisa. No va detrás de árboles ni se mete al
césped a menos que no haya camino adelante.

GPS (opcional, sin RTK): heading aproximado para elegir dirección en bifurcaciones
y metas a larga distancia. Se autocalibra comparando desplazamientos GPS vs SLAM.

Clases:
  SuperficieExterior — grilla de rugosidad (40 cm, vectorizada con bincount)
  ExploradorCamino  — metas de exploración sobre el frente del camino
  GPSLocal          — lat/lon → marco del mapa con auto-calibración de rotación
"""
import math
import numpy as np

# ── clasificación de superficie ──────────────────────────────────────────────
CAMINO      =  0   # concreto, asfalto, piso liso      (rug < rug_camino)
PASABLE     =  1   # césped corto, tierra compacta      (rug < rug_pasable)
DIFICIL     =  2   # césped alto, piedras, raíces       (rug >= rug_pasable)
DESCONOCIDO = -1

# código especial para ruta.py: celdas fuera del camino detectado
COD_FUERA_CAMINO = 1.8


class SuperficieExterior:
    """Grilla de rugosidad del suelo (celdas grandes, 40 cm por defecto).

    Vectorizado con np.bincount: no hay bucle Python sobre celdas.
    EMA (alfa=0.3) para suavizar lecturas ruidosas sin perder cambios reales.

    Parámetros
    ----------
    res           : m   tamaño de celda (default 0.4)
    lado          : m   extensión total (default 80 → 200×200 = 40 000 celdas)
    rug_camino    : m   rugosidad máxima para CAMINO (default 0.015 = 1.5 cm)
    rug_pasable   : m   rugosidad máxima para PASABLE (default 0.04 = 4 cm)
    min_puntos    : int mínimo de puntos del suelo para estimar rugosidad
    altura_suelo  : m   puntos con height < esto son "suelo"
    alfa          : EMA peso de la muestra nueva (0–1)
    """

    def __init__(self, res=0.4, lado=80.0, rug_camino=0.015, rug_pasable=0.04,
                 min_puntos=4, altura_suelo=0.08, alfa=0.3):
        self.res = float(res)
        self.n = int(round(lado / res))       # típico 200
        self.half = self.n // 2
        self.flat_n = self.n * self.n

        self.tipo      = np.full((self.n, self.n), DESCONOCIDO, np.int8)
        self.rugosidad = np.full((self.n, self.n), -1.0, np.float32)
        self.conteo    = np.zeros((self.n, self.n), np.int32)

        self.rug_camino  = rug_camino
        self.rug_pasable = rug_pasable
        self.min_puntos  = min_puntos
        self.altura_suelo = altura_suelo
        self.alfa = alfa

    # ── helpers ───────────────────────────────────────────────────────────
    def celda(self, x, y):
        return (int(math.floor(x / self.res)) + self.half,
                int(math.floor(y / self.res)) + self.half)

    def centro(self, i, j):
        return ((i - self.half + 0.5) * self.res,
                (j - self.half + 0.5) * self.res)

    def en_rango(self, i, j):
        return 0 <= i < self.n and 0 <= j < self.n

    def es_camino(self, x, y):
        i, j = self.celda(x, y)
        if self.en_rango(i, j):
            return self.tipo[i, j] == CAMINO
        return False

    # ── actualización principal ───────────────────────────────────────────
    def actualizar(self, xyz_h):
        """Actualiza rugosidad con puntos del terrain map.

        xyz_h : (n, 4) float — x, y, z, height_above_ground
        """
        if xyz_h is None or len(xyz_h) == 0:
            return
        p = np.asarray(xyz_h, np.float64)
        # solo puntos del suelo
        mask_suelo = p[:, 3] < self.altura_suelo
        suelo = p[mask_suelo]
        if len(suelo) < self.min_puntos:
            return
        # bin en celdas
        ci = np.floor(suelo[:, 0] / self.res).astype(np.int64) + self.half
        cj = np.floor(suelo[:, 1] / self.res).astype(np.int64) + self.half
        ok = (ci >= 0) & (ci < self.n) & (cj >= 0) & (cj < self.n)
        ci, cj, z = ci[ok], cj[ok], suelo[ok, 2]
        if len(ci) == 0:
            return

        k = ci * self.n + cj
        cnt = np.bincount(k, minlength=self.flat_n)
        sum_z  = np.bincount(k, weights=z,     minlength=self.flat_n)
        sum_z2 = np.bincount(k, weights=z * z, minlength=self.flat_n)

        valido = cnt >= self.min_puntos
        idx = np.where(valido)[0]
        if len(idx) == 0:
            return

        mean = sum_z[idx] / cnt[idx]
        var  = sum_z2[idx] / cnt[idx] - mean * mean
        std  = np.sqrt(np.maximum(var, 0.0)).astype(np.float32)

        # EMA
        rug_flat = self.rugosidad.reshape(-1)
        viejo = rug_flat[idx]
        nuevo = np.where(viejo < 0, std,
                         (1.0 - self.alfa) * viejo + self.alfa * std)
        rug_flat[idx] = nuevo

        # acumular conteo
        self.conteo.reshape(-1)[idx] += cnt[idx].astype(np.int32)

        # clasificar
        tipo_flat = self.tipo.reshape(-1)
        tipo_flat[idx] = np.where(
            nuevo < self.rug_camino, CAMINO,
            np.where(nuevo < self.rug_pasable, PASABLE, DIFICIL)).astype(np.int8)

    # ── frontera de exploración ───────────────────────────────────────────
    def frontera_camino(self):
        """Celdas CAMINO que tienen al menos un vecino DESCONOCIDO (4-vecinos)."""
        es_cam  = self.tipo == CAMINO
        es_desc = self.tipo == DESCONOCIDO
        tiene_desc = np.zeros_like(es_cam)
        tiene_desc[:-1, :] |= es_desc[1:, :]
        tiene_desc[1:, :]  |= es_desc[:-1, :]
        tiene_desc[:, :-1] |= es_desc[:, 1:]
        tiene_desc[:, 1:]  |= es_desc[:, :-1]
        return es_cam & tiene_desc

    def frontera_pasable(self):
        """Fallback: celdas PASABLE con vecino DESCONOCIDO."""
        es_pas  = self.tipo == PASABLE
        es_desc = self.tipo == DESCONOCIDO
        tiene_desc = np.zeros_like(es_pas)
        tiene_desc[:-1, :] |= es_desc[1:, :]
        tiene_desc[1:, :]  |= es_desc[:-1, :]
        tiene_desc[:, :-1] |= es_desc[:, 1:]
        tiene_desc[:, 1:]  |= es_desc[:, :-1]
        return es_pas & tiene_desc

    # ── celdas fuera del camino para publicar a ruta.py ───────────────────
    def celdas_fuera_camino(self, rx, ry, radio=10.0):
        """Devuelve (x, y) de celdas DIFICIL/DESCONOCIDO dentro de 'radio' m del robot.

        Estas se publican como puntos sintéticos con intensity=COD_FUERA_CAMINO
        para que ruta.py les suba el costo.  Solo las que no son CAMINO ni PASABLE
        y que ya fueron vistas (algún vecino tiene conteo > 0 → la celda fue
        cubierta pero no tiene suficientes puntos de suelo, o es genuinamente
        dificil).
        """
        ci, cj = self.celda(rx, ry)
        r_celdas = int(math.ceil(radio / self.res))
        i0 = max(ci - r_celdas, 0)
        i1 = min(ci + r_celdas + 1, self.n)
        j0 = max(cj - r_celdas, 0)
        j1 = min(cj + r_celdas + 1, self.n)

        sub = self.tipo[i0:i1, j0:j1]
        # solo DIFICIL con datos (conteo > 0 en la celda o vecinas)
        es_dificil = sub == DIFICIL

        if not es_dificil.any():
            return np.empty((0, 2), np.float32)

        ii_local, jj_local = np.where(es_dificil)
        ii = ii_local + i0
        jj = jj_local + j0
        xx = (ii - self.half + 0.5) * self.res
        yy = (jj - self.half + 0.5) * self.res

        # filtrar por distancia real
        d = np.sqrt((xx - rx)**2 + (yy - ry)**2)
        mask = d <= radio
        return np.column_stack((xx[mask], yy[mask])).astype(np.float32)


class GPSLocal:
    """Convierte GPS (lat/lon) al marco del mapa de Point-LIO.

    Se autocalibra comparando desplazamientos GPS vs SLAM después de unos metros
    de caminata.  Precisión ~3-5 m (GPS sin RTK), suficiente para heading.

    Uso:
      gps = GPSLocal()
      # cada fix GPS:
      gps.fix(lat, lon, slam_x, slam_y)
      # cuando calibrado:
      pos = gps.a_mapa(lat_destino, lon_destino)    # (x, y) en mapa
      ang = gps.bearing(mi_x, mi_y, lat_d, lon_d)   # rad en mapa
    """

    def __init__(self, min_desplazamiento=2.0, max_muestras=20):
        self.lat0 = None
        self.lon0 = None
        self.yaw_offset = None
        self.muestras = []   # [(enu_x, enu_y, map_x, map_y)]
        self.min_desp = min_desplazamiento
        self.max_muestras = max_muestras
        self.calibrado = False

    def fix(self, lat, lon, map_x, map_y):
        """Procesa un fix GPS con la pose SLAM correspondiente."""
        if abs(lat) < 0.01 and abs(lon) < 0.01:
            return   # fix inválido (0, 0)
        if self.lat0 is None:
            self.lat0, self.lon0 = lat, lon
        enu_x, enu_y = self._a_enu(lat, lon)
        self.muestras.append((enu_x, enu_y, map_x, map_y))
        if len(self.muestras) > self.max_muestras:
            self.muestras = self.muestras[-self.max_muestras:]
        if len(self.muestras) >= 3:
            self._calibrar()

    def _a_enu(self, lat, lon):
        cos_lat = math.cos(math.radians(self.lat0))
        return ((lon - self.lon0) * cos_lat * 111320.0,
                (lat - self.lat0) * 111320.0)

    def _calibrar(self):
        """Estima la rotación ENU→mapa por mínimos vectores de desplazamiento."""
        angulos = []
        for i in range(1, len(self.muestras)):
            prev, curr = self.muestras[i - 1], self.muestras[i]
            de = curr[0] - prev[0]
            dn = curr[1] - prev[1]
            dm_x = curr[2] - prev[2]
            dm_y = curr[3] - prev[3]
            d_enu = math.hypot(de, dn)
            d_map = math.hypot(dm_x, dm_y)
            if d_enu > self.min_desp and d_map > self.min_desp * 0.5:
                ang_enu = math.atan2(dn, de)
                ang_map = math.atan2(dm_y, dm_x)
                angulos.append(ang_map - ang_enu)
        if len(angulos) >= 2:
            s = sum(math.sin(a) for a in angulos) / len(angulos)
            c = sum(math.cos(a) for a in angulos) / len(angulos)
            self.yaw_offset = math.atan2(s, c)
            self.calibrado = True

    def a_mapa(self, lat, lon):
        """Convierte GPS → coordenadas del mapa.  None si no calibrado."""
        if self.lat0 is None or self.yaw_offset is None:
            return None
        enu_x, enu_y = self._a_enu(lat, lon)
        c, s = math.cos(self.yaw_offset), math.sin(self.yaw_offset)
        return (c * enu_x - s * enu_y,
                s * enu_x + c * enu_y)

    def bearing(self, desde_x, desde_y, lat, lon):
        """Bearing en el marco del mapa desde (x, y) hacia (lat, lon).  None si no calibrado."""
        pos = self.a_mapa(lat, lon)
        if pos is None:
            return None
        return math.atan2(pos[1] - desde_y, pos[0] - desde_x)


class ExploradorCamino:
    """Genera metas de exploración sobre el camino detectado.

    Estrategia:
      1. Buscar celdas CAMINO en la frontera (adyacentes a DESCONOCIDO).
      2. Puntuar cada celda candidata por:
         - cos(diff_yaw) × 0.50  → preferencia "adelante" (dirección actual)
         - cos(diff_gps) × 0.35  → hacia el heading GPS (si hay)
         - penalización por distancia lejana/cercana a dist_meta
      3. Elegir la de mayor puntaje.
      4. Si no hay frontera en CAMINO, intentar PASABLE.
      5. Si nada, la exploración terminó.

    Parámetros
    ----------
    dist_meta   : m  distancia ideal al siguiente waypoint (default 4)
    dist_renovar: m  cuando llega a menos de esto, genera nueva meta
    dist_min    : m  no elegir metas más cercanas que esto
    """

    def __init__(self, dist_meta=4.0, dist_renovar=1.5, dist_min=1.0):
        self.dist_meta = dist_meta
        self.dist_renovar = dist_renovar
        self.dist_min = dist_min
        self.meta = None
        self.activo = False
        self.terminado = False

    def iniciar(self):
        self.activo = True
        self.meta = None
        self.terminado = False

    def parar(self):
        self.activo = False
        self.meta = None

    def paso(self, x, y, yaw, superficie, gps_bearing=None):
        """Genera o actualiza la meta de exploración.

        Retorna (mx, my) o None si no hay frontera.
        """
        if not self.activo:
            return self.meta

        # ¿aún vamos hacia la meta actual?
        if self.meta is not None:
            d = math.hypot(self.meta[0] - x, self.meta[1] - y)
            if d > self.dist_renovar:
                return self.meta    # seguimos

        # buscar frontera en CAMINO
        frontera = superficie.frontera_camino()
        fi, fj = np.where(frontera)

        if len(fi) == 0:
            # fallback: frontera en PASABLE
            frontera2 = superficie.frontera_pasable()
            fi, fj = np.where(frontera2)
            if len(fi) == 0:
                self.meta = None
                self.terminado = True
                return None

        # coordenadas mundo de las celdas candidatas
        fx = (fi - superficie.half + 0.5) * superficie.res
        fy = (fj - superficie.half + 0.5) * superficie.res

        dx = fx - x
        dy = fy - y
        dist = np.sqrt(dx * dx + dy * dy)
        ang  = np.arctan2(dy, dx)

        # puntaje: preferir adelante
        diff_yaw = ang - yaw
        diff_yaw = (diff_yaw + np.pi) % (2.0 * np.pi) - np.pi
        score = np.cos(diff_yaw) * 0.50

        # bonus GPS
        if gps_bearing is not None:
            diff_gps = ang - gps_bearing
            diff_gps = (diff_gps + np.pi) % (2.0 * np.pi) - np.pi
            score += np.cos(diff_gps) * 0.35

        # preferir ~dist_meta de distancia
        score -= np.abs(dist - self.dist_meta) / self.dist_meta * 0.15

        # filtrar: al menos dist_min
        valido = dist > self.dist_min
        if not valido.any():
            self.meta = None
            return None

        score = np.where(valido, score, -999.0)
        best = int(np.argmax(score))
        self.meta = (float(fx[best]), float(fy[best]))
        return self.meta
