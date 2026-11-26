"""Planificador de rutas propio (Fase 1 del documento "GO2 Adaptive Terrain-Aware Route Planner"):
A* sobre una grilla 2D que se arma con el mapa de terreno. Sin ROS: se prueba sola
(pruebas/prueba_ruta.py).

Por que (grabacion 26/10 14:56): con la meta del otro lado de la puerta, FAR planner mandaba
way_points a (1.8, 0.9), despues a (-0.6, -1.8), despues para atras... y el perro giraba. A* busca el
camino mas corto que ENTRA por donde cabe el perro, y prefiere ir por el centro de los pasos angostos.

Grilla (celdas de 'res' m, fija en el marco del mapa, centrada en el origen):
  -1 desconocido (se puede pasar, cuesta un poco mas)
   0 libre (se vio piso)
   1 obstaculo (algo mas alto que 'altura' sobre el piso)
   2 escalera (go2_terreno la marca: el planificador local NO la pisa de frente; A* si puede pasar por
     ahi y go2_escaleras la baja en reversa / la sube de frente)

27/10: EVIDENCIA en vez de "la ultima nube manda". Antes cada nube reescribia las celdas que tocaba: una
pared vista 100 veces se borraba con UNA nube que en esa celda solo traia piso (y con el mapa inclinado
pasaba seguido: "no ve ciertas paredes"). Ahora cada celda suma (obstaculo) o resta (solo piso) puntos
de evidencia: una pared necesita ~8 nubes seguidas sin pared para borrarse; algo que se movio (una
persona) se limpia igual en 1-2 s.
PISOS (GrillaPisos): una grilla por piso (el z del piso del perro); al subir o bajar una escalera se pasa a
la del otro piso y los mapas no se mezclan.
"""
import heapq
import math

import numpy as np

DESCONOCIDO, LIBRE, OBSTACULO, ESCALERA = -1, 0, 1, 2
# codigos de go2_terreno en la intensidad del mapa de terreno (puntos sinteticos)
COD_BAJADA, COD_BORDE, COD_SIN_DATOS = 1.3, 1.4, 1.5
# codigo del modo exterior: celda fuera del camino detectado (agrega costo, no es obstaculo)
COD_FUERA_CAMINO = 1.8


class Grilla(object):
    def __init__(self, res=0.1, lado=60.0, altura=0.3, altura_baja=0.12, hueco=0.2, radio=0.25,
                 margen=0.5, golpe=0.9, despeje=0.4, lo_min=-1.2, lo_max=3.5, umbral=0.5,
                 olvido_fantasmas=300.0, escalera_s=900.0, min_puntos=2):
        self.res = float(res)
        self.n = int(round(lado / res))
        self.c = np.full((self.n, self.n), DESCONOCIDO, np.int8)
        self.altura = altura          # m sobre el piso: obstaculo
        self.altura_baja = altura_baja  # m: entre altura_baja y altura, no se borra 'libre' (paredes bajas)
        self.hueco = hueco            # (sin uso: los huecos los marca go2_terreno como borde/escalera)
        self.min_puntos = min_puntos  # puntos minimos por celda para confirmar obstaculo (1 punto suelto no cierra una puerta)
        self.radio = radio            # m: medio ancho del perro + algo (celdas mas cerca de un obstaculo: prohibidas)
        self.margen = margen          # m: hasta aca cerca de obstaculos cuesta mas (va por el centro)
        self.golpe, self.despeje = golpe, despeje
        self.lo_min, self.lo_max, self.umbral = lo_min, lo_max, umbral
        self.lo = np.zeros((self.n, self.n), np.float32)      # evidencia de obstaculo (log-odds)
        self.vista = np.zeros((self.n, self.n), bool)
        self.t_esc = np.full((self.n, self.n), -1e18)         # cuando se vio escalera en la celda
        self.escalera_s = escalera_s
        self.t = 0.0
        # PISADAS: celdas por donde paso el cuerpo del perro. Si paso, ahi no hay nada solido: lo que el
        # lidar crea ver ahi (fantasmas) se borra (ver 'filtrar_pisadas')
        # EXTERIOR: celdas marcadas como fuera del camino (por el nodo exterior)
        self.fuera_camino = np.zeros((self.n, self.n), bool)
        self.costo_fuera = 5.0      # costo extra por celda fuera del camino detectado
        self.pisadas = np.zeros((self.n, self.n), bool)
        # FANTASMAS CONFIRMADOS: celdas donde el cuerpo del perro estuvo parado MIENTRAS el mapa decia que
        # ahi habia un obstaculo: eso era mentira (un fantasma). Solo ESTAS se borran despues. 26/10: antes se
        # borraba todo lo bajo (< 0.7 m) en CUALQUIER celda pisada, y si una persona se paraba donde el perro
        # ya habia caminado, sus piernas desaparecian. 27/10: se OLVIDAN a los 'olvido_fantasmas' s (con el
        # domo limpio casi no hay fantasmas; algo real que aparezca despues en esa celda vuelve a verse)
        self.fantasmas = np.zeros((self.n, self.n), bool)
        self.t_fantasma = np.zeros((self.n, self.n))
        self.olvido_fantasmas = olvido_fantasmas

    def celda(self, x, y):
        return (int(math.floor(x / self.res)) + self.n // 2, int(math.floor(y / self.res)) + self.n // 2)

    def centro(self, i, j):
        return ((i - self.n // 2 + 0.5) * self.res, (j - self.n // 2 + 0.5) * self.res)

    def _recalcular(self):
        esc = (self.t - self.t_esc) < self.escalera_s
        c = np.where(self.vista, LIBRE, DESCONOCIDO).astype(np.int8)
        c[esc] = ESCALERA
        c[self.vista & (self.lo > self.umbral)] = OBSTACULO
        c[self.fantasmas & (c == OBSTACULO)] = LIBRE
        self.c[:] = c

    def actualizar(self, xyz_h, piso_z=None, t=None):
        """xyz_h: (n, 4) x, y, z, altura sobre el piso local (la 'intensity' del mapa de terreno).
        Celdas con algun punto mas alto que 'altura' suman evidencia de obstaculo; las que solo traen piso
        restan. Puntos con el codigo de BAJADA de go2_terreno marcan la celda como escalera."""
        self.t = self.t + 0.1 if t is None else float(t)
        if self.olvido_fantasmas > 0 and self.fantasmas.any():
            self.fantasmas &= (self.t - self.t_fantasma) < self.olvido_fantasmas
        if xyz_h is None or len(xyz_h) == 0:
            self._recalcular()
            return
        p = np.asarray(xyz_h, np.float64)
        i = np.floor(p[:, 0] / self.res).astype(np.int64) + self.n // 2
        j = np.floor(p[:, 1] / self.res).astype(np.int64) + self.n // 2
        ok = (i >= 0) & (i < self.n) & (j >= 0) & (j < self.n)
        i, j, p = i[ok], j[ok], p[ok]
        h = p[:, 3]
        k = i * self.n + j
        esc = np.abs(h - COD_BAJADA) < 0.02
        # exterior: puntos sinteticos COD_FUERA_CAMINO (no son obstaculo, solo suben el costo)
        fuera = np.abs(h - COD_FUERA_CAMINO) < 0.02
        obst = (h > self.altura) & ~esc & ~fuera
        # puntos entre altura_baja y altura: ni obstaculo ni libre (no borran paredes bajas)
        medio = (h >= self.altura_baja) & (h <= self.altura) & ~esc & ~fuera
        tocadas = np.unique(k[~esc & ~medio & ~fuera])  # solo piso verdadero (< altura_baja) o obstaculo
        # min_puntos: un solo punto no confirma obstaculo (ruido del L1 no cierra una puerta)
        if self.min_puntos > 1:
            k_obst = k[obst]
            if len(k_obst) > 0:
                uniq_o, cnt_o = np.unique(k_obst, return_counts=True)
                con_obst = uniq_o[cnt_o >= self.min_puntos]
            else:
                con_obst = np.empty(0, dtype=np.int64)
        else:
            con_obst = np.unique(k[obst])
        libres = np.setdiff1d(tocadas, con_obst, assume_unique=False)
        lo = self.lo.reshape(-1)
        lo[con_obst] = np.minimum(lo[con_obst] + self.golpe, self.lo_max)
        lo[libres] = np.maximum(lo[libres] - self.despeje, self.lo_min)
        self.vista.reshape(-1)[tocadas] = True
        if esc.any():
            ke = np.unique(k[esc])
            self.t_esc.reshape(-1)[ke] = self.t
            self.vista.reshape(-1)[ke] = True
        # exterior: marcar celdas fuera del camino
        if fuera.any():
            kf = np.unique(k[fuera])
            self.fuera_camino.reshape(-1)[kf] = True
            self.vista.reshape(-1)[kf] = True
        self._recalcular()

    def reiniciar(self):
        self.c[:] = DESCONOCIDO
        self.lo[:] = 0.0
        self.vista[:] = False
        self.t_esc[:] = -1e18
        self.fuera_camino[:] = False
        self.olvidar_pisadas()

    def pisar(self, x, y, yaw, largo=0.6, ancho=0.36, nube=None, umbral=0.1, alto_max=0.7, achicar=0.05):
        """El cuerpo del perro (rectangulo largo x ancho centrado en x, y, girado yaw) ocupa estas celdas.
        nube (n, 4: x y z altura): el mapa de terreno de AHORA. Los 'obstaculos' (umbral < altura < alto_max)
        que caen bajo el cuerpo (achicado 'achicar' m, para no tocar lo que esta pegado al costado) son
        fantasmas confirmados: esas celdas se borran desde ahora (por 'olvido_fantasmas' s)."""
        r = 0.5 * math.hypot(largo, ancho)
        i0, j0 = self.celda(x - r, y - r)
        i1, j1 = self.celda(x + r, y + r)
        i0, j0 = max(0, i0), max(0, j0)
        i1, j1 = min(self.n - 1, i1), min(self.n - 1, j1)
        if i0 > i1 or j0 > j1:
            return 0
        ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij")
        cx = (ii - self.n // 2 + 0.5) * self.res - x
        cy = (jj - self.n // 2 + 0.5) * self.res - y
        fx = cx * math.cos(yaw) + cy * math.sin(yaw)
        fy = -cx * math.sin(yaw) + cy * math.cos(yaw)
        dentro = (np.abs(fx) <= largo / 2) & (np.abs(fy) <= ancho / 2)
        self.pisadas[i0:i1 + 1, j0:j1 + 1] |= dentro
        sub_c = self.c[i0:i1 + 1, j0:j1 + 1]
        sub_lo = self.lo[i0:i1 + 1, j0:j1 + 1]
        # 30/10: solo lo que queda BIEN adentro del cuerpo (achicado): con la pose unos cm corrida, la pared de al
        # lado caia "debajo" del perro y se borraba (go2_metas ademas ya no pisa si el SLAM no esta sano)
        bien_dentro = (np.abs(fx) <= largo / 2 - achicar) & (np.abs(fy) <= ancho / 2 - achicar)
        borrar = bien_dentro & (sub_c == OBSTACULO)
        sub_lo[borrar] = self.lo_min                      # donde esta el cuerpo no hay nada solido
        sub_c[borrar] = LIBRE
        self.vista[i0:i1 + 1, j0:j1 + 1] |= dentro
        if nube is None or len(nube) == 0:
            return 0
        p = np.asarray(nube)
        p = p[(p[:, 3] > umbral) & (p[:, 3] < alto_max)]
        if len(p) == 0:
            return 0
        # cada punto en el marco del cuerpo: solo los que caen DEBAJO del cuerpo (achicado)
        dx, dy = p[:, 0] - x, p[:, 1] - y
        px = dx * math.cos(yaw) + dy * math.sin(yaw)
        py = -dx * math.sin(yaw) + dy * math.cos(yaw)
        sel = (np.abs(px) <= largo / 2 - achicar) & (np.abs(py) <= ancho / 2 - achicar)
        if not sel.any():
            return 0
        pi = np.floor(p[sel, 0] / self.res).astype(np.int64) + self.n // 2
        pj = np.floor(p[sel, 1] / self.res).astype(np.int64) + self.n // 2
        ok = (pi >= 0) & (pi < self.n) & (pj >= 0) & (pj < self.n)
        pi, pj = pi[ok], pj[ok]
        nuevas = int((~self.fantasmas[pi, pj]).sum())
        self.fantasmas[pi, pj] = True
        self.t_fantasma[pi, pj] = self.t
        return nuevas

    def filtrar_pisadas(self, xyz_h, alto_max=0.7, umbral=0.1):
        """Mascara de los puntos del mapa de terreno que se QUEDAN: se sacan los 'obstaculos' (mas de
        'umbral' sobre el piso, menos de alto_max) que caen en celdas de FANTASMAS CONFIRMADOS (ver pisar).
        Lo que aparece despues en una celda solo pisada (una persona que se paro ahi) se ve normal."""
        p = np.asarray(xyz_h)
        if len(p) == 0:
            return np.zeros(0, bool)
        i = np.floor(p[:, 0] / self.res).astype(np.int64) + self.n // 2
        j = np.floor(p[:, 1] / self.res).astype(np.int64) + self.n // 2
        ok = (i >= 0) & (i < self.n) & (j >= 0) & (j < self.n)
        pis = np.zeros(len(p), bool)
        pis[ok] = self.fantasmas[i[ok], j[ok]]
        return ~(pis & (p[:, 3] > umbral) & (p[:, 3] < alto_max))

    def olvidar_pisadas(self):
        self.pisadas[:] = False
        self.fantasmas[:] = False

    def _arrays(self):
        return {"c": self.c, "lo": self.lo, "vista": self.vista, "pisadas": self.pisadas,
                "fantasmas": self.fantasmas, "esc": (self.t - self.t_esc) < self.escalera_s}

    def _poner(self, d, pre=""):
        c = d[pre + "c"]
        if c.shape != self.c.shape:
            raise ValueError("el mapa guardado tiene otro tamano/resolucion")
        self.c[:] = c
        if pre + "lo" in d:
            self.lo[:] = d[pre + "lo"]
            self.vista[:] = d[pre + "vista"]
            self.t_esc[:] = np.where(d[pre + "esc"], self.t, -1e18)
            # lo que la grilla guardada dice (si alguien la edito a mano, manda eso)
            self.vista |= c != DESCONOCIDO
            obs = c == OBSTACULO
            self.lo[obs] = np.maximum(self.lo[obs], self.umbral + self.golpe)
        else:                                       # mapa viejo (sin evidencia): lo que decia la grilla
            self.vista[:] = c != DESCONOCIDO
            self.lo[:] = np.where(c == OBSTACULO, self.lo_max, self.lo_min)
        self.pisadas[:] = d[pre + "pisadas"]
        # mapas viejos (sin 'fantasmas'): no se borra nada (lo seguro)
        self.fantasmas[:] = d[pre + "fantasmas"] if (pre + "fantasmas") in d else False
        self.t_fantasma[:] = self.t
        self._recalcular()

    def guardar(self, ruta):
        np.savez_compressed(ruta, res=self.res, **self._arrays())

    def cargar(self, ruta):
        d = np.load(ruta)
        if abs(float(d["res"]) - self.res) > 1e-9:
            raise ValueError("el mapa guardado tiene otro tamano/resolucion")
        self._poner({k: d[k] for k in d.files})

    def costos(self, i0, i1, j0, j1):
        """Ventana [i0:i1, j0:j1]: (prohibido bool, costo extra float)."""
        sub = self.c[i0:i1, j0:j1]
        obs = sub == OBSTACULO
        # distancia (en celdas) al obstaculo mas cercano, por barridos (sin scipy)
        INF = 10 ** 6
        d = np.where(obs, 0, INF).astype(np.int64)
        r_max = int(math.ceil(self.margen / self.res)) + 1
        for _ in range(r_max):
            dn = d.copy()
            dn[1:, :] = np.minimum(dn[1:, :], d[:-1, :] + 1)
            dn[:-1, :] = np.minimum(dn[:-1, :], d[1:, :] + 1)
            dn[:, 1:] = np.minimum(dn[:, 1:], d[:, :-1] + 1)
            dn[:, :-1] = np.minimum(dn[:, :-1], d[:, 1:] + 1)
            if np.array_equal(dn, d):
                break
            d = dn
        dist = d * self.res
        prohibido = dist < self.radio
        extra = np.where(dist < self.margen, (self.margen - dist) / self.margen * 1.0, 0.0)
        extra = extra + np.where(sub == DESCONOCIDO, 0.5, 0.0) + np.where(sub == ESCALERA, 1.0, 0.0)
        # exterior: celdas fuera del camino cuestan más (el A* prefiere el camino)
        sub_fuera = self.fuera_camino[i0:i1, j0:j1]
        if sub_fuera.any():
            extra = extra + np.where(sub_fuera, self.costo_fuera, 0.0)
        return prohibido, extra

    def planificar(self, inicio, meta, borde=3.0, lo_mas_cerca=False):
        """A* de inicio a meta (x, y en el mapa). Devuelve la lista de puntos (x, y) o None si no hay
        camino. El perro puede estar pegado a algo (se libera alrededor del inicio); si la meta cae en
        un lugar prohibido, se usa la celda libre mas cercana (hasta 0.6 m).
        lo_mas_cerca: si no hay camino a la meta (esta en la escalera, contra una pared, del otro lado de
        algo cerrado), devuelve el camino al punto ALCANZABLE mas cerca de la meta."""
        si, sj = self.celda(*inicio)
        gi, gj = self.celda(*meta)
        b = int(round(borde / self.res))
        i0, i1 = max(0, min(si, gi) - b), min(self.n, max(si, gi) + b + 1)
        j0, j1 = max(0, min(sj, gj) - b), min(self.n, max(sj, gj) + b + 1)
        if not (i0 <= si < i1 and j0 <= sj < j1 and i0 <= gi < i1 and j0 <= gj < j1):
            return None
        prohibido, extra = self.costos(i0, i1, j0, j1)
        H, W = prohibido.shape
        s = (si - i0, sj - j0)
        g = (gi - i0, gj - j0)
        rl = int(math.ceil(self.radio / self.res))       # el perro puede arrancar pegado a algo
        prohibido[max(0, s[0] - rl):s[0] + rl + 1, max(0, s[1] - rl):s[1] + rl + 1] &= \
            (self.c[i0:i1, j0:j1][max(0, s[0] - rl):s[0] + rl + 1, max(0, s[1] - rl):s[1] + rl + 1] == OBSTACULO)
        prohibido[s] = False
        if prohibido[g]:
            libres = np.argwhere(~prohibido)
            if len(libres) == 0:
                return None
            dd = np.hypot(libres[:, 0] - g[0], libres[:, 1] - g[1])
            k = int(np.argmin(dd))
            if dd[k] * self.res <= 0.6:
                g = (int(libres[k, 0]), int(libres[k, 1]))
            elif not lo_mas_cerca:
                return None
        vecinos = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                   (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)]
        INF = float("inf")
        costo = np.full((H, W), INF)
        padre = np.full((H, W, 2), -1, np.int32)
        costo[s] = 0.0
        abierta = [(math.hypot(g[0] - s[0], g[1] - s[1]), 0.0, s)]
        while abierta:
            _, c, u = heapq.heappop(abierta)
            if u == g:
                break
            if c > costo[u]:
                continue
            for di, dj, w in vecinos:
                v = (u[0] + di, u[1] + dj)
                if not (0 <= v[0] < H and 0 <= v[1] < W) or prohibido[v]:
                    continue
                nc = c + w * (1.0 + extra[v])
                if nc < costo[v]:
                    costo[v] = nc
                    padre[v] = u
                    heapq.heappush(abierta, (nc + math.hypot(g[0] - v[0], g[1] - v[1]), nc, v))
        if costo[g] == INF:
            if not lo_mas_cerca:
                return None
            # la celda alcanzada mas cerca de la meta (empate: la mas barata)
            # puntaje = distancia que falta + 0.15 x lo que cuesta llegar: no da una vuelta de 14 m para
            # quedar 0.6 m mas cerca (26/10: saltaba entre dos destinos y el perro giraba)
            alc = np.argwhere(costo < INF)
            dm = np.hypot(alc[:, 0] - g[0], alc[:, 1] - g[1])
            punt = dm + 0.15 * costo[alc[:, 0], alc[:, 1]]
            k = int(np.argmin(punt))
            g = (int(alc[k, 0]), int(alc[k, 1]))
            meta = self.centro(g[0] + i0, g[1] + j0)
        camino = []
        u = g
        while u != s:
            camino.append(self.centro(u[0] + i0, u[1] + j0))
            u = (int(padre[u][0]), int(padre[u][1]))
        camino.append(tuple(inicio[:2]))
        camino.reverse()
        if tuple(meta[:2]) != camino[-1] and not prohibido[self.celda(*meta)[0] - i0, self.celda(*meta)[1] - j0]:
            camino[-1] = tuple(meta[:2])
        return camino


def punto_adelante(camino, adelante=1.2):
    """El punto del camino a 'adelante' m (sobre el camino) del inicio: el way_point para el planificador
    local (que esquiva solo a 100 Hz). Si el camino es mas corto, la meta."""
    if not camino:
        return None
    hecho = 0.0
    for a, b in zip(camino, camino[1:]):
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        if hecho + L >= adelante and L > 0:
            f = (adelante - hecho) / L
            return (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]))
        hecho += L
    return camino[-1]


def largo(camino):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(camino, camino[1:]))


class GrillaPisos(object):
    """Una Grilla por piso. 'actualizar' recibe el z del piso donde esta parado el perro: si se aleja mas de
    'salto' m del piso actual durante 'confirmar_s' s (subio o bajo una escalera), pasa a la grilla de ese
    piso (o crea una). Todo lo demas (c, planificar, pisar, ...) es de la grilla del piso actual."""

    def __init__(self, salto=1.2, confirmar_s=2.0, **kw):
        self.kw = kw
        self.salto = salto
        self.confirmar_s = confirmar_s
        self.pisos = [[None, Grilla(**kw)]]        # [z del piso, grilla]
        self.actual = 0
        self.t_otro = None
        self.cambios = []

    def __getattr__(self, k):
        return getattr(self.pisos[self.actual][1], k)

    @property
    def z_piso(self):
        return self.pisos[self.actual][0]

    def elegir_piso(self, piso_z, t):
        z0 = self.pisos[self.actual][0]
        if z0 is None or piso_z is None:
            if z0 is None and piso_z is not None:
                self.pisos[self.actual][0] = float(piso_z)
            return
        if abs(piso_z - z0) <= self.salto:
            self.t_otro = None
            # el z del piso se ajusta despacio (deriva del SLAM)
            self.pisos[self.actual][0] = z0 + 0.02 * (piso_z - z0)
            return
        if self.t_otro is None:
            self.t_otro = t
            return
        if t - self.t_otro < self.confirmar_s:
            return
        self.t_otro = None
        cerca = [k for k, (z, _) in enumerate(self.pisos) if z is not None and abs(z - piso_z) < 0.8]
        if cerca:
            nuevo = min(cerca, key=lambda k: abs(self.pisos[k][0] - piso_z))
        else:
            self.pisos.append([float(piso_z), Grilla(**self.kw)])
            nuevo = len(self.pisos) - 1
        self.cambios.append((t, self.actual, nuevo, round(float(piso_z), 2)))
        self.actual = nuevo

    def actualizar(self, xyz_h, piso_z=None, t=None):
        g = self.pisos[self.actual][1]
        tt = g.t + 0.1 if t is None else float(t)
        self.elegir_piso(piso_z, tt)
        g = self.pisos[self.actual][1]
        p = xyz_h
        if p is not None and len(p) and piso_z is not None:
            p = np.asarray(p)
            # lo que esta mas de ~2 escalones por debajo del piso es de OTRO piso (se ve por el hueco de la
            # escalera): no va en esta grilla. Los puntos sinteticos de go2_terreno (bajada/borde) si
            sint = np.abs(p[:, 3] - COD_BAJADA) < 0.02
            p = p[(p[:, 2] > piso_z - 0.45) | sint]
        g.actualizar(p, piso_z, tt)

    def reiniciar(self):
        self.pisos = [[None, Grilla(**self.kw)]]
        self.actual = 0
        self.t_otro = None

    def guardar(self, ruta):
        d = {"res": self.pisos[0][1].res, "n_pisos": len(self.pisos), "actual": self.actual,
             "z_pisos": np.array([np.nan if z is None else z for z, _ in self.pisos])}
        for k, (_, g) in enumerate(self.pisos):
            for nombre, a in g._arrays().items():
                d["p%d_%s" % (k, nombre)] = a
        np.savez_compressed(ruta, **d)

    def cargar(self, ruta):
        d = np.load(ruta)
        if "n_pisos" not in d.files:                # grilla vieja de un solo piso
            g = Grilla(**self.kw)
            g.cargar(ruta)
            self.pisos = [[None, g]]
            self.actual = 0
            return
        pisos = []
        for k in range(int(d["n_pisos"])):
            g = Grilla(**self.kw)
            g._poner({n[len("p%d_" % k):]: d[n] for n in d.files if n.startswith("p%d_" % k)})
            z = float(d["z_pisos"][k])
            pisos.append([None if math.isnan(z) else z, g])
        self.pisos = pisos
        self.actual = min(int(d["actual"]), len(pisos) - 1)
