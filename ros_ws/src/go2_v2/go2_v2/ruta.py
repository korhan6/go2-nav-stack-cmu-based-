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
                 olvido_fantasmas=300.0, escalera_s=900.0, min_puntos=2, escalera_bloquea=False):
        self.res = float(res)
        # 09/11 noche: explorando (un solo piso) la escalera / caida es PARED para el A* (si no, mandaba metas al otro
        # lado de la escalera y el perro iba derecho al borde)
        self.escalera_bloquea = bool(escalera_bloquea)
        self.n = int(round(lado / res))
        self.c = np.full((self.n, self.n), DESCONOCIDO, np.int8)
        self.altura = altura          # m sobre el piso: obstaculo
        self.altura_baja = altura_baja  # m: entre altura_baja y altura, no se borra 'libre' (paredes bajas)
        self.hueco = hueco            # (sin uso: los huecos los marca go2_terreno como borde/escalera)
        self.min_puntos = min_puntos  # puntos minimos por celda para confirmar obstaculo (1 punto suelto no cierra una puerta)
        self.radio = radio            # m: medio ancho del perro + algo (celdas mas cerca de un obstaculo: prohibidas)
        self.margen = margen          # m: hasta aca cerca de obstaculos cuesta mas (va por el centro)
        self.golpe, self.despeje = golpe, despeje
        self.alcance_despeje = 3.0    # m del L1: hasta aca una celda que se ve 'solo piso' puede borrar (ver actualizar)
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
        # 31/10 noche: DONDE esta lo solido dentro de su celda: la CAJA (x0, x1, y0, y1) de los puntos de obstaculo,
        # promediada entre nubes (NaN = la celda entera). Antes la distancia a una pared se media de centro a centro de
        # celda, en pasos de 10 cm: con radio 0.25 una puerta necesitaba ~0.55-0.6 m segun como cayera contra la grilla
        # (simulado: 0.50 m pasaba 6 de 12 veces) y con el marco engordado por el ruido una puerta de 70 cm podia quedar
        # 'cerrada'. Ahora la distancia es a la caja: exacta en el marco de una puerta, un poco corta (lo seguro) si la
        # pared va en diagonal por la celda. (Con el promedio de los puntos, el marco quedaba hasta 5 cm mas lejos.)
        self.caja = np.full((4, self.n, self.n), np.nan, np.float32)

    def celda(self, x, y):
        return (int(math.floor(x / self.res)) + self.n // 2, int(math.floor(y / self.res)) + self.n // 2)

    def centro(self, i, j):
        return ((i - self.n // 2 + 0.5) * self.res, (j - self.n // 2 + 0.5) * self.res)

    def _recalcular(self):
        esc = (self.t - self.t_esc) < self.escalera_s
        c = np.where(self.vista, LIBRE, DESCONOCIDO).astype(np.int8)
        c[esc] = OBSTACULO if getattr(self, "escalera_bloquea", False) else ESCALERA
        c[self.vista & (self.lo > self.umbral)] = OBSTACULO
        c[self.fantasmas & (c == OBSTACULO)] = LIBRE
        self.c[:] = c

    def cruzadas(self, rayos, piso_z, z_min=0.22, alcance=2.5, largo_max=4.0, min_rayos=2):
        """01/11 (3): celdas por las que PASO un rayo del L1 rumbo a un punto del PISO mas lejos, a una altura entre z_min y
        'altura' sobre el piso: ahi no hay nada que llegue del piso a 'altura' (lo habria tapado). Es lo que borra a
        alguien que estaba al costado o atras y se fue (la regla de visible_l1 no deja borrar ahi: las paredes de al lado).
        Una pared no deja ver el piso de atras: sus celdas nunca se cruzan; y como el rayo tiene que ir a mas de z_min
        sobre la celda, un rayo rasante a lo largo de una pared tampoco las toca. rayos: [(origen L1 (3,), puntos (m, 3)
        del piso de UNA nube)]. Devuelve los indices planos de las celdas (cruzadas por >= min_rayos rayos)."""
        if not rayos or piso_z is None:
            return np.zeros(0, np.int64)
        paso = 0.5 * self.res
        todas = []
        for o, pts in rayos:
            pts = np.asarray(pts, np.float64).reshape(-1, 3)
            o = np.asarray(o, np.float64).reshape(3)
            if len(pts) == 0:
                continue
            dx, dy = pts[:, 0] - o[0], pts[:, 1] - o[1]
            R = np.hypot(dx, dy)
            hl, he = o[2] - piso_z, pts[:, 2] - piso_z
            ok = (R > 0.5) & (R < largo_max) & (hl - he > 0.1)
            if not ok.any():
                continue
            dx, dy, R, he = dx[ok], dy[ok], R[ok], he[ok]
            # altura del rayo a la distancia s: hl - (hl - he) s / R  ->  tramo con z_min <= altura del rayo <= self.altura
            s1 = np.maximum(R * (hl - self.altura) / (hl - he), 0.3)
            s2 = np.minimum(np.minimum(R * (hl - z_min) / (hl - he), R - 0.15), alcance)
            n = np.floor((s2 - s1) / paso).astype(np.int64) + 1
            n[s2 < s1] = 0
            if n.sum() == 0:
                continue
            cual = np.repeat(np.arange(len(n)), n)
            s = s1[cual] + paso * (np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n))
            u = s / R[cual]
            i = np.floor((o[0] + dx[cual] * u) / self.res).astype(np.int64) + self.n // 2
            j = np.floor((o[1] + dy[cual] * u) / self.res).astype(np.int64) + self.n // 2
            dentro = (i >= 0) & (i < self.n) & (j >= 0) & (j < self.n)
            # cada rayo cuenta una vez por celda
            todas.append(np.unique(cual[dentro] * (self.n * self.n) + i[dentro] * self.n + j[dentro]) % (self.n * self.n))
        if not todas:
            return np.zeros(0, np.int64)
        u, c = np.unique(np.concatenate(todas), return_counts=True)
        return u[c >= min_rayos]

    def actualizar(self, xyz_h, piso_z=None, t=None, vision=None, rayos=None):
        """xyz_h: (n, 4) x, y, z, altura sobre el piso local (la 'intensity' del mapa de terreno).
        Celdas con algun punto mas alto que 'altura' suman evidencia de obstaculo; las que solo traen piso
        restan. Puntos con el codigo de BAJADA de go2_terreno marcan la celda como escalera.
        vision = (x, y, z, yaw) del L1: 01/11, una celda solo RESTA (se borra) si desde ahi el L1 podria ver algo de
        la altura de un obstaculo en esa celda (terreno.visible_l1). None = como antes.
        rayos: [(origen, piso)] de las nubes de ahora: las celdas que cruzan tambien restan (ver cruzadas)."""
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
        # 01/11: una celda con UN punto alto (min_puntos) no confirma obstaculo, pero tampoco es 'solo piso': antes RESTABA
        # como libre -> las paredes lejanas o ralas del L1 (1 punto por celda) se iban borrando solas
        libres = np.setdiff1d(tocadas, np.unique(k[obst]), assume_unique=False)
        # 01/11: QUIERE ATRAVESAR PAREDES. El L1 ve el PISO al pie de una pared que tiene al costado, atras o pegada a la
        # nariz, pero no la pared (su campo de vision: terreno.visible_l1). Esa celda traia 'solo piso' y restaba: en ~2 s
        # (despues de que el terreno olvidaba la pared) la pared desaparecia de la grilla y el A* pasaba por ahi (simulado
        # con este codigo: dejando la pared al costado 5 s quedaba el 65 %, atras 6 s el 16 %, y la ruta la cruzaba). Ahora
        # solo resta una celda donde el L1 podria ver algo a la altura de un obstaculo (altura + 10 cm) y a menos de
        # 'alcance_despeje' m (mas lejos el L1 es muy ralo). Marcar obstaculos sigue igual (en cualquier lado).
        if vision is not None and len(libres):
            vx, vy, vz, vyaw = vision
            ci, cj = libres // self.n, libres % self.n
            zc = (piso_z if piso_z is not None else vz - 0.32) + self.altura + 0.10
            from .terreno import visible_l1
            dx, dy = (ci - self.n // 2 + 0.5) * self.res - vx, (cj - self.n // 2 + 0.5) * self.res - vy
            ve = visible_l1(dx, dy, np.full(len(libres), zc - vz), vyaw, alcance=self.alcance_despeje)
            # 01/11 (3): DELANTE DE LA NARIZ (+-50 grados, < 0.6 m del L1) 'altura + 10 cm' no se ve (queda por encima de los
            # 13 grados del L1) y alguien que se paraba pegado al perro y se iba quedaba en la grilla para siempre ("me le pare
            # al frente y cuando me quite me seguia viendo"). Ahi el L1 SI ve la franja justo encima de 'altura' (de 0.32 m
            # en adelante; una pared ahi deja puntos en esa franja y suma): alcanza con poder ver altura + 3 cm. Lo que queda a
            # menos de 0.32 m (zona ciega: la pared pegada a la nariz) y los costados / atras siguen como antes.
            nariz = ~ve & (dx * dx + dy * dy < 0.36) & (dx * math.cos(vyaw) + dy * math.sin(vyaw) >
                                                       math.cos(math.radians(50.0)) * np.hypot(dx, dy))
            if nariz.any():
                zb = zc - 0.07
                ve[nariz] = visible_l1(dx[nariz], dy[nariz], np.full(int(nariz.sum()), zb - vz), vyaw, ciego=0.32,
                                       alcance=0.6)
            libres = libres[ve]
        if rayos:
            cr = np.setdiff1d(self.cruzadas(rayos, piso_z if piso_z is not None else
                                            (vision[2] - 0.32 if vision is not None else None)), np.unique(k[obst]))
            if len(cr):
                libres = np.union1d(libres, cr)
        if len(con_obst):
            # caja (min/max de x e y) de los puntos de obstaculo de cada celda, mezclada con la que ya tenia
            ko = k[obst]
            u, inv = np.unique(ko, return_inverse=True)
            px, py = p[obst, 0], p[obst, 1]
            nuevas = []
            for v, f in ((px, np.minimum), (px, np.maximum), (py, np.minimum), (py, np.maximum)):
                a = np.full(len(u), np.inf if f is np.minimum else -np.inf)
                f.at(a, inv, v)
                nuevas.append(a)
            sel = np.isin(u, con_obst, assume_unique=True)
            u = u[sel]
            for q in range(4):
                cq = self.caja[q].reshape(-1)
                viejo = cq[u]
                cq[u] = np.where(np.isnan(viejo), nuevas[q][sel], 0.7 * viejo + 0.3 * nuevas[q][sel])
        lo = self.lo.reshape(-1)
        lo[con_obst] = np.minimum(lo[con_obst] + self.golpe, self.lo_max)
        lo[libres] = np.maximum(lo[libres] - self.despeje, self.lo_min)
        self.vista.reshape(-1)[tocadas] = True
        if esc.any():
            ke = np.unique(k[esc])
            self.t_esc.reshape(-1)[ke] = self.t
            self.vista.reshape(-1)[ke] = True
            # 09/11: el borde de una caida que antes se marco como pared (go2_terreno lo pasaba como BORDE) deja de serlo
            # cuando llega como escalera, salvo que en esta misma nube haya algo alto de verdad en esa celda
            kl = np.setdiff1d(ke, con_obst, assume_unique=True)
            lo[kl] = np.minimum(lo[kl], self.lo_min)
        # exterior: marcar celdas fuera del camino
        if fuera.any():
            kf = np.unique(k[fuera])
            self.fuera_camino.reshape(-1)[kf] = True
            self.vista.reshape(-1)[kf] = True
        self._recalcular()

    def reiniciar(self):
        self.c[:] = DESCONOCIDO
        self.caja[:] = np.nan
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
                "fantasmas": self.fantasmas, "esc": (self.t - self.t_esc) < self.escalera_s, "caja": self.caja}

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
        # mapas de antes del 31/10 noche: sin la caja dentro de la celda (se usa la celda entera)
        self.caja[:] = d[pre + "caja"] if (pre + "caja") in d else np.nan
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
        dist = self.distancias(i0, i1, j0, j1)
        prohibido = dist < self.radio
        extra = np.where(dist < self.margen, (self.margen - dist) / self.margen * 1.0, 0.0)
        extra = extra + np.where(sub == DESCONOCIDO, 0.5, 0.0) + np.where(sub == ESCALERA, 1.0, 0.0)
        # exterior: celdas fuera del camino cuestan más (el A* prefiere el camino)
        sub_fuera = self.fuera_camino[i0:i1, j0:j1]
        if sub_fuera.any():
            extra = extra + np.where(sub_fuera, self.costo_fuera, 0.0)
        return prohibido, extra

    def distancias(self, i0, i1, j0, j1):
        """Ventana [i0:i1, j0:j1]: distancia (m) del centro de cada celda a lo solido mas cercano (a la CAJA de sus puntos
        dentro de la celda, ver self.caja), hasta max(margen, radio) + 1 celda; mas lejos = inf. Sin scipy."""
        R = int(math.ceil(max(self.margen, self.radio) / self.res)) + 1
        H, W = i1 - i0, j1 - j0
        # ventana con R celdas de borde (lo que esta justo afuera tambien cuenta)
        a0, a1, b0, b1 = max(0, i0 - R), min(self.n, i1 + R), max(0, j0 - R), min(self.n, j1 + R)
        obs = self.c[a0:a1, b0:b1] == OBSTACULO
        dist = np.full((H, W), np.inf)
        if not obs.any():
            return dist
        h = 0.5 * self.res
        ci = (np.arange(a0, a1) - self.n // 2 + 0.5) * self.res
        cj = (np.arange(b0, b1) - self.n // 2 + 0.5) * self.res
        cajas = []
        for q, (cen, s) in enumerate(((ci[:, None], -h), (ci[:, None], h), (cj[None, :], -h), (cj[None, :], h))):
            v = self.caja[q, a0:a1, b0:b1].astype(np.float64)
            v = np.where(np.isnan(v), cen + s, v)              # sin caja: la celda entera
            v[~obs] = np.inf if s < 0 else -np.inf             # sin obstaculo: caja vacia (queda a distancia inf)
            cajas.append(v)
        x0, x1, y0, y1 = cajas
        si, sj = i0 - a0, j0 - b0
        cx = ci[si:si + H][:, None]
        cy = cj[sj:sj + W][None, :]
        for di in range(-R, R + 1):
            for dj in range(-R, R + 1):
                if di * di + dj * dj > (R + 1) * (R + 1):
                    continue
                # lo solido de la celda (i + di, j + dj) visto desde (i, j)
                ia, ja = si + di, sj + dj
                lo_i, lo_j = max(0, -ia), max(0, -ja)
                hi_i, hi_j = min(H, (a1 - a0) - ia), min(W, (b1 - b0) - ja)
                if hi_i <= lo_i or hi_j <= lo_j:
                    continue
                sl = (slice(ia + lo_i, ia + hi_i), slice(ja + lo_j, ja + hi_j))
                px, py = cx[lo_i:hi_i], cy[:, lo_j:hi_j]
                dx = np.maximum(np.maximum(x0[sl] - px, px - x1[sl]), 0.0)
                dy = np.maximum(np.maximum(y0[sl] - py, py - y1[sl]), 0.0)
                d = np.hypot(dx, dy)
                np.minimum(dist[lo_i:hi_i, lo_j:hi_j], d, out=dist[lo_i:hi_i, lo_j:hi_j])
        return dist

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


# ------------------------------------------------------------------------------------------- diagnostico (31/10 noche)
def resumen_ruta(g, camino):
    """Largo, metros por celdas SIN MAPEAR y el paso mas angosto (distancia de la ruta a lo solido) de un camino."""
    if not camino or len(camino) < 2:
        return None
    c = np.asarray(camino, np.float64)
    seg = np.linalg.norm(np.diff(c, axis=0), axis=1)
    ij = np.array([g.celda(x, y) for x, y in c])
    i0, j0 = np.maximum(ij.min(0) - 1, 0)
    i1, j1 = np.minimum(ij.max(0) + 2, g.n)
    dist = g.distancias(i0, i1, j0, j1)
    d = dist[ij[:, 0] - i0, ij[:, 1] - j0]
    desc = g.c[ij[:, 0], ij[:, 1]] == DESCONOCIDO
    k = int(np.argmin(d[1:])) + 1 if len(d) > 1 else 0
    return {"largo": float(seg.sum()), "sin_mapear": float(seg[desc[1:]].sum()),
            "angosto": float(d[k]) if np.isfinite(d[k]) else None, "angosto_xy": tuple(float(v) for v in c[k])}


def _png(rgb):
    import struct
    import zlib
    h, w, _ = rgb.shape
    crudo = b"".join(b"\x00" + rgb[i].tobytes() for i in range(h))

    def bloque(tipo, datos):
        return struct.pack(">I", len(datos)) + tipo + datos + struct.pack(">I", zlib.crc32(tipo + datos) & 0xffffffff)
    return (b"\x89PNG\r\n\x1a\n" + bloque(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + bloque(b"IDAT", zlib.compress(crudo, 6)) + bloque(b"IEND", b""))


def foto_ruta(g, inicio, meta, camino=None, borde=1.5, px=6):
    """Lo que vio el A* (vista de arriba, x a la derecha, y arriba): negro sin mapear, gris piso, blanco solido,
    ROJO donde el cuerpo no entra (a menos del radio de algo), amarillo escalera, verde la ruta, azul el perro,
    magenta la meta. Devuelve bytes PNG."""
    pts = [inicio[:2], meta[:2]] + ([tuple(p) for p in camino] if camino else [])
    ij = np.array([g.celda(x, y) for x, y in pts])
    b = int(round(borde / g.res))
    i0, j0 = np.maximum(ij.min(0) - b, 0)
    i1, j1 = np.minimum(ij.max(0) + b + 1, g.n)
    sub = g.c[i0:i1, j0:j1]
    prohibido, _ = g.costos(i0, i1, j0, j1)
    img = np.zeros(sub.shape + (3,), np.uint8)
    img[:] = (22, 22, 28)
    img[sub == LIBRE] = (70, 74, 82)
    img[(sub != OBSTACULO) & (sub != DESCONOCIDO) & prohibido] = (120, 45, 45)
    img[(sub == DESCONOCIDO) & prohibido] = (60, 25, 25)
    img[sub == ESCALERA] = (200, 170, 40)
    img[sub == OBSTACULO] = (235, 235, 235)

    def marca(x, y, col, r=0):
        i, j = g.celda(x, y)
        img[max(0, i - i0 - r):max(0, i - i0 + r + 1), max(0, j - j0 - r):max(0, j - j0 + r + 1)] = col
    if camino:
        for x, y in camino:
            marca(x, y, (60, 220, 90))
    marca(inicio[0], inicio[1], (60, 140, 255), 1)
    marca(meta[0], meta[1], (230, 60, 230), 1)
    # filas = x (i), columnas = y (j) -> imagen con x a la derecha e y para arriba
    img = np.ascontiguousarray(np.transpose(img, (1, 0, 2))[::-1])
    img = np.repeat(np.repeat(img, px, 0), px, 1)
    return _png(img)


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

    def poner(self, **kw):
        """Cambia parametros (radio, ...) en todas las grillas y en las que se creen despues (31/10: la huella)."""
        self.kw.update(kw)
        for _, g in self.pisos:
            for k, v in kw.items():
                setattr(g, k, v)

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

    def actualizar(self, xyz_h, piso_z=None, t=None, vision=None, rayos=None):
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
        g.actualizar(p, piso_z, tt, vision=vision, rayos=rayos)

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
