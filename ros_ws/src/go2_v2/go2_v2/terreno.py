"""Mapa de terreno con ESCALERAS (sin ROS: se prueba solo, pruebas/prueba_terreno.py). Lo usa go2_terreno
(terreno_nodo.py) en lugar del terrainAnalysis de CMU.

Por que (27/10): el de CMU mide la altura de cada punto sobre el piso "mas bajo" de un vecindario de 60x60 cm.
En una escalera ese vecindario agarra 2-3 escalones: el escalon de arriba queda a 30+ cm sobre el "piso" y
sale como obstaculo. Y su "sin datos" bloquea todo lo que esta 60 cm por debajo del perro: una escalera que
baja queda como un muro. Aca:
  * piso de cada celda de 10 cm = cuantil bajo de sus puntos, a lo sumo el 3o mas bajo (un escalon de 28 cm
    de huella tiene su piso; en la celda de un muro no cuenta el muro);
  * altura de un punto = sobre el piso de SU celda (un escalon da a lo sumo ~20 cm: no es obstaculo; un muro
    con su base a la vista si). Un muro del que solo se ve la parte de arriba, o una caja, salen como BORDE;
  * BORDE = salto de piso entre celdas vecinas mayor que 'escalon_max' (lo que el Go2 no puede subir/bajar):
    obstaculo en la celda de arriba. Escalones de 8-22 cm NO son borde: se pueden pisar;
  * ESCALERA: mirando hacia donde va el perro, el perfil del piso en franjas de 10 cm: tramos planos (huellas)
    y saltos entre ellos (contrahuellas). Dos o mas contrahuellas seguidas del mismo signo, de
    escalon_min..escalon_max, a 15-55 cm una de otra y de 30+ cm de ancho = escalera, con su borde, su
    direccion, la altura del escalon y a que distancia esta. Un piso inclinado (mapa torcido) no da saltos:
    no es escalera. go2_escaleras decide que hacer (bajar en reversa);
  * la BAJADA se publica como obstaculo para el planificador (nunca se tira de frente escalera abajo): la baja
    go2_escaleras. La SUBIDA queda libre (la sube de frente);
  * sin datos delante del perro (como 'noDataObstacle' de CMU): obstaculo (un hueco que el L1 no ve).

Salida (como CMU): puntos x,y,z del mapa con intensidad = altura sobre el piso (m). localPlanner usa
obstacleHeightThre. Los puntos que agrega go2_terreno llevan un CODIGO en la intensidad (todos mas altos que
cualquier umbral de obstaculo): 1.3 = bajada (la grilla de rutas la toma como escalera), 1.4 = borde,
1.5 = sin datos (como las "paredes sin datos" de CMU).
"""
import math

import numpy as np

# codigos en la intensidad de los puntos sinteticos (los lee la grilla de rutas, go2_v2/ruta.py)
COD_BAJADA, COD_BORDE, COD_SIN_DATOS = 1.3, 1.4, 1.5

# 01/11: CAMPO DE VISION del L1 en el Go2 (medido en crudo_2 el 28/10; el mismo de pruebas/prueba_planlocal_lazo.py): va al
# reves e inclinado 15 grados -> ve hasta +13 grados sobre su horizonte ADELANTE, +4 a los COSTADOS y -15 ATRAS (atras solo
# ve el piso), y nada a menos de 0.3 m (zona ciega de FAST-LIO). Una pared al costado del cuerpo, detras, o a menos de ~25 cm
# de la nariz NO SE VE aunque siga ahi: el L1 solo ve el PISO al pie de esa pared.
ELEV_ADELANTE, ELEV_COSTADO, ELEV_ATRAS = 13.0, 4.0, 15.0


def visible_l1(dx, dy, dz, yaw, margen_grados=3.0, ciego=0.4, alcance=6.0):
    """Mascara: donde el L1 (en el origen de dx, dy, dz, mirando hacia 'yaw') puede ver ese punto AHORA. margen_grados > 0 y
    ciego > 0.3: estricto (lo dudoso = NO lo ve: para BORRAR, ruta.Grilla). margen_grados < 0 y ciego ~0.3: generoso (lo
    dudoso = lo ve: para RECORDAR solo lo que de verdad no puede volver a ver; si no, el borde de lo que se vio de una persona
    que se fue quedaba 10 s)."""
    dx, dy, dz = np.asarray(dx, np.float64), np.asarray(dy, np.float64), np.asarray(dz, np.float64)
    r = np.hypot(dx, dy)
    az = np.arctan2(dy, dx) - yaw
    c, s = np.cos(az), np.abs(np.sin(az))
    emax = np.where(c >= 0, ELEV_ADELANTE * c + ELEV_COSTADO * s, ELEV_ATRAS * c + ELEV_COSTADO * s)
    el = np.degrees(np.arctan2(dz, np.maximum(r, 1e-6)))
    return (r * r + dz * dz >= ciego * ciego) & (r <= alcance) & (el <= emax - margen_grados)


class Terreno(object):
    def __init__(self, res=0.1, radio=4.0, decaimiento=2.0, voxel=0.05, cuantil=0.15, min_puntos=2,
                 escalon_min=0.08, escalon_max=0.22, alto_max=1.5,
                 escalones_min=2, frente_x=(0.3, 1.0), frente_y=(-0.6, 0.6), sin_datos=True,
                 mirar_hasta=2.2, ancho_escalera=0.5, sensor_x=0.3, sin_datos_min=1, escalon_min_escalera=0.12,
                 confirmar=3, apoyo=0.04, espejo=True, borde_solo_min=6, sombra=True, memoria_fuera=10.0,
                 caidas=True, caida_hasta=1.2, caida_ancho=0.4, caida_max=0.65,
                 caida_sostener=1.5):
        self.res = float(res)
        self.radio = float(radio)
        self.dec = float(decaimiento)
        # 01/11: MEMORIA DE LO QUE EL L1 NO VE. Antes todo se olvidaba a los 'decaimiento' s (2): una pared que quedaba al
        # costado, atras o pegada a la nariz desaparecia del mapa de terreno a los 2 s (el planificador local y el freno ya
        # no la veian) y la grilla del A* la borraba (ver ruta.Grilla.actualizar): "quiere atravesar paredes y se choca".
        # Ahora un punto que el L1 NO PUEDE volver a ver desde donde esta (visible_l1) se guarda hasta 'memoria_fuera' s;
        # lo que si ve se sigue renovando a los 2 s (una persona que se va delante se borra igual). 0 = como antes.
        self.mem_fuera = float(memoria_fuera)
        self.mem_radio, self.mem_alto, self.mem_max = 3.0, 1.0, 4000   # m, m sobre el piso, puntos (ver agregar)
        self.n_recordados = 0
        self.voxel = float(voxel)
        self.q = float(cuantil)
        self.min_puntos = int(min_puntos)
        self.apoyo = float(apoyo)          # m: el piso de una celda necesita otro punto a menos de esto encima
        # 31/10: PISO ESPEJO (porcelanato): 'go2v2 calibrar-lidar' midio 100 puntos BAJO el piso por nube en la casa
        self.espejo = bool(espejo)
        self.n_reflejos = 0
        # 31/10: BORDES SUELTOS. 'go2v2 que-ve' mostro celdas de borde salpicadas a 1.5-2.5 m: con el piso brillante,
        # lejos casi no vuelve piso y una celda con 2-3 puntos de algo (o de ruido) queda 'alta' contra la de al lado.
        # Una celda de borde SIN ninguna vecina (8) de borde y con menos de 'borde_solo_min' puntos no cuenta (0 = todas).
        # Un borde de verdad (una caja, un muro visto desde arriba) son varias celdas seguidas.
        self.borde_solo_min = int(borde_solo_min)
        # 31/10: SOMBRA DEL BORDE. Desde el L1 (36 cm de alto) los escalones de una escalera que BAJA estan tapados por el
        # borde: un escalon a 'd' por debajo se ve recien a e (H + d) / H del L1 (e = distancia al borde, H = altura del
        # L1 sobre el piso). Con el borde a 1 m no se ve NINGUN escalon (solo 'sin datos'). Las 'bajadas' que el perro
        # veia a 1-1.6 m eran IMAGENES ESPEJO en el porcelanato (lo de abajo de un sillon o una cama, que el L1 no ve
        # directo): aparecen pegadas al borde, dentro de su sombra -> no son escalera. Y una bajada empieza en el piso
        # del perro.
        self.sombra = bool(sombra)
        # 09/11 (Korhan: "con que sea una caida normal que la baje, asi piense que es un barranco, que la baje como si fuera
        # una escalera"). Desde el L1 una bajada casi nunca muestra 2 escalones (los tapa el borde): solo se ve que el piso
        # del perro se TERMINA y despues no hay nada (o hay algo mas abajo). Eso es una CAIDA: se reporta como 'bajada'
        # (caida=True, escalones=0) y go2_escaleras la baja igual (acercar, girar 180, reversa). Solo si el borde esta a
        # menos de 'caida_hasta' m del centro del cuerpo (mas lejos el L1 no ve bien el piso y seria un hueco cualquiera)
        # y es de al menos 'caida_ancho' m de ancho. Ojo: NO sabe cuanto mide la caida (no ve el fondo).
        self.caidas = bool(caidas)
        self.caida_hasta = float(caida_hasta)
        self.caida_ancho = float(caida_ancho)
        # si SE VE el fondo y esta a mas de esto por debajo, no es para bajar (un Go2 en reversa no baja 60 cm de golpe)
        self.caida_max = float(caida_max)
        # 09/11 tarde: en la escalera real la caida salia y se iba (yaw de 0.55 a 0.98 rad con 40 cm de ancho, a veces
        # "descartada") y casi nunca juntaba 3 de 5 iguales: se confirma con el borde a menos de 0.5 m y 45 grados, y una
        # vez confirmada se SOSTIENE 'caida_sostener' s (go2_escaleras necesita verla seguida para arrancar)
        self.caida_sostener = float(caida_sostener)
        self.caida_conf = None          # (t, dict) la ultima caida confirmada
        self.n_descartadas = 0
        self.esc_min = float(escalon_min)
        self.esc_max = float(escalon_max)
        self.alto_max = float(alto_max)
        self.escalones_min = int(escalones_min)
        self.frente_x = frente_x
        self.frente_y = frente_y
        self.sin_datos = bool(sin_datos)
        # una ESCALERA de verdad: escalones de 12+ cm (los de casa: 15-19), huellas de 20-45 cm, todos parecidos,
        # y vista en 'confirmar' de los ultimos 5 calculos en el mismo lugar (28/10: con el ruido del L1, sin esto
        # aparecian "escaleras" de 9 cm parado en el piso)
        self.esc_det = float(escalon_min_escalera)
        self.confirmar = int(confirmar)
        self.hist = []
        self.sin_datos_min = int(sin_datos_min)    # celda con menos puntos que esto = sin datos
        self.mirar_hasta = float(mirar_hasta)
        self.ancho_escalera = float(ancho_escalera)
        self.sensor_x = float(sensor_x)           # el centro del cuerpo esta 'sensor_x' m detras del L1
        self.n = int(round(2 * self.radio / self.res))
        self.P = np.zeros((0, 3), np.float32)
        self.T = np.zeros(0, np.float64)
        self.piso_robot = None
        self.est = {}
        self.escalera = None

    # ------------------------------------------------------------------ acumulacion
    def borrar(self):
        self.P = np.zeros((0, 3), np.float32)
        self.T = np.zeros(0, np.float64)

    def agregar(self, t, xyz, centro, pose=None):
        """Nube nueva (marco del mapa) a la hora t. Saca lo viejo (> decaimiento) y lo lejano; un punto por
        voxel de 'voxel' m (el mas nuevo). pose = (x, y, z, yaw) del L1: lo que el L1 no puede ver desde ahi se guarda
        hasta 'memoria_fuera' s (ver __init__)."""
        xyz = np.asarray(xyz, np.float32).reshape(-1, 3)
        ok = np.all(np.isfinite(xyz), axis=1)
        xyz = xyz[ok]
        P = np.concatenate([self.P, xyz])
        T = np.concatenate([self.T, np.full(len(xyz), t)])
        c = np.asarray(centro, np.float32)
        d2 = (P[:, 0] - c[0]) ** 2 + (P[:, 1] - c[1]) ** 2
        cerca = d2 <= (self.radio + 0.5) ** 2
        k = (T >= t - self.dec) & cerca
        if pose is not None and self.mem_fuera > self.dec:
            x, y, z, yaw = pose
            # 01/11 (2): solo lo que el perro puede CHOCAR: de 10 cm a 1 m sobre su piso y a menos de 3 m, con tope de puntos.
            # Simulado con un L1 que ve mas que el modelo (techo, paredes altas): sin esto se guardaba todo y el mapa de terreno
            # publicado pasaba de 15.000 a 29.000 puntos (15 veces por segundo, a metas / planlocal / guardian)
            piso = self.piso_robot[1] if self.piso_robot is not None else z - 0.35
            d2l = (P[:, 0] - x) ** 2 + (P[:, 1] - y) ** 2
            viejo = np.flatnonzero((T < t - self.dec) & (T >= t - self.mem_fuera) & (d2l <= self.mem_radio ** 2)
                                   & (P[:, 2] > piso + 0.10) & (P[:, 2] < piso + self.mem_alto))
            if len(viejo):
                # 01/11 (3): alguien pegado a la nariz que se iba quedaba 10 s: lo que el L1 vio a 0.30-0.32 m, y el ruido del
                # L1 (~2 cm) de cerca lo corre varios grados por encima de sus 13. Eso, desde el mismo lugar, lo puede volver a
                # ver: no se recuerda. Ciego 0.28 (antes 0.32) y margen 2 grados + lo que mueven 3 cm de ruido a esa distancia
                dx, dy, dz = P[viejo, 0] - x, P[viejo, 1] - y, P[viejo, 2] - z
                r3 = np.sqrt(dx * dx + dy * dy + dz * dz)
                fuera = viejo[~visible_l1(dx, dy, dz, yaw, ciego=0.28,
                                          margen_grados=-2.0 - np.degrees(np.arctan(0.03 / np.maximum(r3, 0.1))))]
                if len(fuera) > self.mem_max:              # los mas nuevos
                    fuera = fuera[np.argsort(-T[fuera])[:self.mem_max]]
                k[fuera] = True
                self.n_recordados = int(len(fuera))
            else:
                self.n_recordados = 0
        P, T = P[k], T[k]
        if len(P):
            v = np.floor(P / self.voxel).astype(np.int64)
            clave = (v[:, 0] * 73856093) ^ (v[:, 1] * 19349663) ^ (v[:, 2] * 83492791)
            # el mas nuevo de cada voxel: ordenar por (clave, -t) y quedarse con el primero
            orden = np.lexsort((-T, clave))
            cl = clave[orden]
            primero = np.ones(len(cl), bool)
            primero[1:] = cl[1:] != cl[:-1]
            sel = orden[primero]
            P, T = P[sel], T[sel]
        self.P, self.T = P, T

    # ------------------------------------------------------------------ reflejos del piso
    def _sacar_reflejos(self, h0, cx, cy, radio=6.0, debajo=0.05, celda=0.06):
        """31/10: un piso brillante es un ESPEJO: el rayo rebota en el piso y pega en una pared; el L1 mide la distancia
        total y el punto aparece DEBAJO del piso, justo en la imagen espejo de la pared (z' = 2 h0 - z). Esos puntos
        armaban escaleras que bajan, pozos y bordes falsos a 1-2 m del perro. Un punto debajo del piso cuya imagen
        espejo cae sobre algo REAL que el L1 ve directo (a menos de una celda) es un reflejo: se borra. Una escalera
        que baja de verdad no tiene nada real en su imagen espejo (aire encima del hueco): queda."""
        P = self.P
        if len(P) == 0:
            return 0
        d2 = (P[:, 0] - cx) ** 2 + (P[:, 1] - cy) ** 2
        cerca = d2 <= radio * radio
        bajo = cerca & (P[:, 2] < h0 - debajo)
        if not bajo.any():
            return 0
        arriba = cerca & (P[:, 2] > h0 + 0.02)
        if not arriba.any():
            return 0

        def clave(q):
            v = np.floor(q / celda).astype(np.int64)
            return (v[:, 0] * 73856093) ^ (v[:, 1] * 19349663) ^ (v[:, 2] * 83492791)
        reales = np.unique(clave(P[arriba]))
        idx = np.flatnonzero(bajo)
        espejo = P[idx].astype(np.float64)
        espejo[:, 2] = 2.0 * h0 - espejo[:, 2]
        es = np.zeros(len(idx), bool)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    q = espejo + np.array([dx, dy, dz]) * celda
                    es |= np.isin(clave(q), reales, assume_unique=False)
        if not es.any():
            return 0
        quedan = np.ones(len(P), bool)
        quedan[idx[es]] = False
        self.P, self.T = P[quedan], self.T[quedan]
        return int(es.sum())

    # ------------------------------------------------------------------ grilla de piso
    def _grilla(self, cx, cy):
        P = self.P
        n, r = self.n, self.res
        ix = np.floor((P[:, 0] - cx) / r).astype(np.int64) + n // 2
        iy = np.floor((P[:, 1] - cy) / r).astype(np.int64) + n // 2
        ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
        celda = np.full(len(P), -1, np.int64)
        celda[ok] = ix[ok] * n + iy[ok]
        piso = np.full(n * n, np.nan)
        cuenta = np.zeros(n * n, np.int64)
        idx = np.nonzero(ok)[0]
        if len(idx):
            c = celda[idx]
            z = P[idx, 2]
            orden = np.lexsort((z, c))
            cs = c[orden]
            zs = z[orden]
            ini = np.ones(len(cs), bool)
            ini[1:] = cs[1:] != cs[:-1]
            pos = np.nonzero(ini)[0]
            fin = np.append(pos[1:], len(cs))
            cnt = fin - pos
            celdas = cs[pos]
            cuenta[celdas] = cnt
            # cuantil bajo, pero a lo sumo el 3er punto mas bajo: en la celda de un muro hay 10 veces mas
            # puntos de muro que de piso y el cuantil caeria en el muro
            k = pos + np.minimum(np.floor(self.q * (cnt - 1)).astype(np.int64), 2)
            piso[celdas] = zs[k]
            # 30/10 noche: piso CON APOYO. Un punto suelto POR DEBAJO del piso (reflejo en un piso brillante, ruido del L1)
            # era el 'piso' de su celda (con menos de 8 puntos el cuantil cae en el mas bajo): los puntos del piso de
            # verdad quedaban 'altos' (obstaculo) y la celda de al lado BORDE -> una pared que no existe a 1-2 m del
            # perro. Ahora el piso es el punto mas bajo que tiene OTRO a menos de 'apoyo' m encima en la misma celda;
            # sin ningun par asi (celda casi vacia), lo de antes.
            if self.apoyo > 0:
                par = np.zeros(len(cs), bool)
                par[:-1] = (cs[1:] == cs[:-1]) & (zs[1:] - zs[:-1] < self.apoyo)
                ip = np.flatnonzero(par)
                if len(ip):
                    uc, primero = np.unique(cs[ip], return_index=True)
                    piso[uc] = zs[ip[primero]]
        # 31/10: celda HUNDIDA con el piso del perro adentro: si en la celda tambien hay piso (2+ puntos a +-3 cm del piso
        # del perro), lo de abajo son reflejos del porcelanato (debajo de un piso que se ve no puede haber nada): su piso
        # es el piso. Una escalera o un pozo de verdad no tienen piso a la altura del perro adentro (es aire).
        if self.espejo and self.piso_robot is not None and len(idx):
            h = self.piso_robot[1]
            cel, z = celda[idx], P[idx, 2]
            en_piso = np.abs(z - h) < 0.03
            nf = np.bincount(cel[en_piso], minlength=n * n)
            hundida = (piso < h - 0.08) & (nf >= 2)
            self.est["celdas_reflejo"] = int(hundida.sum())
            piso[hundida] = h
        piso[cuenta < self.min_puntos] = np.nan
        return piso.reshape(n, n), cuenta.reshape(n, n), celda

    def _bordes(self, piso):
        """Celdas (mascara) en el lado ALTO de un salto de piso > escalon_max con una vecina (4-vecindad)."""
        b = np.zeros(piso.shape, bool)
        for eje in (0, 1):
            a = piso
            d = np.diff(a, axis=eje)               # a[i+1] - a[i]
            salto = np.abs(d) > self.esc_max       # NaN -> False
            sube = salto & (d > 0)                 # el de i+1 es el alto
            baja = salto & (d < 0)                 # el de i es el alto
            if eje == 0:
                b[1:, :] |= sube
                b[:-1, :] |= baja
            else:
                b[:, 1:] |= sube
                b[:, :-1] |= baja
        return b

    # ------------------------------------------------------------------ escalera
    def _muestrear(self, piso, cx, cy, x0, y0, yaw):
        """El piso en un pasillo delante del cuerpo, en franjas: H[franja, s] (NaN = sin dato)."""
        n, r = self.n, self.res
        c, sn = math.cos(yaw), math.sin(yaw)
        S = np.arange(-0.3, self.mirar_hasta, 0.05)
        L = np.arange(-0.6, 0.601, 0.1)
        SS, LL = np.meshgrid(S, L)
        wx = x0 + c * SS - sn * LL
        wy = y0 + sn * SS + c * LL
        ix = np.floor((wx - cx) / r).astype(np.int64) + n // 2
        iy = np.floor((wy - cy) / r).astype(np.int64) + n // 2
        ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
        H = np.full(SS.shape, np.nan)
        H[ok] = piso[ix[ok], iy[ok]]
        return S, L, H

    def _contrahuellas(self, S, H, tol=0.045, hueco=0.4):
        """Por franja: tramos planos (huellas) y los saltos entre tramos seguidos (contrahuellas).
        Un piso inclinado (mapa torcido) da saltos chicos: no cuenta. Tolera huecos sin dato de hasta
        'hueco' m (lo que tapa el borde de un escalon visto desde arriba)."""
        out = []
        for fila in range(H.shape[0]):
            v = ~np.isnan(H[fila])
            ss, hh = S[v], H[fila, v]
            if len(ss) < 3:
                continue
            tramos = []
            ini, zs = 0, [hh[0]]
            for k in range(1, len(ss)):
                if abs(hh[k] - np.median(zs)) < tol and ss[k] - ss[k - 1] <= hueco:
                    zs.append(hh[k])
                    continue
                tramos.append((ss[ini], ss[k - 1], float(np.median(zs)), len(zs)))
                ini, zs = k, [hh[k]]
            tramos.append((ss[ini], ss[-1], float(np.median(zs)), len(zs)))
            # una contrahuella que cae justo entre dos celdas sale como dos saltos con un "tramo" de 5 cm en el
            # medio: se juntan (mismo signo, tramo del medio de menos de 10 cm)
            k = 1
            while k < len(tramos) - 1:
                a, m, b = tramos[k - 1], tramos[k], tramos[k + 1]
                if m[1] - m[0] < 0.1 and (m[2] - a[2]) * (b[2] - m[2]) > 0:
                    del tramos[k]
                else:
                    k += 1
            for a, b in zip(tramos, tramos[1:]):
                d = b[2] - a[2]
                if b[0] - a[1] > hueco:
                    continue
                out.append((fila, (a[1] + b[0]) / 2, d, a, b))
        return out

    def _en_sombra(self, seq, S, H, h0, zl, tol=0.1):
        """31/10: la bajada (contrahuellas 'seq') es fisicamente visible desde el L1? Devuelve el motivo para
        descartarla, o None si vale. S, H = el perfil del piso delante (franjas), zl = altura del L1 (mapa).
        El borde de ARRIBA = donde termina el piso del perro (h0) en esas franjas, a 'e' del L1. Un escalon a 'd' por
        debajo se ve recien a e (H + d) / H del L1 (H = altura del L1 sobre el piso): lo que aparece antes esta tapado
        por el borde -> es un reflejo en el piso brillante, no un escalon."""
        g0 = seq[0]
        tops = []
        for f in g0["filas"]:
            v = np.isfinite(H[f]) & (np.abs(H[f] - h0) < 0.06) & (S < g0["s"])
            if v.any():
                tops.append(float(S[v].max()))
        alto = zl - h0
        if len(tops) < 2 or alto < 0.1:
            return None                                            # no se ve el piso del perro delante: no se sabe
        e = float(np.median(tops)) - self.sensor_x
        if e <= 0.0:
            return None
        peor = None
        for k, g in enumerate(seq):
            z_abj = float(np.median([b[2] for b in g["abj"]]))
            s_abj = float(np.median([b[0] for b in g["abj"]]))    # primer punto del escalon de abajo
            if z_abj > h0 - 0.05:
                continue
            minimo = e * (zl - z_abj) / alto                       # desde el L1: antes de esto el borde lo tapa
            margen = (s_abj - self.sensor_x) - minimo
            if peor is None or margen < peor[0]:
                peor = (margen, k, s_abj - self.sensor_x, minimo)
        if peor is None:
            return None
        self.est["margen_sombra"] = round(peor[0], 3)
        if peor[0] < -tol:
            return "escalon %d dentro de la sombra del borde (a %.2f m del L1, se ve recien a %.2f): reflejo" % (
                peor[1] + 1, peor[2], peor[3])
        return None

    def detectar_escalera(self, piso, cx, cy, x0, y0, yaw, h0, zl=None):
        """Escalera delante del cuerpo (x0, y0 = centro del cuerpo, yaw = hacia donde mira, h0 = piso bajo el
        perro, zl = altura del L1): dos o mas contrahuellas seguidas del mismo signo, cada una de
        escalon_min..escalon_max, a 0.15-0.55 m una de otra, de al menos 30 cm de ancho. Devuelve dict o None."""
        S, L, H = self._muestrear(piso, cx, cy, x0, y0, yaw)
        saltos = self._contrahuellas(S, H)
        mejor = None
        for signo, tipo in ((-1.0, "bajada"), (1.0, "subida")):
            cand = [(f, sp, d, a, b) for f, sp, d, a, b in saltos
                    if signo * d >= self.esc_det and signo * d <= self.esc_max + 0.05 and sp > -0.1]
            if len(cand) < 3:
                continue
            cand.sort(key=lambda c: c[1])
            # agrupar por distancia (misma contrahuella en varias franjas)
            grupos = []
            for f, sp, d, a, b in cand:
                for g in grupos:
                    if abs(g["s"] - sp) < 0.12 and f not in g["filas"]:
                        g["filas"].append(f)
                        g["ss"].append(sp)
                        g["dd"].append(d)
                        g["arr"].append(a)
                        g["abj"].append(b)
                        g["s"] = float(np.median(g["ss"]))
                        break
                else:
                    grupos.append({"s": sp, "filas": [f], "ss": [sp], "dd": [d], "arr": [a], "abj": [b]})
            grupos = [g for g in grupos if len(g["filas"]) >= 4]          # 40+ cm de ancho
            grupos.sort(key=lambda g: g["s"])
            # la secuencia de contrahuellas mas larga con huellas de 0.18-0.45 m
            seq = []
            for g in grupos:
                if seq and 0.18 <= g["s"] - seq[-1]["s"] <= 0.45:
                    seq.append(g)
                elif not seq or g["s"] - seq[-1]["s"] > 0.45:
                    if len(seq) >= self.escalones_min:
                        break
                    seq = [g]
            if len(seq) < self.escalones_min:
                continue
            # escalones parecidos entre si (una escalera, no un mueble y un umbral)
            alturas = np.array([np.median(np.abs(g["dd"])) for g in seq])
            if np.any(np.abs(alturas - np.median(alturas)) > 0.35 * np.median(alturas)):
                continue
            g0 = seq[0]
            if tipo == "bajada" and self.sombra and zl is not None:
                motivo = self._en_sombra(seq, S, H, h0, zl)
                if motivo is not None:
                    self.n_descartadas += 1
                    self.est["bajadas_descartadas"] = self.n_descartadas
                    self.est["descartada"] = "a %.2f m: %s" % (g0["s"], motivo)
                    continue
            ls = L[np.array(g0["filas"])]
            ancho = float(ls.max() - ls.min() + 0.1)
            if ancho < min(self.ancho_escalera, 0.3):
                continue
            if len(ls) >= 3 and np.ptp(ls) > 0.15:
                bb, aa = np.polyfit(ls, np.array(g0["ss"]), 1)
            else:
                bb, aa = 0.0, g0["s"]
            ang = math.atan(bb)
            if abs(ang) > math.radians(60):
                continue
            escalon = float(np.clip(np.median(np.abs(np.concatenate([g["dd"] for g in seq]))), self.esc_min, self.esc_max))
            dist_borde = aa * math.cos(ang)
            yaw_esc = yaw - ang
            c, sn = math.cos(yaw), math.sin(yaw)
            l_c = float(np.mean(ls))
            s_c = aa + bb * l_c
            ex, ey = x0 + c * s_c - sn * l_c, y0 + sn * s_c + c * l_c
            d = {"tipo": tipo, "dist": round(float(dist_borde), 3),
                 "yaw": round(float(math.atan2(math.sin(yaw_esc), math.cos(yaw_esc))), 4),
                 "escalon": round(escalon, 3), "escalones": int(len(seq)), "ancho": round(ancho, 2),
                 "borde": [round(float(ex), 3), round(float(ey), 3)], "piso": round(float(h0), 3),
                 "huella": round(float(np.median(np.diff([g["s"] for g in seq]))), 3)}
            if mejor is None or d["dist"] < mejor["dist"]:
                mejor = d
        if mejor is None and self.caidas:
            mejor = self._caida(S, L, H, h0, x0, y0, yaw)
        return mejor

    def _caida(self, S, L, H, h0, x0, y0, yaw, tol=0.06, hueco_min=0.25):
        """09/11: el piso del perro delante se TERMINA (borde) y despues hay 'hueco_min' m sin dato o algo 12+ cm mas
        abajo, en franjas seguidas de 'caida_ancho' m o mas, con el borde a menos de 'caida_hasta' m del centro del
        cuerpo. Algo MAS ALTO despues del piso (pared, mueble) no es caida. Devuelve el dict de una 'bajada' o None."""
        bordes = []          # (l, s_borde, bajo) por franja
        paso = float(S[1] - S[0]) if len(S) > 1 else 0.05
        for fila in range(H.shape[0]):
            h = H[fila]
            ok = (S >= 0.0)
            idx = np.flatnonzero(ok)
            # piso del perro seguido desde el centro del cuerpo hacia adelante (huecos de 1 muestra se toleran)
            ultimo, vistos, falta = None, 0, 0
            for k in idx:
                if np.isfinite(h[k]) and abs(h[k] - h0) < tol:
                    ultimo, vistos, falta = k, vistos + 1, 0
                elif np.isfinite(h[k]):
                    break                                  # algo distinto del piso: decide abajo
                else:
                    falta += 1
                    if falta * paso >= hueco_min:
                        break
            if ultimo is None or vistos < 3:
                continue
            s_b = float(S[ultimo]) + paso / 2
            if s_b > self.caida_hasta or s_b < 0.25:
                continue
            # lo que hay despues del borde (hasta 'hueco_min' + 0.3 m)
            desp = (S > s_b) & (S <= s_b + hueco_min + 0.3)
            hd = h[desp]
            if not desp.any():
                continue
            fin = hd[np.isfinite(hd)]
            if len(fin) and np.any(fin > h0 - tol):
                continue                                   # el piso sigue (o sube): no es caida
            sin = ~np.isfinite(hd)
            # sin dato seguido justo despues del borde, o algo claramente mas abajo
            n_sin = int(np.argmax(~sin)) if (~sin).any() else len(sin)
            bajo = float(h0 - fin.min()) if len(fin) else None
            if n_sin * paso >= hueco_min:
                # hueco sin dato justo despues del borde: lo que se vea mas alla puede ser un escalon mas abajo (la sombra
                # tapa los de arriba): la profundidad NO se sabe
                bordes.append((float(L[fila]), s_b, None))
            elif bajo is not None and bajo > self.esc_det:
                # 09/11 noche (exploracion 20:31): un escalon de 17 cm HACIA ABAJO pegado al borde se tomaba como "se pisa"
                # y era el PRIMER escalon de la escalera: el perro iba derecho y la veia recien a 22 cm (casi se cae).
                # Hacia ABAJO, 12+ cm ya es caida (bajada: el planificador no la pisa; la baja go2_escaleras en reversa).
                # Hacia arriba sigue igual (hasta 22 cm se pisa)
                bordes.append((float(L[fila]), s_b, bajo))
        if not bordes:
            return None
        bordes.sort()
        # franjas seguidas (cada 0.1 m) con bordes parecidos
        mejor = []
        actual = [bordes[0]]
        for b in bordes[1:]:
            if b[0] - actual[-1][0] <= 0.11 + 1e-6 and abs(b[1] - actual[-1][1]) < 0.2:
                actual.append(b)
            else:
                mejor = actual if len(actual) > len(mejor) else mejor
                actual = [b]
        mejor = actual if len(actual) > len(mejor) else mejor
        ancho = mejor[-1][0] - mejor[0][0] + 0.1
        if ancho < self.caida_ancho - 1e-6:
            return None
        ls = np.array([b[0] for b in mejor])
        ss = np.array([b[1] for b in mejor])
        if len(ls) >= 3 and np.ptp(ls) > 0.15:
            bb, aa = np.polyfit(ls, ss, 1)
        else:
            bb, aa = 0.0, float(np.median(ss))
        ang_b = math.atan(bb)
        if abs(ang_b) > math.radians(60):
            return None
        bajos = [b[2] for b in mejor if b[2] is not None]
        escalon = float(np.median(bajos)) if bajos else 0.15
        if bajos and escalon > self.caida_max:
            self.est["caida"] = "descartada: %.0f cm abajo (mas de %.0f cm)" % (100 * escalon, 100 * self.caida_max)
            return None
        c, sn = math.cos(yaw), math.sin(yaw)
        l_c = float(np.mean(ls))
        s_c = aa + bb * l_c
        ex, ey = x0 + c * s_c - sn * l_c, y0 + sn * s_c + c * l_c
        yaw_esc = yaw - ang_b
        self.est["caida"] = "a %.2f m, %.1f m de ancho%s" % (aa * math.cos(ang_b), ancho,
                                                          (", %.0f cm abajo" % (100 * escalon)) if bajos else ", sin ver el fondo")
        return {"tipo": "bajada", "caida": True, "dist": round(float(aa * math.cos(ang_b)), 3),
                "yaw": round(float(math.atan2(math.sin(yaw_esc), math.cos(yaw_esc))), 4),
                "escalon": round(float(np.clip(escalon, self.esc_min, 0.5)), 3), "escalones": 0,
                "ancho": round(float(ancho), 2), "borde": [round(float(ex), 3), round(float(ey), 3)],
                "piso": round(float(h0), 3), "huella": None, "fondo_visto": bool(bajos)}

    def _confirmar(self, t, esc):
        """La escalera vale si se vio en 'confirmar' de los ultimos 5 calculos (2 s) en el mismo lugar."""
        self.hist = [(tt, d) for tt, d in self.hist if t - tt <= 2.0][-4:] + [(t, esc)]
        if esc is None:
            return self._sostener(t)
        caida = bool(esc.get("caida"))
        dmax, amax = (0.5, math.radians(45)) if caida else (0.35, math.radians(25))
        iguales = [d for _, d in self.hist if d is not None and d["tipo"] == esc["tipo"]
                   and math.hypot(d["borde"][0] - esc["borde"][0], d["borde"][1] - esc["borde"][1]) < dmax
                   and abs(math.atan2(math.sin(d["yaw"] - esc["yaw"]), math.cos(d["yaw"] - esc["yaw"]))) < amax]
        if len(iguales) >= self.confirmar:
            if caida:
                self.caida_conf = (t, esc)
            return esc
        return self._sostener(t) if caida or esc["tipo"] == "bajada" else None

    def _sostener(self, t):
        """09/11: la ultima caida confirmada sigue valiendo 'caida_sostener' s aunque este calculo no la vea."""
        if self.caida_conf is None or t - self.caida_conf[0] > self.caida_sostener:
            return None
        return self.caida_conf[1]

    # ------------------------------------------------------------------ todo junto
    def calcular(self, t, x, y, z, yaw):
        """(x, y, z, yaw) = pose del L1 (lo que publica Point-LIO). Devuelve (puntos Nx4: x, y, z, altura) y
        guarda self.escalera."""
        x0 = x - self.sensor_x * math.cos(yaw)      # centro del cuerpo
        y0 = y - self.sensor_x * math.sin(yaw)
        n, r = self.n, self.res
        # la grilla pegada a una cuadricula FIJA del mapa (si se moviera con el perro, el piso de cada celda
        # cambiaria de nube en nube aunque nada cambie)
        cx, cy = round(x0 / r) * r, round(y0 / r) * r
        # los reflejos del piso afuera ANTES de armar la grilla (con el piso del perro del calculo anterior)
        if self.espejo and self.piso_robot is not None:
            nr = self._sacar_reflejos(self.piso_robot[1], x0, y0)
            self.n_reflejos += nr
            self.est["reflejos"] = nr
        piso, cuenta, celda = self._grilla(cx, cy)
        # piso bajo el perro: celdas a menos de 0.6 m del centro del cuerpo (el cuerpo tapa lo de abajo)
        ii, jj = np.mgrid[0:n, 0:n]
        rr = np.hypot((ii - n // 2 + 0.5) * r, (jj - n // 2 + 0.5) * r)
        cerca = (rr < 0.6) & ~np.isnan(piso)
        if cerca.sum() >= 3:
            h0 = float(np.percentile(piso[cerca], 40))
            if self.piso_robot is not None and abs(h0 - self.piso_robot[1]) > 0.5 and t - self.piso_robot[0] < 1.0:
                h0 = self.piso_robot[1]
            self.piso_robot = (t, h0)
        elif self.piso_robot is not None:
            h0 = self.piso_robot[1]
        else:
            h0 = z - 0.35
        # altura de cada punto sobre el piso de SU celda (10 cm: a lo sumo dos niveles de escalon). Un muro
        # del que solo se ve la parte de arriba, o una caja, quedan como BORDE (salto con la celda vecina)
        ref = piso
        P = self.P
        ok = celda >= 0
        alt = np.full(len(P), np.nan)
        refp = ref.reshape(-1)[celda[ok]]
        alt[ok] = P[ok, 2] - refp
        k = ok & np.isfinite(alt) & (alt >= -0.05) & (alt <= self.alto_max)
        salida = [np.column_stack([P[k], np.clip(alt[k], 0.0, None)])]
        bordes = self._bordes(piso)
        if self.borde_solo_min > 0 and bordes.any():
            bp = np.pad(bordes, 1)
            vec = np.zeros(bordes.shape, np.int32)
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di or dj:
                        vec += bp[1 + di:1 + di + n, 1 + dj:1 + dj + n]
            sueltos = bordes & (vec == 0) & (cuenta < self.borde_solo_min)
            bordes = bordes & ~sueltos
            self.est["bordes_sueltos"] = int(sueltos.sum())
        esc = self._confirmar(t, self.detectar_escalera(piso, cx, cy, x0, y0, yaw, h0, zl=z))
        self.escalera = esc
        bajada = np.zeros_like(bordes)
        # bajada: lo que esta mas alla del borde y mas abajo, como obstaculo (la baja go2_escaleras)
        if esc is not None and esc["tipo"] == "bajada":
            ex, ey = esc["borde"]
            ye = esc["yaw"]
            wx = (ii - n // 2 + 0.5) * r + cx
            wy = (jj - n // 2 + 0.5) * r + cy
            u = (wx - ex) * math.cos(ye) + (wy - ey) * math.sin(ye)
            v = -(wx - ex) * math.sin(ye) + (wy - ey) * math.cos(ye)
            bajada |= (u > 0.0) & (u < 1.8) & (np.abs(v) < esc["ancho"] / 2 + 0.3)
        vacio = np.zeros_like(bordes)
        # sin datos delante (hueco que no se ve)
        if self.sin_datos:
            wx = (ii - n // 2 + 0.5) * r
            wy = (jj - n // 2 + 0.5) * r
            c, s = math.cos(yaw), math.sin(yaw)
            fx = c * wx + s * wy
            fy = -s * wx + c * wy
            # frente medido desde el L1 (como CMU): el centro del cuerpo esta sensor_x detras
            fx = fx - self.sensor_x
            zona = (fx > self.frente_x[0]) & (fx < self.frente_x[1]) & (fy > self.frente_y[0]) & (fy < self.frente_y[1])
            vacio = zona & (cuenta < self.sin_datos_min) & ~bajada
            self.est["sin_datos"] = int(vacio.sum())
        # puntos sinteticos, con un codigo en la intensidad (todos > obstacleHeightThre para el planificador
        # local; la grilla de rutas los distingue: bajada = escalera, borde = obstaculo, sin datos = nada)
        # 09/11: en una CAIDA confirmada el borde del escalon (salto > escalon_max) es parte de la bajada: si quedaba como
        # BORDE (pared) el A* no la cruzaba ('la meta no se alcanza, voy lo mas cerca' -> una ruta de 13 m por otro lado) y
        # el way_point nunca quedaba del otro lado. El planificador local igual no la pisa (1.3 tambien es obstaculo para el)
        if esc is not None and esc.get("caida"):
            bordes = bordes & ~bajada
        for marca, cod in ((bajada & ~bordes, COD_BAJADA), (bordes, COD_BORDE), (vacio & ~bordes, COD_SIN_DATOS)):
            if not marca.any():
                continue
            mi, mj = np.nonzero(marca)
            px = (mi - n // 2 + 0.5) * r + cx
            py = (mj - n // 2 + 0.5) * r + cy
            pz = np.where(np.isnan(piso[mi, mj]), h0, piso[mi, mj])
            d = r / 4
            for ox, oy in ((-d, -d), (d, -d), (d, d), (-d, d)):
                salida.append(np.column_stack([px + ox, py + oy, pz, np.full(len(px), cod)]))
        bloque = bajada | vacio
        self.est.update({"puntos": int(len(self.P)), "bordes": int(bordes.sum()), "bloque": int(bloque.sum()),
                         "piso_robot": round(h0, 3), "recordados": self.n_recordados})
        return np.concatenate(salida).astype(np.float32), esc
