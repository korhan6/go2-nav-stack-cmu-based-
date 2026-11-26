"""Exploracion automatica por FRONTERAS: el perro arma el mapa solo (sin ROS: pruebas/prueba_explorar.py).

Frontera = celda LIBRE de la grilla de rutas (go2_v2/ruta.py) pegada a una DESCONOCIDA: el borde de lo que el
perro ya vio. Va al borde que mas conviene, al llegar (o cuando ya lo ve) elige otro, y asi hasta que no
quedan. Al terminar guarda el mapa, vuelve a donde empezo y lo guarda otra vez.

Lo que ya fallo o puede fallar, y que hace cada cosa contra eso:
  1. mapa real salpicado de obstaculos -> no habia bordes "limpios" (26/10: 10 de 241): va al punto ALCANZABLE
     mas cerca del borde (A* lo_mas_cerca), si queda a menos de 'cerca_max' m.
  2. el L1 ve el piso ralo: dentro de un cuarto ya visto quedan huequitos "desconocidos" que tambien son
     bordes -> pasearia para siempre. Solo cuenta un borde que da a algo GRANDE sin conocer: al menos
     'abierto' (20 %) de desconocido en 1.5 x 1.5 m alrededor.
  3. borde inalcanzable (por una ventana, debajo de un mueble): si en 'sin_avance_s' s no se acerca 0.3 m,
     lista negra y otro.
  4. borde cerca en linea recta pero detras de una pared: de los mejores 8 se elige por el LARGO DEL CAMINO
     (A*), no por la distancia en linea recta.
  5. pausa / acostado / el guardian lo freno: 'detenido' -> no cuenta como "no avanza".
  6. lo manejan con el control a mitad de camino: 'manual' -> espera; al soltar, go2_metas vuelve a mandar la
     meta y el modo autonomo de CMU (el control lo saca de autonomo).
  7. nunca termina (ruido): tope de 'max_s' s.
  8. termina apenas empieza (mapa vacio): espera hasta 'espera_inicio' s a tener bordes.
  9. el L1 no ve el piso pegado al perro (siempre "desconocido"): bordes a menos de 'd_min' m no cuentan, y
     los ya visitados (0.8 m) tampoco.
Lo usa go2_metas ('go2v2 explorar', servicios /go2/explorar y /go2/explorar_parar).
"""
import math

import numpy as np

from .ruta import DESCONOCIDO, LIBRE, OBSTACULO


def _suma_caja(m, r):
    """Suma de m en una caja de (2r+1)x(2r+1) alrededor de cada celda (imagen integral)."""
    a = np.pad(m.astype(np.int32), r + 1)
    s = a.cumsum(0).cumsum(1)
    n0, n1 = m.shape
    k = 2 * r + 1
    return s[k:k + n0, k:k + n1] - s[0:n0, k:k + n1] - s[k:k + n0, 0:n1] + s[0:n0, 0:n1]


class Explorador(object):
    # 09/11 noche (exploracion real de las 20:03): se quedaba 20 s frente a una pared (el borde elegido estaba pegado a
    # ella: el freno 'algo a 26 cm adelante' no lo dejaba llegar) y volvia a zonas ya vistas (bordes a 0.6 m uno de otro).
    # Ahora: 10 s sin acercarse -> otro; si ya esta a menos de 'ya_cerca' m del borde, cuenta como VISTO (no lista
    # negra); lo visto / salteado tapa 'radio_hecho' m alrededor (antes 0.8 / 1.0); y pesa mas el tamano del borde
    def __init__(self, grilla, d_min=1.2, d_max=15.0, tam_min=4, abierto=0.2, sin_avance_s=10.0,
                 espera_fin=6.0, espera_inicio=15.0, max_s=900.0, revisar_s=2.0, cerca_max=1.0, volver=True,
                 ya_cerca=0.9, radio_hecho=1.5, peso_tam=0.1, cerrar_m=0.5):
        # 09/11 noche (Korhan: "que estime la pared: si ve un hueco de 20 cm no se devuelva a taparlo, que lo filtre"):
        # los huecos de una pared mas chicos que 'cerrar_m' (el L1 ralo deja pared a pedazos) se dan por PARED ESTIMADA
        # y no son bordes para explorar. Una puerta (60+ cm) queda abierta. 0 = como antes
        self.cerrar_m = cerrar_m
        self.ya_cerca = ya_cerca
        self.radio_hecho = radio_hecho
        self.peso_tam = peso_tam
        self.g = grilla
        self.d_min = d_min
        self.d_max = d_max
        self.tam_min = tam_min
        self.abierto = abierto
        self.sin_avance_s = sin_avance_s
        self.espera_fin = espera_fin
        self.espera_inicio = espera_inicio
        self.max_s = max_s
        self.revisar_s = revisar_s
        self.cerca_max = cerca_max
        self.volver = volver
        self.activo = False
        self.volviendo = False
        self.inicio = None
        self.t0 = None
        self.objetivo = None
        self.frontera = None
        self.candidatas = []             # para verlas en RViz
        self.diag = {}
        self.lista_negra = []
        self.hechas = []
        self.avisos = []
        self.n_fronteras = 0
        self.visitadas = 0
        self._reset_t()

    def _reset_t(self):
        self.mejor_d = None
        self.t_mejor = None
        self.t_revisar = None
        self.t_sin = None

    def empezar(self, t, pos=None):
        self.activo = True
        self.volviendo = False
        self.inicio = None if pos is None else (pos[0], pos[1])
        self.t0 = t
        self.objetivo = None
        self.frontera = None
        self.lista_negra = []
        self.hechas = []
        self.visitadas = 0
        self._reset_t()
        self.avisos.append("EXPLORANDO: voy solo a los bordes de lo que no conozco (tope %.0f min)" % (self.max_s / 60))

    def parar(self, motivo="parada"):
        if self.activo:
            self.avisos.append("exploracion %s" % motivo)
        self.activo = False
        self.volviendo = False
        self.objetivo = None
        self.frontera = None
        self.candidatas = []

    # ------------------------------------------------------------------ fronteras
    def fronteras(self, pos, yaw=None):
        """[(x, y, tam)] ordenadas por un costo rapido (distancia recta, tamano, giro)."""
        g = self.g
        ci, cj = g.celda(pos[0], pos[1])
        r = int(self.d_max / g.res)
        i0, j0 = max(1, ci - r), max(1, cj - r)
        i1, j1 = min(g.n - 1, ci + r), min(g.n - 1, cj + r)
        self.diag = {}
        if i1 <= i0 or j1 <= j0:
            return []
        c = g.c[i0 - 1:i1 + 1, j0 - 1:j1 + 1]
        des = c == DESCONOCIDO
        estimada = self._pared_estimada(c == OBSTACULO, des)
        des = des & ~estimada                    # el hueco chico de una pared ya no es "sin conocer"
        libre = c[1:-1, 1:-1] == LIBRE
        vecino_des = des[:-2, 1:-1] | des[2:, 1:-1] | des[1:-1, :-2] | des[1:-1, 2:]
        fr = libre & vecino_des
        self.diag = {"libres": int(libre.sum()), "obstaculos": int((c[1:-1, 1:-1] == OBSTACULO).sum()),
                     "frontera": int(fr.sum()), "pared_estimada": int(estimada.sum())}
        if not fr.any():
            return []
        tam = _suma_caja(fr, 3)                                   # celdas de frontera en 70 x 70 cm
        r_ab = 7
        frac_des = _suma_caja(des[1:-1, 1:-1], r_ab) / float((2 * r_ab + 1) ** 2)
        ok = fr & (tam >= self.tam_min)
        self.diag["grandes"] = int(ok.sum())
        ok &= frac_des >= self.abierto                            # da a algo grande sin conocer (no un hueco)
        self.diag["abiertas"] = int(ok.sum())
        ii, jj = np.nonzero(ok)
        if len(ii) == 0:
            return []
        x = (ii + i0 - g.n // 2 + 0.5) * g.res
        y = (jj + j0 - g.n // 2 + 0.5) * g.res
        d = np.hypot(x - pos[0], y - pos[1])
        k = (d >= self.d_min) & (d <= self.d_max)
        for bx, by in self.lista_negra:
            k &= np.hypot(x - bx, y - by) > self.radio_hecho
        for bx, by in self.hechas:
            k &= np.hypot(x - bx, y - by) > self.radio_hecho
        x, y, d, t = x[k], y[k], d[k], tam[ii[k], jj[k]]
        self.diag["a_distancia"] = int(len(x))
        if len(x) == 0:
            self.n_fronteras = 0
            return []
        # una por cuadro de 0.5 m (la de mas frontera alrededor)
        cuadro = np.floor(x / 0.5).astype(np.int64) * 100003 + np.floor(y / 0.5).astype(np.int64)
        orden = np.lexsort((-t, cuadro))
        prim = np.r_[True, cuadro[orden][1:] != cuadro[orden][:-1]]
        sel = orden[prim]
        x, y, d, t = x[sel], y[sel], d[sel], t[sel]
        costo = d - self.peso_tam * t + self._giro(pos, yaw, x, y)
        o = np.argsort(costo)
        self.n_fronteras = len(o)
        return [(float(x[i]), float(y[i]), int(t[i])) for i in o]

    def _pared_estimada(self, obs, des):
        """Celdas DESCONOCIDAS que cierran un hueco de pared de menos de 'cerrar_m' (cierre morfologico de los
        obstaculos: engordar r celdas y adelgazar r). Solo se tapan celdas sin conocer (nunca una libre: si el perro vio
        piso ahi, por ahi se pasa)."""
        r = int(round(self.cerrar_m / (2.0 * self.g.res)))
        if r < 1 or not obs.any():
            return np.zeros_like(des)
        gordo = _suma_caja(obs, r) > 0
        cerrado = _suma_caja(~gordo, r) == 0
        return cerrado & ~obs & des

    @staticmethod
    def _giro(pos, yaw, x, y):
        if yaw is None:
            return 0.0
        a = np.arctan2(np.asarray(y) - pos[1], np.asarray(x) - pos[0]) - yaw
        return 0.6 * np.abs(np.arctan2(np.sin(a), np.cos(a))) / math.pi    # mejor seguir para adelante

    def _elegir(self, pos, yaw):
        """De los mejores 8 (costo rapido), el de camino A* mas corto. -> (punto alcanzable, frontera) o None"""
        cands = self.fronteras(pos, yaw)
        self.candidatas = [(x, y) for x, y, _ in cands[:40]]
        mejor = None
        for x, y, tam in cands[:8]:
            c = self.g.planificar(pos[:2], (x, y), lo_mas_cerca=True)
            if c is None or len(c) < 2:
                continue
            fin = c[-1]
            if math.hypot(fin[0] - x, fin[1] - y) > self.cerca_max:
                continue
            if math.hypot(fin[0] - pos[0], fin[1] - pos[1]) < 0.6:
                continue                                         # ya esta ahi
            largo = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(c, c[1:]))
            costo = largo - self.peso_tam * tam + float(self._giro(pos, yaw, x, y))
            if mejor is None or costo < mejor[0]:
                mejor = (costo, (float(fin[0]), float(fin[1])), (x, y))
        self.diag["probadas"] = min(8, len(cands))
        return None if mejor is None else (mejor[1], mejor[2])

    def _sigue_siendo_frontera(self, p):
        g = self.g
        i, j = g.celda(p[0], p[1])
        r = int(0.5 / g.res)
        sub = g.c[max(0, i - r):i + r + 1, max(0, j - r):j + r + 1]
        return int((sub == DESCONOCIDO).sum()) >= 3

    def _sin_avance(self, t, d, detenido):
        """True si hace 'sin_avance_s' s que no se acerca 0.3 m (no cuenta mientras esta detenido)."""
        if detenido or self.mejor_d is None:
            self.t_mejor = t
            if self.mejor_d is None:
                self.mejor_d = d
            return False
        if d < self.mejor_d - 0.3:
            self.mejor_d, self.t_mejor = d, t
            return False
        return t - self.t_mejor > self.sin_avance_s

    def _terminar(self, texto, pos):
        """Fin de la exploracion: avisa y (si 'volver') va al punto de inicio."""
        out = [("fin", texto)]
        if self.volver and self.inicio is not None and pos is not None and \
                math.hypot(self.inicio[0] - pos[0], self.inicio[1] - pos[1]) > 0.8:
            self.volviendo = True
            self.objetivo = self.inicio
            self.frontera = None
            self.candidatas = []
            self._reset_t()
            out.append(("meta", self.inicio))
            self.avisos.append("vuelvo al punto donde empece")
        else:
            self.activo = False
        return out

    # ------------------------------------------------------------------ paso (~5 Hz)
    def paso(self, t, pos, yaw=None, modo_metas=None, detenido=False, manual=False):
        """-> [] | [('meta', (x, y))] | [('fin', texto), ('meta', inicio)?] | [('en_casa', texto)]"""
        if not self.activo or pos is None:
            return []
        if self.inicio is None:
            self.inicio = (pos[0], pos[1])
        if manual:                       # lo estan manejando: nada cuenta, nada se elige
            if self.mejor_d is not None:
                self.t_mejor = t
            return []
        if self.volviendo:
            d = math.hypot(self.inicio[0] - pos[0], self.inicio[1] - pos[1])
            if modo_metas == "llego" or d < 0.6 or self._sin_avance(t, d, detenido):
                self.activo = False
                self.volviendo = False
                return [("en_casa", "volvi al inicio (a %.1f m): mapa listo" % d)]
            return []
        if t - self.t0 > self.max_s:
            return self._terminar("se acabo el tiempo (%.0f min): %d bordes visitados, %d salteados"
                                  % (self.max_s / 60, self.visitadas, len(self.lista_negra)), pos)
        nuevo = self.objetivo is None
        if not nuevo:
            d = math.hypot(self.objetivo[0] - pos[0], self.objetivo[1] - pos[1])
            if modo_metas == "llego":
                nuevo = True
                self.visitadas += 1
                self.hechas.append(self.frontera)
            elif modo_metas == "sin_ruta":
                self.lista_negra.append(self.frontera)
                self.avisos.append("no hay ruta a (%.1f, %.1f): la salteo" % self.objetivo)
                nuevo = True
            elif self._sin_avance(t, d, detenido):
                if d < self.ya_cerca:
                    self.visitadas += 1                  # ya esta pegado: desde aca el L1 lo ve -> visto
                    self.hechas.append(self.frontera)
                    nuevo = True
                else:
                    self.lista_negra.append(self.frontera)
                self.avisos.append("%.0f s sin acercarme a (%.1f, %.1f): la salteo"
                                   % (self.sin_avance_s, self.objetivo[0], self.objetivo[1]))
                nuevo = True
            elif t - self.t_revisar >= self.revisar_s:
                self.t_revisar = t
                if not self._sigue_siendo_frontera(self.frontera):
                    self.visitadas += 1                  # ya se ve desde aca: a la siguiente
                    self.hechas.append(self.frontera)
                    nuevo = True
        if not nuevo:
            return []
        elegido = self._elegir(pos, yaw)
        if elegido is None:
            self.objetivo = None
            if self.t_sin is None:
                self.t_sin = t
            espera = self.espera_inicio if self.visitadas == 0 else self.espera_fin
            if t - self.t_sin < espera:
                return []
            if self.visitadas == 0:
                self.activo = False
                return [("fin", "no encuentro bordes a donde ir (%s). Si el mapa todavia esta vacio, mueve un "
                         "poco el perro con el control y proba otra vez" % self.diag)]
            return self._terminar("mapa completo: no quedan bordes (%d visitados, %d salteados)"
                                  % (self.visitadas, len(self.lista_negra)), pos)
        self.t_sin = None
        obj, self.frontera = elegido
        self.objetivo = obj
        self.mejor_d = None
        self.t_mejor = self.t_revisar = t
        return [("meta", obj)]
