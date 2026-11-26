"""Matematica de nubes sin ROS (se prueba sola: pruebas/prueba_filtros.py).

  * Filtro de fantasmas: un punto del lidar se queda solo si en su vecindario (cubo de 3x3x3 voxeles)
    hay suficientes puntos en las ultimas nubes. Lo real (paredes, muebles, gente, el piso) se repite
    en nube tras nube en el mismo lugar del mapa; el ruido del L1 (puntos sueltos, reflejos, polvo)
    aparece una vez y no se repite. Solo se filtra cerca del perro (radio): lejos el L1 es ralo de
    por si y el planificador local no mira tan lejos.
  * Mapa: voxeles unicos (para juntar lo que ve el lidar mientras camina) y archivo PCD.
"""
import numpy as np

_BITS = 21
_OFF = 1 << (_BITS - 1)
_MASK = (1 << _BITS) - 1
_VECINOS = np.array([(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)],
                    dtype=np.int64)


def indices(xyz, tam):
    """(n, 3) metros -> (n, 3) indices enteros de voxel de lado 'tam'."""
    return np.floor(np.asarray(xyz, np.float64) / tam).astype(np.int64)


def codificar(ijk):
    """(n, 3) indices -> (n,) claves int64 (cada eje +-1 millon de voxeles: +-50 km a 5 cm)."""
    ijk = np.asarray(ijk, np.int64) + _OFF
    return (ijk[:, 0] << (2 * _BITS)) | (ijk[:, 1] << _BITS) | ijk[:, 2]


def decodificar(claves):
    c = np.asarray(claves, np.int64)
    return np.stack([(c >> (2 * _BITS)) & _MASK, (c >> _BITS) & _MASK, c & _MASK], axis=1) - _OFF


def contar_vecindario(ijk, claves_ventana, cuentas_ventana):
    """Para cada voxel de 'ijk', cuantos puntos hay en su cubo 3x3x3 segun la ventana
    (claves_ventana ordenadas y unicas, con su cuenta de puntos)."""
    total = np.zeros(len(ijk), np.int64)
    if len(claves_ventana) == 0:
        return total
    for d in _VECINOS:
        k = codificar(ijk + d)
        i = np.searchsorted(claves_ventana, k)
        i[i >= len(claves_ventana)] = 0
        hay = claves_ventana[i] == k
        total[hay] += cuentas_ventana[i[hay]]
    return total


class FiltroFantasmas(object):
    """Guarda las ultimas nubes (ya en el marco del mapa) y decide que puntos de la nube nueva son
    reales. tam: lado del voxel (m). min_puntos: puntos minimos en el cubo 3x3x3 contando la ventana
    (incluida la nube nueva). ventana: s de nubes que se recuerdan. radio: solo se filtra a menos de
    'radio' m del perro (en el plano). z_min_rel: solo se filtra lo que esta mas arriba que
    (altura del lidar + z_min_rel). EL PISO NUNCA SE FILTRA: el L1 lo ve ralo a 1-2 m y si se le
    quitaran puntos, el analisis de terreno de CMU lo tomaria como 'sin datos' = pared falsa."""

    def __init__(self, tam=0.1, min_puntos=5, ventana=0.5, radio=4.0, z_min_rel=-0.2):
        self.z_min_rel = float(z_min_rel)
        self.tam = float(tam)
        self.min_puntos = int(min_puntos)
        self.ventana = float(ventana)
        self.radio = float(radio)
        self.hist = []                  # [(t, claves de voxel de cada punto)]

    def filtrar(self, t, xyz, centro):
        """xyz (n, 3) en el mapa, centro (x, y, z) del lidar (/state_estimation). Devuelve la mascara de puntos a conservar."""
        xyz = np.asarray(xyz, np.float64)
        n = len(xyz)
        if n == 0:
            return np.zeros(0, bool)
        ijk = indices(xyz, self.tam)
        claves = codificar(ijk)
        self.hist = [(tt, c) for tt, c in self.hist if t - tt <= self.ventana and tt <= t]
        self.hist.append((t, claves))
        todas = np.concatenate([c for _, c in self.hist])
        uk, cuentas = np.unique(todas, return_counts=True)
        cerca = ((np.hypot(xyz[:, 0] - centro[0], xyz[:, 1] - centro[1]) < self.radio)
                 & (xyz[:, 2] - centro[2] > self.z_min_rel))
        ok = np.ones(n, bool)
        if cerca.any():
            ok[cerca] = contar_vecindario(ijk[cerca], uk, cuentas) >= self.min_puntos
        return ok


class AcumuladorMapa(object):
    """Junta nubes en voxeles de lado 'tam' (el mapa que se arma mientras camina) y CUENTA en cuantas nubes distintas
    se vio cada voxel. 30/10: el L1 tira puntos sueltos (ruido, reflejos del domo, vidrios) que aparecen UNA vez; una
    pared aparece nube tras nube. puntos(min_vistas=3) deja solo lo que se vio en 3+ nubes: el mapa limpio.

    31/10 tarde: CELDAS. 'xq demora tanto haciendo el scan?': el L1 ve casi todo el piso a menos de 1 m (sesion
    20261031_214749: de 492 puntos por barrido, 365 a < 1 m y solo 46 a > 2 m), asi que un voxel de 5 cm de una pared a
    3 m tardaba 34 s (mediana) en juntar 5 vistas y el 72 % no llegaba nunca. Ahora tambien se cuenta en cuantas nubes se
    vio cada CELDA de 'celda' m (3 voxeles de lado, 15 cm): un voxel se muestra si se vio en min_vistas nubes O si se vio
    una vez y su celda en min_celda nubes. Una pared lejana junta vistas en la celda enseguida; un punto suelto de ruido
    no (su celda tambien se ve una vez). Medido con esa sesion: las paredes aparecen al primer barrido (antes 24.5 s de
    mediana), 3.2 veces mas pared, y lo que se agrega esta pegado a lo que ya habia (15 voxeles a mas de 30 cm del
    mapa HD)."""

    def __init__(self, tam=0.05, max_voxeles=5_000_000, celda=0.15):
        self.tam = float(tam)
        self.max_voxeles = int(max_voxeles)
        # celda = k voxeles de lado (entero: los bordes de la celda coinciden con los de los voxeles); None/0 = sin celdas
        self.k = max(1, int(round(float(celda) / self.tam))) if celda else 0
        self.celda = self.k * self.tam
        self.borrar()

    def agregar(self, xyz):
        if len(xyz):
            ijk = indices(xyz, self.tam)
            self.pendientes.append(np.unique(codificar(ijk)))    # cada nube cuenta una vez
            if self.k:
                self.c_pendientes.append(np.unique(codificar(np.floor_divide(ijk, self.k))))

    def _sumar(self, claves, cuentas, pendientes):
        uk, cnt = np.unique(np.concatenate(pendientes), return_counts=True)
        juntas = np.union1d(claves, uk)
        if len(juntas) > self.max_voxeles:
            # lleno: lo que ya estaba queda entero (sigue sumando vistas) y entra lo nuevo que quepa
            nuevas = np.setdiff1d(uk, claves, assume_unique=True)
            lugar = max(0, self.max_voxeles - len(claves))
            juntas = np.union1d(claves, nuevas[:lugar])
            self.lleno = True
        c = np.zeros(len(juntas), np.int32)
        if len(claves):
            c[np.searchsorted(juntas, claves)] += cuentas
        dentro = np.isin(uk, juntas, assume_unique=True)
        c[np.searchsorted(juntas, uk[dentro])] += cnt[dentro].astype(np.int32)
        return juntas, c

    def consolidar(self):
        if self.pendientes:
            self.claves, self.cuentas = self._sumar(self.claves, self.cuentas, self.pendientes)
            self.pendientes = []
        if self.c_pendientes:
            self.c_claves, self.c_cuentas = self._sumar(self.c_claves, self.c_cuentas, self.c_pendientes)
            self.c_pendientes = []
        return len(self.claves)

    def visibles(self, min_vistas=1, min_celda=0):
        """Mascara (sobre self.claves) de los voxeles a mostrar: vistos en >= min_vistas nubes, o (min_celda > 0) vistos y
        con su celda vista en >= min_celda nubes."""
        self.consolidar()
        ok = self.cuentas >= min_vistas
        if min_celda and self.k and len(self.c_claves) and not ok.all():
            resto = np.flatnonzero(~ok)
            ck = codificar(np.floor_divide(decodificar(self.claves[resto]), self.k))
            j = np.searchsorted(self.c_claves, ck)
            j[j >= len(self.c_claves)] = 0
            ok[resto[(self.c_claves[j] == ck) & (self.c_cuentas[j] >= min_celda)]] = True
        return ok

    def puntos(self, tam_salida=None, min_vistas=1, min_celda=0):
        """Centros de los voxeles a mostrar (ver visibles) (m, float32). tam_salida > tam: mas liviano (RViz)."""
        if min_vistas > 1 or min_celda:
            ok = self.visibles(min_vistas, min_celda)          # (consolida: recien despues se lee self.claves)
            claves = self.claves[ok]
        else:
            self.consolidar()
            claves = self.claves
        if tam_salida and tam_salida > self.tam:
            xyz = (decodificar(claves) + 0.5) * self.tam
            claves = np.unique(codificar(indices(xyz, tam_salida)))
            return ((decodificar(claves) + 0.5) * tam_salida).astype(np.float32)
        return ((decodificar(claves) + 0.5) * self.tam).astype(np.float32)

    def borrar(self):
        self.claves = np.zeros(0, np.int64)
        self.cuentas = np.zeros(0, np.int32)
        self.pendientes = []
        self.c_claves = np.zeros(0, np.int64)
        self.c_cuentas = np.zeros(0, np.int32)
        self.c_pendientes = []
        self.lleno = False


def escribir_pcd(ruta, xyz):
    """PCD binario (x y z float32): lo abren CloudCompare, PCL, Open3D, RViz (con un nodo)..."""
    xyz = np.ascontiguousarray(np.asarray(xyz, np.float32).reshape(-1, 3))
    n = len(xyz)
    cab = ("# .PCD v0.7 - go2v2\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
           "WIDTH %d\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\nDATA binary\n" % (n, n))
    with open(ruta, "wb") as f:
        f.write(cab.encode("ascii"))
        f.write(xyz.tobytes())
    return n


def xyz_de_nube(data, n, paso, offsets):
    """Bytes de un PointCloud2 (n puntos de 'paso' bytes, x y z float32 en 'offsets') -> (n, 3)."""
    crudo = np.frombuffer(data, dtype=np.uint8, count=n * paso).reshape(n, paso)
    xyz = np.empty((n, 3), np.float32)
    for i, o in enumerate(offsets):
        xyz[:, i] = np.ascontiguousarray(crudo[:, o:o + 4]).view(np.float32)[:, 0]
    return xyz, crudo


def calibrar_fantasmas(nubes, centros, tam=0.1, radio=4.0, z_min_rel=-0.2, ventanas=(0.5, 0.75, 1.0),
                       minimos=range(2, 9), guardar_real=0.97, persistencia=0.15):
    """Elige min_puntos y ventana del filtro de fantasmas con lo que el lidar vio quieto / girando en el sitio.

    nubes: [(t, xyz (n, 3) en el mapa)], centros: [(x, y, z)] del lidar en cada nube.
      REAL     = punto cuyo voxel aparece en muchas nubes (>= 'persistencia' de ellas, minimo 3): paredes,
                 muebles, patas. Tiene que QUEDAR.
      FANTASMA = punto cuyo voxel aparece en UNA sola nube y sin nada real alrededor: ruido. Tiene que IRSE.
    Para cada ventana se cuenta el vecindario de cada punto como lo hace el filtro, y se prueban todos los
    minimos: gana el que saca mas fantasmas guardando al menos 'guardar_real' de lo real (a igualdad, la
    ventana mas corta: reacciona antes). Tope 8: una persona CAMINANDO deja menos puntos en el mismo lugar que
    algo quieto, y un filtro mas exigente la podria borrar. Devuelve un dict con min_puntos, ventana y como queda."""
    n = len(nubes)
    if n < 10:
        return None
    claves = []
    for (t, xyz), c in zip(nubes, centros):
        xyz = np.asarray(xyz, np.float64)
        dentro = ((np.hypot(xyz[:, 0] - c[0], xyz[:, 1] - c[1]) < radio) & (xyz[:, 2] - c[2] > z_min_rel))
        claves.append((t, codificar(indices(xyz, tam)), dentro, indices(xyz, tam)))
    # en cuantas nubes aparece cada voxel
    por_nube = np.concatenate([np.unique(k) for _, k, _, _ in claves])
    uk, veces = np.unique(por_nube, return_counts=True)
    umbral_real = max(3, int(np.ceil(persistencia * n)))

    def apariciones(k):
        i = np.searchsorted(uk, k)
        i[i >= len(uk)] = 0
        return np.where(uk[i] == k, veces[i], 0)
    real_uk = uk[veces >= umbral_real]
    real_cnt = np.ones(len(real_uk), np.int64)
    etiquetas = []
    for t, k, dentro, ijk in claves:
        ap = apariciones(k)
        real = dentro & (ap >= umbral_real)
        aislado = contar_vecindario(ijk, real_uk, real_cnt) == 0
        fantasma = dentro & (ap == 1) & aislado
        etiquetas.append((real, fantasma))
    tot_real = sum(int(r.sum()) for r, _ in etiquetas)
    tot_fant = sum(int(f.sum()) for _, f in etiquetas)
    if tot_real == 0:
        return None
    resultados = []
    for v in ventanas:
        cr, cf = [], []
        hist = []
        for (t, k, dentro, ijk), (real, fant) in zip(claves, etiquetas):
            hist = [(tt, kk) for tt, kk in hist if t - tt <= v and tt <= t]
            hist.append((t, k))
            uk2, cu2 = np.unique(np.concatenate([kk for _, kk in hist]), return_counts=True)
            cnt = contar_vecindario(ijk, uk2, cu2)
            cr.append(cnt[real])
            cf.append(cnt[fant])
        cr = np.concatenate(cr) if cr else np.zeros(0, np.int64)
        cf = np.concatenate(cf) if cf else np.zeros(0, np.int64)
        for m in minimos:
            guarda = float((cr >= m).mean()) if len(cr) else 1.0
            quita = float((cf < m).mean()) if len(cf) else 0.0
            resultados.append({"ventana": float(v), "min_puntos": int(m), "guarda_real": round(guarda, 4),
                               "quita_fantasmas": round(quita, 4)})
    buenos = [r for r in resultados if r["guarda_real"] >= guardar_real]
    if buenos:
        # los que sacan casi tantos fantasmas como el mejor (0.5 %): de esos, el que mas real guarda
        tope = max(r["quita_fantasmas"] for r in buenos)
        casi = [r for r in buenos if r["quita_fantasmas"] >= tope - 0.005]
        mejor = max(casi, key=lambda r: (r["guarda_real"], -r["ventana"], -r["min_puntos"]))
    else:
        mejor = max(resultados, key=lambda r: (r["guarda_real"], r["quita_fantasmas"]))
        mejor = dict(mejor, aviso="no llegue a guardar %.0f %% de lo real: uso el mas suave" % (100 * guardar_real))
    mejor.update({"nubes": n, "puntos_reales": tot_real, "fantasmas_vistos": tot_fant})
    return mejor
