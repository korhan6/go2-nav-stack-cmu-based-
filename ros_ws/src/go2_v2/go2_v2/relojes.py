"""Relojes: llevar la hora de un sensor (reloj del perro, tick del MCU) a la hora de la laptop (sin ROS: se prueba
sola, pruebas/prueba_patas.py).

30/10: antes go2_sensores medía el desfase UNA vez (el primer segundo) y lo dejaba fijo. Los relojes del perro y de
la laptop no andan exactamente igual (decenas de ppm: decenas de ms cada 10 minutos). Con Point-LIO daba igual
(nube e IMU del L1 vienen del mismo reloj), pero FAST-LIO ahora usa la IMU del CUERPO (otro reloj: el tick del MCU) y
las dos tienen que estar en la MISMA linea de tiempo. Aca las dos se llevan a la hora de la laptop y se siguen.

Como: desfase = minimo de (llegada - sello) en una ventana (el minimo = el mensaje que llego con la menor demora),
seguido despacio (como mucho 'slew' s por s) para que los sellos nunca vayan para atras.
"""
import collections


class RelojMin(object):
    """llegada (hora de la laptop, s) y sello (hora del sensor, s) -> desfase tal que sello + desfase ~ llegada - demora
    minima. None mientras junta el primer 'arranque' s."""

    def __init__(self, ventana=4.0, cubeta=0.25, slew=0.002, arranque=1.0, salto=0.5):
        self.ventana = float(ventana)
        self.cubeta = float(cubeta)
        self.slew = float(slew)
        self.arranque = float(arranque)
        self.salto = float(salto)          # s: si el minimo cambia mas que esto de golpe, el reloj del sensor salto
        self.cubetas = collections.deque()  # [(t de la cubeta, minimo de la cubeta)]
        self.t0 = None
        self.desfase = None
        self.t_ult = None
        self.saltos = 0

    def _minimo(self):
        return min(m for _, m in self.cubetas)

    def actualizar(self, llegada, sello):
        d = llegada - sello
        if self.t0 is None:
            self.t0 = llegada
        k = llegada - (llegada % self.cubeta)
        if self.cubetas and self.cubetas[-1][0] == k:
            if d < self.cubetas[-1][1]:
                self.cubetas[-1] = (k, d)
        else:
            self.cubetas.append((k, d))
        while self.cubetas and llegada - self.cubetas[0][0] > self.ventana:
            self.cubetas.popleft()
        m = self._minimo()
        if self.desfase is None:
            if llegada - self.t0 < self.arranque:
                return None
            self.desfase = m
            self.t_ult = llegada
            return self.desfase
        if abs(m - self.desfase) > self.salto:
            # el sensor se reinicio / su reloj salto: se acepta el nuevo de una vez (y se cuenta, para avisar)
            self.saltos += 1
            self.desfase = m
            self.cubetas.clear()
            self.cubetas.append((k, d))
            self.t_ult = llegada
            return self.desfase
        dt = max(0.0, llegada - self.t_ult)
        self.t_ult = llegada
        paso = self.slew * dt
        self.desfase += max(-paso, min(paso, m - self.desfase))
        return self.desfase


class RelojTick(object):
    """El 'tick' de LowState (ms del MCU del perro, 500 Hz) -> hora de la laptop, sin el temblor de la llegada.
    Se valida solo: si los ticks no avanzan como un contador de ms (1 a 5 ms por mensaje la mayoria de las veces)
    el parser esta mal o el firmware no lo llena -> valido() = False y hay que usar la llegada."""

    def __init__(self, **kw):
        self.r = RelojMin(**kw)
        self.prev = None
        self.buenos = 0
        self.malos = 0
        self.vueltas = 0

    def valido(self):
        n = self.buenos + self.malos
        return n >= 200 and self.buenos >= 0.9 * n

    def hora(self, llegada, tick):
        """tick (entero, ms) -> hora en la linea de tiempo de la laptop (s), o None (todavia midiendo / tick malo)."""
        if self.prev is not None:
            d = (tick - self.prev) & 0xFFFFFFFF
            if 1 <= d <= 5:
                self.buenos += 1
            elif d != 0:
                self.malos += 1
            if self.buenos + self.malos > 5000:          # ventana movil: que un tick malo de hace una hora no pese
                self.buenos //= 2
                self.malos //= 2
            if tick < self.prev and d <= 5:
                self.vueltas += 1                          # el contador de 32 bits dio la vuelta (49 dias)
        self.prev = tick
        s = (tick + self.vueltas * 4294967296.0) * 1e-3
        off = self.r.actualizar(llegada, s)
        if off is None or not self.valido():
            return None
        return s + off


class RelojLlegada(object):
    """Respaldo si el tick no sirve: la hora de llegada sin el temblor (un PLL alrededor del periodo medido que sigue
    el BORDE de abajo: un mensaje que llega antes de lo previsto pesa mucho, uno que llega tarde casi nada, porque la
    demora solo suma) y siempre creciente."""

    def __init__(self, k=0.02, k_temprano=0.5, n_periodo=500):
        self.k = float(k)
        self.k_temprano = float(k_temprano)
        self.s = None
        self.llegadas = collections.deque(maxlen=n_periodo)

    @property
    def periodo(self):
        n = len(self.llegadas)
        return None if n < 10 else (self.llegadas[-1] - self.llegadas[0]) / (n - 1)

    def hora(self, llegada):
        if self.llegadas and llegada - self.llegadas[-1] > 0.2:
            self.llegadas.clear()                          # hubo un corte: el periodo se vuelve a medir
            self.s = None
        self.llegadas.append(llegada)
        if self.s is None:
            self.s = llegada
            return llegada
        per = self.periodo
        if per is None:
            self.s = max(llegada, self.s + 1e-5)
            return self.s
        pred = self.s + per
        e = llegada - pred
        s = pred + (self.k_temprano if e < 0 else self.k) * e
        if abs(llegada - s) > 0.05:                         # se fue lejos (pausa, cola): se re-engancha
            s = llegada
        self.s = max(s, self.s + 1e-5)
        return self.s
