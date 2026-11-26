"""19/11 go2_brazo: que hace el myCobot en cada momento (sin ROS, probado en pruebas/prueba_brazo.py).

MODOS (uno a la vez; el nodo go2_brazo es el UNICO que mueve el brazo):
  plegado   compacto sobre el lomo. Es a donde vuelve SIEMPRE que hay riesgo (ver SEGURIDAD).
  vigia     (por defecto, L3) la 'cabeza' del perro: mira hacia donde va y, cuando el perro tiene una DUDA, la confirma:
            - el terreno ve una bajada / caida / escalera -> el brazo la mira y, si el perro esta quieto o lento,
              SE ASOMA (dos fotos con paralaje) y dice si es real o un reflejo (/go2/brazo/bajada);
            - algo cerca adelante (el freno o el mapa) -> la mira y dice que es (/go2/brazo/veo: 'silla 87 %').
  persona   (R3 en el control, 'go2v2 brazo persona') SIGUE A UNA PERSONA y no la pierde de vista: la sigue en 3D (no en
            pixeles), predice para donde va, si alguien la tapa sigue la prediccion, si se pierde la busca para el lado
            por el que se fue y despues da la vuelta entera. Al engancharla la saluda (asiente dos veces).
  objeto    ('go2v2 brazo objeto [clase]') igual con un objeto (pelota, taza, ...; sin clase: lo mas grande del centro).
  asomarse  ('go2v2 brazo asomarse' o solo, desde vigia): se asoma sobre la nariz del perro a la bajada.

SEGURIDAD (gana sobre cualquier modo; vuelve solo al modo de antes 1.5 s despues):
  - el perro va rapido (> v_plegar m/s), esta en una escalera, acostado / levantandose, o sin pose -> plegado;
  - todas las articulaciones por encima del lomo y no hacia atras (brazo_cine.seguro); velocidad del brazo limitada.
"""
import math

import numpy as np

try:
    from . import brazo_cine as BC
except ImportError:
    import brazo_cine as BC

LED = {"plegado": (40, 40, 40), "vigia": (0, 60, 255), "persona": (0, 255, 0), "objeto": (255, 150, 0),
       "perdido": (255, 200, 0), "asomarse": (200, 0, 255), "real": (255, 0, 0), "falsa": (0, 255, 160),
       "no_se": (255, 255, 0), "riesgo": (255, 60, 0)}


class Perro(object):
    """Lo que el brazo necesita saber del perro (lo llena el nodo)."""

    def __init__(self):
        self.v = 0.0                  # m/s
        self.w = 0.0                  # rad/s
        self.acostado = False
        self.escalera = False         # maniobra de escalera en curso
        self.pose_ok = False
        self.T_mapa_base = None       # 4x4
        self.rumbo_brazo = 0.0        # rad: hacia donde va (en el marco del brazo), para mirar adelante


class Duda(object):
    """Algo que el perro no sabe que es: tipo 'bajada' | 'caida' | 'subida' | 'obstaculo'; p = punto en el MAPA."""

    def __init__(self, tipo, p_mapa, yaw_mapa=0.0, ancho=1.0, piso=None, t=0.0):
        self.tipo, self.p, self.yaw, self.ancho, self.piso, self.t = tipo, np.asarray(p_mapa, float), yaw_mapa, \
            ancho, piso, t
        self.mirada = False
        self.veredicto = None


class Brazo(object):
    def __init__(self, camara, montaje, v_plegar=0.7, vel_max=70, vel_min=25, z_min=0.04, t_buscar=6.0,
                 baseline=0.08, verificar_auto=True, quieto=True, auto_persona=True, t_soltar=3.0):
        self.cam, self.mont = camara, montaje
        self.ik = BC.Mirar(camara, z_min=z_min)
        self.v_plegar, self.vel_max, self.vel_min = v_plegar, vel_max, vel_min
        self.t_buscar, self.baseline = t_buscar, baseline
        self.verificar_auto = verificar_auto
        # 19/11 (etapa temprana): vigia QUIETO mirando al frente (sin barrer ni mirar dudas) y, si ve una persona, se
        # engancha solo; si la pierde t_soltar s, vuelve a quieto (sin buscar)
        self.quieto, self.auto_persona, self.t_soltar = quieto, auto_persona, t_soltar
        self.auto = False
        self.q_quieto = None
        self.modo = "plegado"
        self.modo_pedido = "plegado"
        self.clase = "persona"
        self.q_obj = np.array(BC.POSES["plegado"], float)
        self.vel = 30
        self.t_riesgo = -1e9
        self.riesgo = None
        self.texto = "plegado"
        self.led = LED["plegado"]
        self.gesto = []               # [(t_hasta, q)] secuencia del saludo
        self.saludado = False
        self.dudas = []
        self.duda_actual = None
        self.t_duda = 0.0
        self.as_ = None               # estado de asomarse
        self.mirar_p = None
        self.t_ultimo_visto = -1e9
        self.busqueda_t0 = None
        self.dir_perdida = 0.0
        self.eventos = []             # [(nivel, texto)] para el log del nodo
        self.veredicto = None

    # ------------------------------------------------------------------------------------------ ordenes
    def ordenar(self, t, orden):
        """'persona' | 'objeto [clase]' | 'vigia' | 'plegar' | 'asomarse' | 'saludo' | 'parar'."""
        partes = str(orden).strip().lower().split()
        if not partes:
            return
        o = partes[0]
        if o in ("persona", "seguir", "personas"):
            self._a(t, "persona")
            self.clase = "persona"
        elif o in ("objeto", "cosa"):
            self.clase = " ".join(partes[1:]) or "*"
            self._a(t, "objeto")
        elif o in ("vigia", "cabeza", "mirar"):
            self._a(t, "vigia")
        elif o in ("plegar", "plegado", "guardar", "parar"):
            self._a(t, "plegado")
        elif o in ("asomarse", "asomate", "verificar"):
            d = self._duda_bajada(t)
            if d is None:
                self.eventos.append(("warn", "asomarse: no hay ninguna bajada / caida a la vista para verificar"))
            else:
                self._empezar_asomarse(t, d)
        elif o in ("saludo", "saludar"):
            self._saludo(t)
        else:
            self.eventos.append(("warn", "orden desconocida: %r" % orden))

    def alternar(self, t, modo):
        """Botones del control: el mismo boton prende y apaga (vuelve a vigia)."""
        self._a(t, "vigia" if self.modo_pedido == modo else modo)

    def enganchar(self, t):
        """El nodo vio una persona estando en vigia: a seguirla (sola; si la pierde vuelve a vigia)."""
        self._a(t, "persona")
        self.clase = "persona"
        self.auto = True
        self.t_ultimo_visto = t

    def _a(self, t, modo):
        self.auto = False
        if modo != self.modo_pedido:
            self.eventos.append(("info", "modo: %s -> %s" % (self.modo_pedido, modo)))
        self.modo_pedido = modo
        self.saludado = False
        self.as_ = None
        self.busqueda_t0 = None

    # ------------------------------------------------------------------------------------------ dudas
    def poner_dudas(self, t, dudas):
        """Lista nueva de dudas (del terreno / escaleras / obstaculos). Conserva lo ya mirado (mismo lugar)."""
        nuevas = []
        for d in dudas:
            vieja = next((v for v in self.dudas if v.tipo == d.tipo and np.linalg.norm(v.p[:2] - d.p[:2]) < 0.4), None)
            if vieja is not None:
                d.mirada, d.veredicto = vieja.mirada, vieja.veredicto
            nuevas.append(d)
        self.dudas = nuevas

    def _duda_bajada(self, t):
        cand = [d for d in self.dudas if d.tipo in ("bajada", "caida") and d.veredicto is None]
        return cand[0] if cand else None

    # ------------------------------------------------------------------------------------------ ciclo
    def ciclo(self, t, q, perro, objetivo=None):
        """q: angulos actuales (grados). objetivo: Seguidor3D (o None). -> (q_obj grados, velocidad 1-100) o None
        si no hay que mandar nada. Llena self.texto / self.led / self.eventos."""
        q = np.asarray(q, float)
        riesgo = self._riesgo(perro)
        if riesgo:
            if self.riesgo is None:
                self.eventos.append(("warn", "PLEGADO por seguridad: %s" % riesgo))
            self.riesgo, self.t_riesgo = riesgo, t
            self.modo = "plegado"
            self.as_ = None
            self.texto, self.led = "PLEGADO: %s" % riesgo, LED["riesgo"]
            return self._mandar(BC.POSES["plegado"], 40)
        if self.riesgo is not None and t - self.t_riesgo < 1.5:
            return self._mandar(BC.POSES["plegado"], 40)
        if self.riesgo is not None:
            self.eventos.append(("info", "sin riesgo: vuelvo a %s" % self.modo_pedido))
        self.riesgo = None
        self.modo = self.modo_pedido
        if self.gesto:
            while self.gesto and t > self.gesto[0][0]:
                self.gesto.pop(0)
            if self.gesto:
                return self._mandar(self.gesto[0][1], 80)
        if self.as_ is not None:
            return self._asomarse(t, q, perro)
        if self.modo == "plegado":
            self.texto, self.led = "plegado", LED["plegado"]
            return self._mandar(BC.POSES["plegado"], 30)
        if self.modo in ("persona", "objeto"):
            return self._seguir(t, q, perro, objetivo)
        return self._vigia(t, q, perro)

    def _riesgo(self, perro):
        if perro.escalera:
            return "el perro esta en una escalera"
        if perro.acostado:
            return "el perro esta acostado"
        if abs(perro.v) > self.v_plegar:
            return "el perro va a %.1f m/s (> %.1f)" % (abs(perro.v), self.v_plegar)
        return None

    def _mandar(self, q, vel):
        q = np.clip(np.asarray(q, float), BC.Q_MIN, BC.Q_MAX)
        if not BC.seguro(q, z_min=self.ik.z_min - 0.01):
            q = np.asarray(BC.POSES["plegado"], float)
            vel = 30
        self.q_obj, self.vel = q, int(np.clip(vel, 1, 100))
        return self.q_obj, self.vel

    def _mirar(self, q, p_brazo, c_pref=None, w_pos=None, vel=None):
        q2, err = self.ik.resolver(p_brazo, q, c_pref=c_pref, iters=15, w_pos=w_pos)
        self.mirar_p = np.asarray(p_brazo, float)
        if vel is None:
            # rapido si esta lejos de apuntar, suave cuando ya apunta (no 'tiembla')
            d = float(np.abs(q2 - q).max())
            vel = self.vel_min + (self.vel_max - self.vel_min) * min(1.0, d / 25.0)
        return self._mandar(q2, vel)

    # ------------------------------------------------------------------------------------------ seguir
    def _seguir(self, t, q, perro, obj):
        nombre = "persona" if self.modo == "persona" else ("objeto (%s)" % self.clase)
        if obj is not None and obj.activo and t - obj.visto < 0.6:
            if not self.saludado and obj.n_visto >= 5 and self.modo == "persona":
                self.saludado = True
                self.eventos.append(("info", "te veo: te sigo (%s %.0f %%)" % (obj.clase, 100 * obj.conf)))
                self._saludo(t)
            self.t_ultimo_visto = t
            self.busqueda_t0 = None
            p = obj.prediccion(t + 0.15)                      # adelantado a la latencia del brazo
            dist = float(np.linalg.norm(p[:2]))
            self.dir_perdida = math.atan2(obj.v[1], obj.v[0]) if np.linalg.norm(obj.v[:2]) > 0.15 else \
                math.atan2(p[1], p[0])
            self.texto = "%s: %s a %.1f m" % (nombre, obj.clase, dist)
            self.led = LED[self.modo]
            return self._mirar(q, p)
        if obj is not None and obj.activo and t - obj.visto < 1.5:
            # tapado / un par de cuadros sin deteccion: sigue la prediccion
            p = obj.prediccion(t)
            self.texto, self.led = "%s: tapado, sigo donde deberia estar" % nombre, LED["perdido"]
            return self._mirar(q, p)
        if self.auto and t - self.t_ultimo_visto > self.t_soltar:
            self.eventos.append(("info", "se fue la persona: vuelvo a vigia"))
            self._a(t, "vigia")
            self.modo = "vigia"
            return self._vigia(t, q, perro)
        if self.auto:
            p = self.mirar_p if self.mirar_p is not None else np.array([2.0, 0.0, 0.4])
            self.texto, self.led = "persona: te perdi, espero (%.0f s)" % (t - self.t_ultimo_visto), LED["perdido"]
            return self._mirar(q, p, vel=30)
        # perdido: busca para el lado por el que se fue y despues da la vuelta
        if self.busqueda_t0 is None:
            self.busqueda_t0 = t
            self.eventos.append(("warn", "te perdi de vista: te busco"))
        s = t - self.busqueda_t0
        base = self.dir_perdida
        if s < self.t_buscar:
            ang = base + math.radians(40.0) * math.sin(2 * math.pi * s / 3.0)
            elev = 0.25 + 0.25 * math.sin(2 * math.pi * s / 5.0)
        else:
            ang = base + math.radians(30.0) * (s - self.t_buscar)          # vuelta entera despacio
            elev = 0.3
        ang = (ang + math.pi) % (2 * math.pi) - math.pi
        ang = float(np.clip(ang, -math.radians(160), math.radians(160)))
        p = np.array([2.5 * math.cos(ang), 2.5 * math.sin(ang), elev])
        self.texto, self.led = "%s: te perdi, buscando (%.0f s)" % (nombre, s), LED["perdido"]
        return self._mirar(q, p, vel=35)

    # ------------------------------------------------------------------------------------------ vigia
    def _vigia(self, t, q, perro):
        self.led = LED["vigia"]
        if self.quieto:
            # la pose se calcula UNA vez y se mantiene (recalcularla cada ciclo la hace temblar medio grado)
            self.texto = "vigia: quieto, mirando al frente"
            if self.q_quieto is None:
                r = self._mirar(q, np.array([2.0, 0.0, 0.4]), vel=30)
                if r is None:
                    return None
                self.q_quieto = np.array(r[0], float)
            return self._mandar(self.q_quieto, 30)
        if perro.T_mapa_base is not None:
            # 1) una bajada sin verificar, cerca y con el perro casi quieto: asomarse
            d = self._duda_bajada(t)
            if d is not None and self.verificar_auto:
                pb = self.mont.a_brazo(perro.T_mapa_base, [d.p[0], d.p[1], d.piso if d.piso is not None else 0.0])
                if np.hypot(pb[0], pb[1]) < 2.0 and abs(perro.v) < 0.12 and abs(perro.w) < 0.3:
                    return self._empezar_asomarse(t, d, q=q, perro=perro)
            # 2) otra duda sin mirar: mirarla 1.5 s (el nodo dice que es lo que ve ahi)
            if self.duda_actual is None or t - self.t_duda > 1.5:
                if self.duda_actual is not None:
                    self.duda_actual.mirada = True
                pend = [x for x in self.dudas if not x.mirada]
                self.duda_actual = pend[0] if pend else None
                self.t_duda = t
            if self.duda_actual is not None:
                x = self.duda_actual
                pb = self.mont.a_brazo(perro.T_mapa_base, [x.p[0], x.p[1], x.piso if x.piso is not None else x.p[2]])
                self.texto = "vigia: miro %s a %.1f m" % (x.tipo, float(np.hypot(pb[0], pb[1])))
                return self._mirar(q, pb)
        # 3) nada que confirmar: mira hacia donde va el perro, barriendo un poco
        a = perro.rumbo_brazo + math.radians(25.0) * math.sin(2 * math.pi * t / 8.0)
        p = np.array([1.8 * math.cos(a), 1.8 * math.sin(a), -0.15])
        self.texto = "vigia: miro hacia donde voy"
        return self._mirar(q, p, vel=30)

    # ------------------------------------------------------------------------------------------ asomarse
    def _empezar_asomarse(self, t, d, q=None, perro=None):
        self.as_ = {"duda": d, "fase": "ir", "t": t, "fotos": []}
        self.eventos.append(("info", "me asomo a la %s para ver si es real" % d.tipo))
        if q is None:
            return None
        return self._asomarse(t, q, perro)

    def _asomarse(self, t, q, perro):
        """Fases: ir (camara arriba de la nariz mirando el borde) -> foto A -> correrse 8 cm -> foto B -> calcular
        (lo hace el nodo con las fotos) -> volver."""
        a = self.as_
        d = a["duda"]
        self.led = LED["asomarse"]
        if perro.T_mapa_base is None or t - a["t"] > 20.0:
            self.eventos.append(("warn", "asomarse: cancelado (%s)" % ("sin pose" if perro.T_mapa_base is None
                                                                         else "tardo demasiado")))
            self.as_ = None
            return self._mandar(BC.POSES["cuello"], 30)
        if abs(perro.v) > 0.15 or abs(perro.w) > 0.4:
            self.texto = "asomarse: espero que el perro se quede quieto"
            a["t_quieto"] = None
            return None
        piso = d.piso if d.piso is not None else 0.0
        pb = self.mont.a_brazo(perro.T_mapa_base, [d.p[0], d.p[1], piso])
        # la camara bien adelante y arriba de la nariz, del lado del borde
        dir_ = math.atan2(pb[1], pb[0])
        c = np.array([0.27 * math.cos(dir_), 0.27 * math.sin(dir_) - 0.04, 0.22])
        lat = np.array([-math.sin(dir_), math.cos(dir_), 0.0]) * self.baseline
        if a["fase"] in ("ir", "foto_a"):
            c_obj = c - lat / 2
        else:
            c_obj = c + lat / 2
        q2, err = self.ik.resolver(pb, q, c_pref=c_obj, iters=25, w_pos=10.0)
        self._mandar(q2, 35)
        quieto = float(np.abs(np.asarray(q) - self.q_obj).max()) < 1.5
        a.setdefault("t_quieto", None)
        if quieto and a["t_quieto"] is None:
            a["t_quieto"] = t
        if not quieto:
            a["t_quieto"] = None
        listo = a["t_quieto"] is not None and t - a["t_quieto"] > 0.6
        if a["fase"] == "ir" and listo:
            a["fase"] = "foto_a"
        elif a["fase"] == "foto_a" and "foto_a" in a:
            a["fase"] = "mover"
            a["t_quieto"] = None
        elif a["fase"] == "mover" and listo:
            a["fase"] = "foto_b"
        elif a["fase"] == "foto_b" and "foto_b" in a:
            a["fase"] = "calcular"
        self.texto = "asomarse a la %s: %s" % (d.tipo, {"ir": "me acomodo", "foto_a": "foto 1", "mover": "me corro",
                                                     "foto_b": "foto 2", "calcular": "calculo"}[a["fase"]])
        a["pb"] = pb
        a["piso_brazo"] = pb[2]
        # hacia donde baja, en el marco del brazo (el yaw de la duda es del mapa)
        T = perro.T_mapa_base @ self.mont.T
        a["yaw_brazo"] = d.yaw - math.atan2(T[1, 0], T[0, 0])
        return self.q_obj, self.vel

    def quiere_foto(self):
        """El nodo pregunta si tiene que sacar una foto ahora: 'foto_a' | 'foto_b' | None."""
        if self.as_ is None:
            return None
        f = self.as_["fase"]
        return f if f in ("foto_a", "foto_b") and f not in self.as_ else None

    def dar_foto(self, cual, img, T_cam):
        if self.as_ is not None:
            self.as_[cual] = (img, T_cam)

    def para_calcular(self):
        """-> (img_a, T_a, img_b, T_b, borde_brazo, yaw_brazo, z_piso_brazo, ancho, duda) o None."""
        a = self.as_
        if a is None or a["fase"] != "calcular":
            return None
        d = a["duda"]
        return (a["foto_a"][0], a["foto_a"][1], a["foto_b"][0], a["foto_b"][1], a["pb"][:2], a["yaw_brazo"],
                a["piso_brazo"], d.ancho, d)

    def resultado(self, t, r):
        """El nodo calculo el paralaje: guardar el veredicto y volver al modo de antes."""
        a = self.as_
        if a is None:
            return
        d = a["duda"]
        d.veredicto = r["veredicto"]
        d.mirada = True
        self.veredicto = r
        self.led = LED.get(r["veredicto"], LED["no_se"])
        self.eventos.append(("warn" if r["veredicto"] == "real" else "info",
                             "%s: %s -> %s" % (d.tipo.upper(), r["veredicto"].upper(), r["motivo"])))
        self.as_ = None

    # ------------------------------------------------------------------------------------------ gestos
    def _saludo(self, t):
        """Asentir dos veces (J4 +-12 grados) desde donde esta."""
        base = np.array(self.q_obj, float)
        seq = []
        for i, dq in enumerate((12, -12, 12, -12, 0)):
            q = base.copy()
            q[3] += dq
            seq.append((t + 0.35 * (i + 1), q))
        self.gesto = seq
