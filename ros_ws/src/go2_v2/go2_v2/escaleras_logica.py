"""Maniobras de ESCALERA (sin ROS: se prueba sola, pruebas/prueba_escaleras.py). La usa go2_escaleras.

Lo que pidio Korhan (27/10):
  * SUBIR: de frente. Si el planificador va hacia una subida, se alinea perpendicular a los escalones y sube
    RECTO (sin diagonales, que es donde el Go2 tropieza) hasta que el cuerpo vuelve a quedar horizontal arriba.
  * BAJAR: cuando ve la bajada (y la meta esta del otro lado / mas abajo, o se lo piden con
    /go2/bajar_escalera): se acerca de frente hasta quedar a 'd_giro' m del borde, GIRA 180 grados y baja
    EN REVERSA, despacio, recto y centrado, hasta que el cuerpo queda horizontal abajo.

Estados: libre (manda el planificador) | acercar -> girar -> retroceder (bajada) | alinear -> subir (subida) |
         parar (algo salio mal: se queda QUIETO hasta que lo toquen: palancas, meta nueva o cancelar).
Seguridad: inclinacion lateral o de cabeceo excesiva, tiempo maximo, recorrido maximo, la pose (SLAM) no
llega, no aparece la escalera despues de recorrer 'sin_escalera_m'. Las palancas (manual) cancelan siempre.
Inclinacion (roll/pitch) = IMU del cuerpo del Go2 (/lowstate), no la del SLAM.
"""
import math


def ang(a):
    return math.atan2(math.sin(a), math.cos(a))


def sat(v, lim):
    return max(-lim, min(lim, v))


class Escaleras(object):
    def __init__(self, v_baja=0.2, v_sube=0.35, v_acercar=0.2, d_activa=1.2, d_activa_subida=0.9, d_giro=0.75,
                 k_yaw=1.5, wz_max=0.8, wz_min=0.3, k_lat=1.2, vy_max=0.12, k_pos=0.8, tol_yaw_deg=5.0,
                 tol_pos=0.07, pitch_escalera_deg=8.0, pitch_plano_deg=4.0, plano_s=1.0, extra_m=0.3,
                 t_max=90.0, recorrido_max=7.0, sin_escalera_m=1.6, roll_max_deg=22.0, pitch_max_deg=40.0,
                 bloqueo_s=8.0, asistir_subida=True, meta_mas_alla=0.3, sensor_x=0.3, edad_max=0.5,
                 solo_otro_piso=True, auto_bajadas=True):
        self.v_baja, self.v_sube, self.v_acercar = v_baja, v_sube, v_acercar
        self.d_activa, self.d_activa_subida, self.d_giro = d_activa, d_activa_subida, d_giro
        self.k_yaw, self.wz_max, self.wz_min = k_yaw, wz_max, wz_min
        self.k_lat, self.vy_max, self.k_pos = k_lat, vy_max, k_pos
        self.tol_yaw = math.radians(tol_yaw_deg)
        self.tol_pos = tol_pos
        self.p_esc = math.radians(pitch_escalera_deg)
        self.p_plano = math.radians(pitch_plano_deg)
        self.plano_s, self.extra_m = plano_s, extra_m
        self.t_max, self.recorrido_max, self.sin_escalera_m = t_max, recorrido_max, sin_escalera_m
        self.roll_max = math.radians(roll_max_deg)
        self.pitch_max = math.radians(pitch_max_deg)
        self.bloqueo_s = bloqueo_s
        self.asistir_subida = asistir_subida
        self.meta_mas_alla = meta_mas_alla
        self.sensor_x = sensor_x
        self.edad_max = edad_max
        # 31/10: la maniobra arranca SOLA solo si la meta esta en OTRO PISO (35+ cm mas arriba / abajo) o si se pide
        # ('go2v2 bajar-escalera'). Antes bastaba con que la meta quedara "del otro lado" o, para subir, con ir hacia
        # adelante: con las escaleras FALSAS que ve el terreno en una sala (un sillon, una mesa baja, reflejos del
        # porcelanato: 'escalera: subida a 1.3 m (2 escalones de ~14 cm)' varias veces por segundo) el perro se ponia a
        # alinearse y "subir" muebles o a girar 180 grados frente a un reflejo
        self.solo_otro_piso = solo_otro_piso
        # 09/11 (Korhan): las BAJADAS (escalera o caida) se bajan solas si la ruta / meta sigue del otro lado del borde,
        # aunque la meta este en el mismo piso (en RViz la meta queda a la altura del piso: nunca era 'otro piso'). Las
        # SUBIDAS siguen pidiendo otro piso (el sillon de la sala). False = como antes.
        self.auto_bajadas = bool(auto_bajadas)
        # 25/11 CONFIRMAR CON LA CAMARA (Korhan): frente a una BAJADA, antes de girar 180 el perro se inclina hacia
        # adelante (Euler, go2_guardian) y go2_aruco saca dos fotos con la camara de la cara: si del otro lado del borde
        # el piso esta mas abajo es REAL y baja; si sigue a la altura del piso es FALSA (reflejo del porcelanato, piso
        # oscuro) y no baja; si no se puede saber (piso liso, poca luz), baja como antes (manda el lidar).
        # Lo de afuera (escaleras.py) lee pedido_confirmar y llama a veredicto(). confirmar = False: como antes
        self.confirmar = True
        self.confirmar_max_s = 20.0
        self.pedido_confirmar = None
        self.n_confirmar = 0
        self.k_rolido = 1.0     # 09/11: rad de rumbo por rad de rolido por segundo (bajando)
        self.meta_fin_ = None
        self.meta_fin_vale = 600.0      # s que sigue valiendo la meta final (hasta que llega o ponen otra)
        self.estado = "libre"
        self.motivo = ""
        self.esc = None             # la escalera de la maniobra (fija en el mapa)
        self.det = None
        self.t_det = -1e9
        self.pose_ = None           # (t, xc, yc, z, yaw) centro del cuerpo
        self.rp = None              # (t, roll, pitch) IMU del cuerpo
        self.plan_ = None           # (t, vx, vy, wz)
        self.meta_ = None           # (t, x, y, z)
        self.pedido_hasta = -1e9
        self.fin = (-1e9, None)     # (t, borde) de la ultima maniobra terminada
        self.inhibido_hasta = -1e9
        self.avisos = []
        self._reset_maniobra()

    def _reset_maniobra(self):
        self.t_trabado = None       # 09/11: (t, avance) desde cuando no avanza en reversa
        self.corr_rolido = 0.0      # 09/11: correccion del rumbo por el rolido bajando (rad)
        self.t_rolido = None
        self.v_extra = 0.0
        self.t0 = None
        self.z0 = None
        self.u0 = None
        self.en_escalera = False
        self.t_plano = None
        self.u_plano = None
        self.t_ok = None
        self.giro_dir = 0.0
        self.t_estado = None

    # ------------------------------------------------------------------ entradas
    def pose(self, t, x, y, z, yaw):
        """Pose del L1 (Point-LIO); se guarda el centro del cuerpo."""
        self.pose_ = (t, x - self.sensor_x * math.cos(yaw), y - self.sensor_x * math.sin(yaw), z, yaw)

    def inclinacion(self, t, roll, pitch):
        self.rp = (t, roll, pitch)

    def escalera(self, t, d):
        self.det = d
        self.t_det = t
        # 09/11: rumbos de las ultimas caidas vistas (el de una sola sale con +-20 grados: 40 cm de ancho)
        if d is not None and d.get("caida"):
            self.hist_yaw = [(tt, y) for tt, y in getattr(self, "hist_yaw", []) if t - tt < 3.0] + [(t, d["yaw"])]
        # durante el acercamiento la escalera se va viendo mejor: se afina (si es la misma)
        if self.estado in ("acercar", "alinear") and d is not None and self.esc is not None \
                and d["tipo"] == self.esc["tipo"] and self._misma(d, self.esc):
            k = 0.3
            self.esc["borde"] = [self.esc["borde"][i] + k * (d["borde"][i] - self.esc["borde"][i]) for i in (0, 1)]
            # 09/11 (escalera real 23:29): con CAIDAS el rumbo de cada vista es ruidoso y afinarlo lo arrastro de -175 a
            # 146 grados (30 grados torcido): bajo en diagonal hasta la pared. Con caidas el rumbo queda el del arranque
            # (la mediana de las ultimas vistas); solo se afina con escaleras de verdad (escalones vistos)
            if not d.get("caida") and not self.esc.get("caida"):
                self.esc["yaw"] = ang(self.esc["yaw"] + k * ang(d["yaw"] - self.esc["yaw"]))

    def plan(self, t, vx, vy, wz):
        self.plan_ = (t, vx, vy, wz)

    def meta(self, t, x, y, z):
        self.meta_ = (t, x, y, z)

    def meta_final(self, t, x, y, z):
        """09/11 tarde: la meta de RViz (/goal_point). En la escalera real la RUTA nunca cruzaba el borde (el A* ve la
        bajada como pared: 'la meta no se alcanza, voy lo mas cerca'), asi que el way_point quedaba de este lado y la
        maniobra no arrancaba. Si la meta final esta del otro lado de una bajada, tambien vale. None = sin meta."""
        self.meta_fin_ = None if x is None else (t, x, y, z)

    def pedir_bajar(self, t, segundos=15.0):
        self.pedido_hasta = t + segundos
        self.inhibido_hasta = -1e9
        self.avisos.append("escalera pedida: la bajo / subo en cuanto la vea (%.0f s)" % segundos)

    def veredicto(self, t, ident, veredicto, motivo=""):
        """25/11: lo que vio la camara inclinada ('real' | 'falsa' | 'no_se')."""
        if self.estado != "confirmar" or ident != self.n_confirmar:
            return
        if veredicto == "falsa":
            borde = list(self.esc["borde"]) if self.esc else None
            self.cancelar(t, "la CAMARA dice que NO es una bajada (%s): no bajo" % motivo, inhibir=30.0)
            self.fin = (t, borde)
            return
        if veredicto == "real":
            self.avisos.append("escalera: la CAMARA confirma la bajada (%s): giro 180 y bajo" % motivo)
        else:
            self.avisos.append("escalera: la camara no pudo confirmar (%s): bajo igual (lo dice el lidar)" % motivo)
        self._pasar(t, "girar")

    def cancelar(self, t, motivo="cancelado", inhibir=None):
        if self.estado != "libre":
            self.avisos.append("escalera: %s (estaba en '%s')" % (motivo, self.estado))
        self.estado = "libre"
        self.motivo = motivo
        self.esc = None
        self.pedido_hasta = -1e9
        self.inhibido_hasta = t + (self.bloqueo_s if inhibir is None else inhibir)
        self._reset_maniobra()

    def manual(self, t):
        """Alguien movio las palancas: manda la persona."""
        if self.estado != "libre":
            self.cancelar(t, "palancas: manda la persona")
        else:
            self.inhibido_hasta = t + 2.0

    # ------------------------------------------------------------------ geometria
    @staticmethod
    def _misma(a, b):
        return (math.hypot(a["borde"][0] - b["borde"][0], a["borde"][1] - b["borde"][1]) < 0.6
                and abs(ang(a["yaw"] - b["yaw"])) < math.radians(30))

    def _uv(self, e=None):
        """Centro del cuerpo en el marco de la escalera: u = a lo largo de 'yaw' desde el borde (u<0: antes
        del borde), v = lateral (izquierda de 'yaw')."""
        e = e or self.esc
        _, xc, yc, _, _ = self.pose_
        c, s = math.cos(e["yaw"]), math.sin(e["yaw"])
        dx, dy = xc - e["borde"][0], yc - e["borde"][1]
        return c * dx + s * dy, -s * dx + c * dy

    def _meta_del_otro_lado(self, t, d):
        if self.pose_ is None:
            return False
        if self._del_otro_lado(t, d, self.meta_, 10.0):
            return True
        # la meta final de RViz, solo para BAJADAS (las subidas siguen pidiendo otro piso: el sillon)
        return self.auto_bajadas and d["tipo"] == "bajada" and \
            self._del_otro_lado(t, d, self.meta_fin_, self.meta_fin_vale, lateral=3.0)

    def _del_otro_lado(self, t, d, meta, vale, lateral=1.5):
        if meta is None or t - meta[0] > vale:
            return False
        _, mx, my, mz = meta
        c, s = math.cos(d["yaw"]), math.sin(d["yaw"])
        du, dv = mx - d["borde"][0], my - d["borde"][1]
        u, v = c * du + s * dv, -s * du + c * dv
        lado = (not self.solo_otro_piso) or (self.auto_bajadas and d["tipo"] == "bajada")
        if lado and u > self.meta_mas_alla and abs(v) < d["ancho"] / 2 + lateral:
            return True
        z = self.pose_[3]
        if mz is not None and math.isfinite(mz):
            if d["tipo"] == "bajada" and mz < z - 0.35:
                return True
            if d["tipo"] == "subida" and mz > z + 0.35:
                return True
        return False

    def _girar_hacia(self, e_yaw):
        w = sat(self.k_yaw * e_yaw, self.wz_max)
        if abs(e_yaw) > self.tol_yaw and abs(w) < self.wz_min:
            w = math.copysign(self.wz_min, e_yaw)
        return w

    def _pasar(self, t, nuevo, texto=None):
        self.estado = nuevo
        self.t_estado = t
        self.t_ok = None
        if texto:
            self.avisos.append(texto)

    def _parar(self, t, motivo):
        self.estado = "parar"
        self.motivo = motivo
        self.t_estado = t
        self.avisos.append("PARO EN ESCALERA: %s. Queda quieto: palancas, meta nueva o 'go2v2 escalera-cancelar'" % motivo)
        return (0.0, 0.0, 0.0)

    # ------------------------------------------------------------------ control
    def paso(self, t):
        """Orden para el perro (vx, vy, wz) mientras dura una maniobra, o None (manda el planificador)."""
        if self.estado == "parar":
            return (0.0, 0.0, 0.0)
        if self.pose_ is None or t - self.pose_[0] > self.edad_max:
            if self.estado != "libre":
                return self._parar(t, "la pose del SLAM no llega")
            return None
        if self.estado == "libre":
            return self._disparar(t)
        # seguridad comun a todas las maniobras
        if self.rp is not None and t - self.rp[0] < 1.0:
            _, roll, pitch = self.rp
            if abs(roll) > self.roll_max:
                return self._parar(t, "inclinado de costado %.0f grados" % math.degrees(roll))
            if abs(pitch) > self.pitch_max:
                return self._parar(t, "cabeceo %.0f grados" % math.degrees(pitch))
        if self.t0 is not None and t - self.t0 > self.t_max:
            return self._parar(t, "la maniobra tardo mas de %.0f s" % self.t_max)
        if self.estado == "acercar":
            return self._acercar(t)
        if self.estado == "confirmar":
            # quieto mientras se inclina y mira; si la respuesta no llega, sigue como antes (manda el lidar)
            if t - self.t_estado > self.confirmar_max_s:
                self.avisos.append("escalera: la camara no contesto en %.0f s: bajo igual (lo dice el lidar)"
                                   % self.confirmar_max_s)
                self._pasar(t, "girar")
            return (0.0, 0.0, 0.0)
        if self.estado == "girar":
            return self._girar(t)
        if self.estado == "retroceder":
            return self._recorrer(t, bajando=True)
        if self.estado == "alinear":
            return self._alinear(t)
        if self.estado == "subir":
            return self._recorrer(t, bajando=False)
        return None

    def _disparar(self, t):
        d = self.det
        if d is None or t - self.t_det > 0.6 or t < self.inhibido_hasta:
            return None
        # 09/11 (Korhan: "para que mapee un solo piso, escaleras off"): explorando ('go2v2 explorar') nunca sube ni baja
        # solo; solo si se la piden ('go2v2 bajar-escalera')
        if getattr(self, "explorando", False) and t >= self.pedido_hasta:
            return None
        tf, bf = self.fin
        if bf is not None and t - tf < self.bloqueo_s and math.hypot(d["borde"][0] - bf[0], d["borde"][1] - bf[1]) < 1.5:
            return None
        if d["tipo"] == "bajada" and d["dist"] <= self.d_activa:
            pedido = t < self.pedido_hasta
            if pedido or self._meta_del_otro_lado(t, d):
                self.esc = dict(d)
                if d.get("caida"):
                    ys = [y for tt, y in getattr(self, "hist_yaw", []) if t - tt < 3.0 and abs(ang(y - d["yaw"])) < 0.8]
                    if len(ys) >= 3:
                        ref = d["yaw"]
                        self.esc["yaw"] = ang(ref + float(sorted(ang(y - ref) for y in ys)[len(ys) // 2]))
                self._reset_maniobra()
                self.t0 = t
                if d.get("caida"):
                    self._pasar(t, "acercar", "CAIDA a %.2f m (%s): me acerco, giro 180 y la bajo en reversa como una "
                                "escalera" % (d["dist"], ("~%.0f cm" % (100 * d["escalon"])) if d.get("fondo_visto")
                                              else "no veo el fondo"))
                else:
                    self._pasar(t, "acercar", "BAJADA a %.2f m (%d escalones de ~%.0f cm): me acerco, giro 180 y la "
                                "bajo en reversa" % (d["dist"], d["escalones"], 100 * d["escalon"]))
                return self._acercar(t)
        if d["tipo"] == "subida" and self.asistir_subida and d["dist"] <= self.d_activa_subida:
            p = self.plan_
            _, _, _, _, yaw = self.pose_
            otro_piso = (not self.solo_otro_piso) or t < self.pedido_hasta or self._meta_del_otro_lado(t, d)
            if otro_piso and p is not None and t - p[0] < 0.5 and p[1] > 0.05 and \
                    abs(ang(d["yaw"] - yaw)) < math.radians(60):
                self.esc = dict(d)
                self._reset_maniobra()
                self.t0 = t
                self._pasar(t, "alinear", "SUBIDA a %.2f m: me alineo y la subo de frente" % d["dist"])
                return self._alinear(t)
        return None

    def _acercar(self, t):
        u, v = self._uv()
        _, _, _, _, yaw = self.pose_
        e = ang(self.esc["yaw"] - yaw)
        if t - self.t_estado > 25.0:
            return self._parar(t, "no logro acomodarme frente a la bajada")
        u_obj = -self.d_giro
        if abs(e) > math.radians(15):
            return (0.0, 0.0, self._girar_hacia(e))
        vx = sat(self.k_pos * (u_obj - u), self.v_acercar)
        vy = sat(-self.k_lat * v, self.vy_max)
        listo = abs(u - u_obj) < self.tol_pos and abs(v) < 0.12 and abs(e) < self.tol_yaw
        if listo:
            self.t_ok = self.t_ok or t
            if t - self.t_ok >= 0.3:
                self.giro_dir = 1.0 if v <= 0 else -1.0      # gira hacia el lado con mas espacio (el centro)
                if self.confirmar:
                    self.n_confirmar += 1
                    _, _, _, z, _ = self.pose_
                    self.pedido_confirmar = {"id": self.n_confirmar, "borde": list(self.esc["borde"]),
                                             "yaw": self.esc["yaw"], "z_l1": z}
                    self._pasar(t, "confirmar", "frente a la bajada (borde a %.2f m del centro del cuerpo): me inclino y "
                                "la miro con la camara antes de bajar" % -u)
                    return (0.0, 0.0, 0.0)
                self._pasar(t, "girar", "frente a la bajada (borde a %.2f m del centro del cuerpo): giro 180" % -u)
                return (0.0, 0.0, 0.0)
        else:
            self.t_ok = None
        return (vx, vy, self._girar_hacia(e))

    def _girar(self, t):
        _, _, _, _, yaw = self.pose_
        obj = self.esc["yaw"] + math.pi
        if self.giro_dir > 0:
            falta = (obj - yaw) % (2 * math.pi)          # en (0, 2pi): cuanto falta girando a la izquierda
            if falta > 2 * math.pi - self.tol_yaw:
                falta -= 2 * math.pi
        else:
            falta = -((yaw - obj) % (2 * math.pi))
            if falta < -(2 * math.pi - self.tol_yaw):
                falta += 2 * math.pi
        if t - self.t_estado > 20.0:
            return self._parar(t, "el giro de 180 no termina")
        if abs(falta) < self.tol_yaw:
            self.t_ok = self.t_ok or t
            if t - self.t_ok >= 0.3:
                u, _ = self._uv()
                self.z0 = self.pose_[3]
                self.u0 = u
                self._pasar(t, "retroceder", "de espaldas a la bajada: bajo en reversa a %.2f m/s" % self.v_baja)
                return (0.0, 0.0, 0.0)
            return (0.0, 0.0, self._girar_hacia(ang(obj - yaw)))
        self.t_ok = None
        w = sat(self.k_yaw * falta, self.wz_max)
        if abs(w) < self.wz_min:
            w = math.copysign(self.wz_min, falta)
        return (0.0, 0.0, w)

    def _alinear(self, t):
        _, _, _, _, yaw = self.pose_
        e = ang(self.esc["yaw"] - yaw)
        p = self.plan_
        if p is None or t - p[0] > 1.0:
            self.cancelar(t, "el planificador ya no va para la subida", inhibir=3.0)
            return None
        if t - self.t_estado > 10.0:
            self.cancelar(t, "no logro alinearme con la subida", inhibir=5.0)
            return None
        if abs(e) < math.radians(8):
            self.z0 = self.pose_[3]
            self.u0, _ = self._uv()
            self._pasar(t, "subir", "alineado: subo de frente a %.2f m/s" % self.v_sube)
            return self._recorrer(t, bajando=False)
        return (0.0, 0.0, self._girar_hacia(e))

    def _recorrer(self, t, bajando):
        """Baja en reversa (bajando) o sube de frente, recto y centrado, hasta quedar horizontal del otro lado."""
        u, v = self._uv()
        tt, _, _, z, yaw = self.pose_
        obj = self.esc["yaw"] + (math.pi if bajando else 0.0)
        e = ang(obj - yaw)
        avance = u - self.u0                               # cuanto avanzo en el sentido de la escalera
        dz = (self.z0 - z) if bajando else (z - self.z0)   # cuanto bajo / subio
        pitch = self.rp[2] if (self.rp is not None and t - self.rp[0] < 1.0) else None
        inclinado = (pitch is not None and abs(pitch) > self.p_esc) or dz > 0.6 * self.esc["escalon"]
        if inclinado:
            self.en_escalera = True
        if avance > self.recorrido_max:
            return self._parar(t, "recorri %.1f m y no termino la escalera" % avance)
        if not self.en_escalera and avance > self.sin_escalera_m:
            if bajando:
                return self._parar(t, "retrocedi %.1f m y no encontre los escalones" % avance)
            self.cancelar(t, "avance %.1f m y no hay escalon: sigue el planificador" % avance, inhibir=5.0)
            return None
        if dz < -0.25:
            return self._parar(t, "voy para el lado equivocado (%.2f m)" % dz)
        if self.en_escalera:
            plano = pitch is not None and abs(pitch) < self.p_plano
            if plano:
                if self.t_plano is None:
                    self.t_plano, self.u_plano = t, u
                if t - self.t_plano >= self.plano_s and (u - self.u_plano) >= self.extra_m and dz > 0.1:
                    self.avisos.append("escalera %s: %.2f m de desnivel, %.1f m recorridos. Sigue el planificador"
                                       % ("bajada" if bajando else "subida", dz, avance))
                    self.fin = (t, list(self.esc["borde"]))
                    self.estado = "libre"
                    self.motivo = "termino"
                    self.esc = None
                    self.inhibido_hasta = t + 2.0
                    self._reset_maniobra()
                    return (0.0, 0.0, 0.0)
            else:
                self.t_plano = None
        lado = self.k_lat * v                              # v > 0: estoy a la izquierda del eje de la escalera
        # 09/11: REUBICARSE BAJANDO. En reversa el L1 mira para arriba y no ve los escalones: si baja torcido, la pata
        # trasera de un lado pisa antes y el cuerpo se LADEA. De espaldas a la bajada, con el rumbo girado +d (a la
        # izquierda) la esquina trasera IZQUIERDA llega antes al escalon -> lado izquierdo abajo = rolido negativo
        # (x adelante, y izquierda, z arriba) -> hay que girar a la derecha (wz < 0). Se corrige el rumbo OBJETIVO de a
        # poco con el rolido (k_rolido por s, tope 35 grados) mientras esta en la escalera
        if bajando and self.en_escalera and self.rp is not None and t - self.rp[0] < 0.5:
            roll = self.rp[1]
            if abs(roll) > math.radians(3.0):
                dt = 0.0 if self.t_rolido is None else min(t - self.t_rolido, 0.2)
                self.corr_rolido = max(-math.radians(35), min(math.radians(35),
                                                              self.corr_rolido + self.k_rolido * roll * dt))
            self.t_rolido = t
            e = ang(obj + self.corr_rolido - yaw)
        if bajando:
            # 09/11 (escalera real, 23:09): 30 s en 'retroceder' sin moverse (la cola a ~15 cm del borde): el Go2 por
            # debajo de ~0.2 m/s pisa en el sitio. Si en 2.5 s no retrocede 4 cm: +0.05 m/s (hasta v_baja + 0.15);
            # si en 12 s no avanza nada: para y avisa
            if self.t_trabado is None or avance > self.t_trabado[1] + 0.04:
                self.t_trabado = (t, avance)
            elif t - self.t_trabado[0] > 12.0:
                return self._parar(t, "no retrocedo (pisa en el sitio con %.2f m/s): no puedo bajar esta caida"
                                   % (self.v_baja + self.v_extra))
            elif t - self.t_trabado[0] > 2.5 * (1 + round(self.v_extra / 0.05)) and self.v_extra < 0.15 - 1e-9:
                self.v_extra += 0.05
                self.avisos.append("escalera: no retrocedo, subo a %.2f m/s" % (self.v_baja + self.v_extra))
            vx, vy = -(self.v_baja + self.v_extra), sat(lado, self.vy_max)  # de espaldas: mi izquierda es la derecha
        else:
            vx, vy = self.v_sube, sat(-lado, self.vy_max)
        return (vx, vy, sat(self.k_yaw * e, 0.5))

    def resumen(self, t):
        d = {"estado": self.estado, "motivo": self.motivo}
        if self.esc is not None and self.pose_ is not None:
            u, v = self._uv()
            d.update({"tipo": self.esc["tipo"], "borde": self.esc["borde"], "yaw": round(self.esc["yaw"], 3),
                      "u": round(u, 2), "v": round(v, 2), "en_escalera": self.en_escalera})
            if self.z0 is not None:
                d["dz"] = round(self.pose_[3] - self.z0, 3)
            if self.rp is not None:
                d["rolido"] = round(math.degrees(self.rp[1]), 1)
                d["cabeceo"] = round(math.degrees(self.rp[2]), 1)
            d["corr_rumbo"] = round(math.degrees(self.corr_rolido), 1)
        if self.det is not None and t - self.t_det < 1.0:
            d["vista"] = {k: self.det[k] for k in ("tipo", "dist", "escalones", "escalon")}
        return d
