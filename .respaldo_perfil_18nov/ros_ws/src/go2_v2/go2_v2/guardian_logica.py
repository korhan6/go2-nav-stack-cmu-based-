"""Logica del guardian (sin ROS: se prueba sola, v2/pruebas/prueba_guardian.py).

El guardian es el UNICO que le habla al perro (/api/sport/request). Todo lo demas (el planificador
local de CMU, el control PS4, 'go2v2 ...') pasa por aca:

  /cmd_vel (TwistStamped, pathFollower de CMU, ~100 Hz)
      -> recorte a los limites
      -> Move {"x","y","z"} a 50 Hz mientras la orden este fresca
      -> si la orden deja de llegar (nodo caido, red, lo que sea) por mas de 'vigencia' s:
         StopMove YA (el perro NO sigue caminando con la ultima orden)
  Estados que cortan todo: ACOSTADO (echado: un Move lo levantaria), BLOQUEADO (de pie trabado),
  PAUSA (freno de emergencia con CIRCULO), y mientras se para / se echa (secuencia de postura).
  Ademas para si la ODOMETRIA (Point-LIO) o el MAPA DE TERRENO dejan de llegar: el pathFollower de
  CMU sigue publicando la ultima velocidad aunque Point-LIO se caiga (caminaria a ciegas). En modo
  MANUAL (R2 sostenido) esas dos revisiones no aplican: es la salida de emergencia de CMU.

Botones del PS4 que YA usa CMU (no tocar): L1 = borrar el grafo de rutas (FAR), R1 = borrar el mapa
de terreno, L2 = modo autonomo, R2 = modo manual. Por eso las combinaciones van con SHARE.

Cada paso devuelve la lista de pedidos (api_id, parametros|None) a mandar.
"""
import math

import numpy as np

API_DAMP = 1001
API_BALANCESTAND = 1002
API_STOPMOVE = 1003
API_STANDUP = 1004              # "lock stand": de pie con las juntas trabadas
API_STANDDOWN = 1005            # echarse
API_RECOVERYSTAND = 1006
API_MOVE = 1008
API_FREEWALK = 2045             # firmware >= 1.1.7: marcha agil (la usaba la v1 al levantarse)
# 01/11 tarde: marcha de ESCALERAS (Unitree WalkStair, {"data": true}; la misma de tu app unitree-uicustom, 'Walk Stair').
# El perro la confirma en /lf/sportmodestate con error_code 2010 (ver guardian.revisar_marcha)
API_WALKSTAIR = 1049
MODO_ESCALERA = 2010
# 01/11 tarde (2): sentarse y pararse de sentado (el puesto de la escalera, go2_aruco)
API_SIT = 1009
API_RISESIT = 1010

# control PS4 (driver hid-playstation de Linux, 13 botones)
BOTON = {"cruz": 0, "circulo": 1, "triangulo": 2, "cuadrado": 3, "l1": 4, "r1": 5,
         "l2": 6, "r2": 7, "share": 8, "options": 9, "ps": 10}
EJE_R2 = 5                      # gatillo R2: < -0.1 = sostenido (modo manual de CMU)


def renacio_prev(x, y, x0, y0):
    """Point-LIO / FAST-LIO que renace publica (0, 0)."""
    return abs(x) < 1e-3 and abs(y) < 1e-3 and math.hypot(x0, y0) > 0.3


def recortar(v, lim):
    return max(-lim, min(lim, v))


class Guardian(object):
    def __init__(self, vx_max=1.0, vy_max=0.6, wz_max=1.5, vigencia=0.25, periodo=0.02,
                 freewalk=True, zona_muerta=0.01, v_min_caminar=0.0, odom_max=0.6, terreno_max=1.5,
                 lidar_max=0.0, giro_max=0.0, salto_vel=0.0, salto_giro=0.0, vueltas_rad=0.0,
                 vueltas_s=8.0, sensor_x=0.3, coherencia_m=0.0, suavizado=None, llegada=None, freno=None,
                 angosto_lento=True, holgura_lenta=0.06, holgura_rapida=0.25, v_lenta=0.22,
                 slam_tol_m=0.25, slam_tol_grados=8.0, path_max=0.0, giro_ventana=3.0, giro_frac=0.3,
                 giro_cmd_min=1.0, giro_reintento=5.0, deriva_m=0.0, deriva_grados=3.0, deriva_s=2.0,
                 omni=None):
        self.vx_max, self.vy_max, self.wz_max = vx_max, vy_max, wz_max
        self.vigencia = vigencia
        self.periodo = periodo
        self.freewalk = freewalk
        self.zona_muerta = zona_muerta
        # el Go2 casi no avanza por debajo de ~0.2 m/s (pisa en el sitio). 0 = no tocar la orden
        self.v_min_caminar = v_min_caminar
        self.odom_max = odom_max            # s: edad maxima de la odometria con la que se calculo la orden
        self.terreno_max = terreno_max      # s: sin mapa de terreno nuevo -> la evasion no ve nada
        # s: sin nube nueva del lidar (/registered_scan) -> Point-LIO sigue publicando pose SOLO con la
        # IMU y se va corriendo por el mapa; el perro caminaria a ciegas. 0 = no revisar
        self.lidar_max = lidar_max
        # s girando en el sitio sin avanzar (fuera del modo manual) -> quieto. 30/10: era 6 s y paraba giros
        # BUENOS (cerca de la meta el giro va a 0.5 rad/s: 180 grados tardan 6+ s) y despues no se soltaba nunca:
        # el planificador seguia pidiendo girar y una meta nueva no lo reiniciaba. Ahora es solo un tope grande
        # (guardian.yaml: 30 s); lo que importa es si GIRA (abajo). 0 = no revisar
        self.giro_max = giro_max
        self.t_giro = None
        # 30/10: MANDA GIRAR Y NO GIRA: en 'giro_ventana' s girando en el sitio se mando al menos 'giro_cmd_min' rad
        # y el SLAM vio menos de 'giro_frac' de eso -> trabado (o el SLAM no ve el giro): quieto 'giro_reintento' s
        # y prueba otra vez (antes: quieto para siempre)
        self.giro_ventana, self.giro_frac = giro_ventana, giro_frac
        self.giro_cmd_min, self.giro_reintento = giro_cmd_min, giro_reintento
        self.giro_env = []              # [(t, wz mandado)] girando en el sitio
        self.giro_poses = []            # [(t, yaw)] del SLAM mientras gira
        self.no_gira = None
        self.t_no_gira = -1e9
        # 30/10: DERIVA con el perro QUIETO: las patas dicen que esta quieto (/go2/quieto) y el SLAM igual se mueve
        # mas de 'deriva_m' m o 'deriva_grados' en 'deriva_s' s -> no camina solo hasta que la pose quede firme 3 s.
        # Era lo que se veia despues del empujon (el mapa corriendose en RViz) sin que nada lo frenara. 0 = no revisar
        self.deriva_m, self.deriva_grados, self.deriva_s = deriva_m, deriva_grados, deriva_s
        self.quieto_patas = False
        self.t_quieto_patas = -1e9
        self.poses_quieto = []
        self.deriva = None
        self.t_deriva_firme = None
        # 30/10 noche: LOCALIZACION en mapa guardado (go2_ubicar, /go2/ubicar_estado): si el perro no sabe donde esta
        # (buscando, dudoso, perdido) no camina solo. Solo cuenta si go2_ubicar publica (con 'lanzar mapa:=ultimo')
        self.ubicacion = None           # (t, modo, motivo)
        # salto del SLAM: si la pose de Point-LIO se mueve mas rapido de lo que el perro puede caminar
        # (salto_vel m/s) o girar (salto_giro rad/s), el SLAM perdio el rastro y "se teletransporto": el
        # mapa queda doble y todo lo que planifique esta mal. Queda frenado hasta relanzar. 0 = no revisar
        self.salto_vel = salto_vel
        self.salto_giro = salto_giro
        self.salto = None
        self.pose_prev = None
        # 31/10: ODOMETRO DE LAS PATAS (/go2/vel_patas): [(t, metros acumulados, radianes acumulados)], para saber cuanto
        # camino el perro de verdad durante un hueco sin pose
        self.odo = []
        self.reset_pedido = False        # 31/10: SHARE + L1 / servicio: reinicio completo del SLAM (lo hace guardian.py)
        # acostado (o caido) el L1 queda a centimetros del piso mirando al suelo: Point-LIO se pierde
        # (26/10: mapa doble y nube "explotada" con el perro acostado). Despues de acostarse o caerse no
        # camina en modo autonomo hasta reiniciar el SLAM ('go2v2 slam-reset', parado y quieto)
        self.slam_dudoso = False
        # 30/10: al pararse se REVISA el SLAM, sin reiniciarlo. Echado el perro no se mueve: la pose de Point-LIO
        # al pararse tiene que ser la de antes de echarse (+- lo que se corre el L1 al bajar y subir el cuerpo).
        # Si coincide, sigue con el MISMO mapa. Si no, quieto hasta 'go2v2 slam-reset' (el reset COMPLETO).
        # (29/10 habia un auto-reset que solo mataba Point-LIO: su mapa nuevo nacia con otro origen y rumbo,
        # pero el terreno, la grilla de A*, la meta y RViz seguian en el viejo -> mapa doble, la meta en otro
        # lugar fisico y paredes reales borradas como 'fantasmas'. Nunca reiniciar Point-LIO solo.)
        self.pose_ult = None             # (t, x, y, yaw): ultima pose de Point-LIO
        self.pose_al_echarse = None      # la pose cuando se echo / antes de recuperarse
        self.revisar_slam_desde = None   # t: recien cuando termino de pararse (y Point-LIO se asento)
        self.slam_tol_m = slam_tol_m
        self.slam_tol_grados = slam_tol_grados
        self.slam_corrido = None         # texto: cuanto se corrio (si no paso la revision)
        # 30/10: el pathFollower de CMU sigue el ULTIMO /path hasta el final si no llega otro (no tiene timeout).
        # Si el planificador local publicaba (~10 Hz) y deja de hacerlo mas de 'path_max' s (se cayo o se colgo),
        # el perro iria a ciegas: quieto. 0 = no revisar. Solo cuenta si hubo /path en los ultimos 10 s.
        self.path_max = path_max
        self.t_path = None
        # da vueltas sin avanzar: en 'vueltas_s' s giro mas de 'vueltas_rad' (sumando a un lado y al otro)
        # y el cuerpo no se alejo mas de 0.5 m -> quieto hasta una orden nueva (meta, teclado, PS4).
        # 26/10: se quedo 30 s girando +60/-60 grados/s frente a la puerta. 0 = no revisar
        self.vueltas_rad = vueltas_rad
        self.vueltas_s = vueltas_s
        self.sensor_x = sensor_x
        self.hist = []
        self.vueltas = None
        # coherencia SLAM vs perro (ver _coherencia): si girando en el sitio el centro de giro no queda al
        # menos 'coherencia_m' m detras del lidar (mediana de 15 giros), el SLAM esta corrido -> quieto
        # hasta slam-reset. 0 = no revisar
        self.coherencia_m = coherencia_m
        # SUAVIZADO de las ordenes (26/10: giraba brusco y los motores cambiaban de sentido de golpe, "tras
        # tras"): cada eje sube/baja con aceleracion limitada (m/s^2, rad/s^2), frenar es mas rapido que
        # arrancar, un cambio de sentido pasa por cero de a poco, y el giro ademas va por un filtro pasa-bajos
        # (tau s) que se come el temblor de la orden de giro. Las paradas de SEGURIDAD siguen instantaneas.
        # None = sin suavizado. dict: acc_lin, dec_lin, acc_lat, dec_lat, acc_giro, dec_giro, tau_giro
        self.suavizado = suavizado
        self.suave = (0.0, 0.0, 0.0)
        # FRENO DE CERCANIA (26/10: a veces se iba de frente contra una persona): ultima red de seguridad,
        # aparte del planificador. Con los obstaculos del mapa de terreno en el marco del cuerpo: si hay algo
        # a menos de 'margen' (+ 'margen_v' x velocidad) de la nariz, no avanza; lo mismo atras y a los
        # costados (de lado). Girar y alejarse si se puede. No aplica en manual (R2 / PS4 sin evasion).
        # None = sin freno. dict: largo, ancho (cuerpo), margen, margen_v
        self.freno = freno
        self.obs_cuerpo = None
        self.t_obs = -1e9
        self.freno_activo = None
        # ANGOSTO (planlocal publica /go2/holgura): en pasillos estrechos baja la velocidad para
        # no rozar las paredes. holgura <= holgura_lenta -> v_lenta; rampa lineal hasta holgura_rapida
        self.angosto_lento = angosto_lento
        self.holgura_lenta = holgura_lenta
        self.holgura_rapida = holgura_rapida
        self.v_lenta = v_lenta
        self.holgura = None  # ultimo valor recibido de /go2/holgura
        self.t_holgura = None
        # LLEGADA (26/10: navegaba bien pero al llegar daba circulos, giraba a un lado y al otro y la pose se
        # corria en RViz): cerca de la meta la direccion al punto cambia con cada cm, el seguidor de CMU
        # manda ordenes chiquitas a un lado y al otro y el perro pisa en el sitio. Desde 'frenar_desde' m
        # baja el tope de velocidad y giro en rampa hasta 'v_llegada' / 'giro_llegada' a 'd_llegada' m, y
        # cuando go2_metas dice que llego se queda QUIETO (rampa a cero) hasta otra meta o las palancas.
        # None = sin esto. dict: frenar_desde, d_llegada, v_lejos, v_llegada, giro_llegada
        self.llegada = llegada
        self.meta_dist = None
        self.meta_llego = False
        self.t_meta = -1e9
        self.t_palanca = -1e9           # ultima vez que alguien movio las palancas (PS4 / teclado)
        self.en_meta_avisado = False
        self.envios = []            # [(t, vx, vy, wz enviados)]
        self.poses = []             # [(t, x, y, yaw)]
        self.centros = []           # distancia lidar -> centro de giro, una por giro en el sitio
        self.incoherente = None
        self.edad_odom = None
        self.t_terreno = None
        self.t_lidar = None
        self.manual = False                 # R2 sostenido: modo manual de CMU (sin evasion)
        self.quieto_hasta = -1e9            # durante una secuencia de postura no se camina
        self.motivo_parada = None           # por que esta parado (odometria / terreno), para avisar una vez
        self.cmd = (0.0, 0.0, 0.0)
        self.t_cmd = -1e9
        # ESCALERA (go2_escaleras, 27/10): mientras dura una maniobra (subir de frente / bajar en reversa) su
        # orden reemplaza a la del planificador. Siguen los chequeos de datos (odometria, lidar, terreno,
        # salto del SLAM) y el freno de cercania (sin contar la bajada ni los escalones); no aplican la llegada
        # ni el "gira sin avanzar" (el giro de 180).
        # Las palancas (manual) mandan siempre.
        self.cmd_esc = None
        self.t_cmd_esc = -1e9
        # 01/11 tarde: DOCKING (go2_aruco, /go2/cmd_acople): como la escalera reemplaza al planificador mientras llegue,
        # pero con todo lo de seguridad (datos al dia, freno de cercania); las palancas lo cortan
        self.cmd_aco = None
        self.t_cmd_aco = -1e9
        # 01/11 tarde: MARCHA ('normal' = FreeWalk, 'escalera' = WalkStair): CUADRADO, /go2/marcha (go2_aruco: codigo 1),
        # servicios /go2/marcha_escalera y /go2/marcha_normal
        self.marcha = "normal"
        self.marcha_por = None
        self.t_marcha = -1e9
        self.edad_odom_esc = None
        # 01/11: OMNI. go2_planlocal publica el RUMBO (/go2/rumbo: hacia donde sigue la ruta, ya revisado que el giro cabe; NaN
        # en pasillos / puertas). Navegando hacia una meta y con rumbo, la orden es la del pathFollower OMNI (/go2/cmd_vel_omni:
        # el mismo de CMU con dirDiffThre 1.4, solo traslada hacia el camino) y el giro sale de ACA (proporcional al error de
        # rumbo): esquiva de costado / en diagonal sin frenar ni girar. Si no (pasillo, sin rumbo nuevo, el control, la
        # escalera, sin meta): la orden del pathFollower de siempre (/cmd_vel), como antes.
        # None = apagado. dict: k (rad/s por rad), giro_max (rad/s), vigencia (s)
        self.omni = omni
        self.cmd_omni = None
        self.t_cmd_omni = -1e9
        self.omni_usado = False
        self.rumbo_obj = None
        self.t_rumbo = -1e9
        self.yaw_act = None
        self.t_yaw = -1e9
        self.acostado = False
        self.sentado = False             # 01/11 tarde (2): como acostado (no camina hasta 'levantar')
        self.bloqueado = False
        self.pausa = False
        self.moviendo = False          # la ultima orden mandada fue un Move distinto de cero
        self.t_stop = -1e9
        self.stops_pendientes = 0
        self.agenda = []                # [(t, api, parametros)]: secuencias (levantar, acostar...)
        self.botones_prev = []
        self.avisos = []                # textos para el log
        self.n_move = 0
        self.n_stop = 0
        self.n_vencidas = 0

    # ------------------------------------------------------------------ entradas
    def set_holgura(self, valor, t=None):
        """Recibe la holgura minima del planlocal (/go2/holgura)."""
        self.holgura = float(valor)
        self.t_holgura = t

    def orden(self, t, vx, vy, wz, edad_odom=None):
        """edad_odom: s desde que se midio la odometria con la que el planificador calculo esta
        orden (el pathFollower sella /cmd_vel con la hora de la odometria)."""
        self.cmd = (vx, vy, wz)
        self.t_cmd = t
        self.edad_odom = edad_odom
        girando = abs(wz) > 0.3 and (vx * vx + vy * vy) ** 0.5 < 0.05 and not self.manual
        if not girando:
            self.t_giro = None
            self.giro_env = []
        elif self.t_giro is None:
            self.t_giro = t

    def rumbo(self, t, yaw):
        """/go2/rumbo de go2_planlocal (mapa, rad). NaN / None = no hay (el planificador local para)."""
        if yaw is None or yaw != yaw:
            self.rumbo_obj = None
            return
        self.rumbo_obj = float(yaw)
        self.t_rumbo = t

    def orden_omni(self, t, vx, vy, wz):
        """/go2/cmd_vel_omni: la orden del pathFollower omni (solo se usa su traslacion, ver _omni_activo)."""
        self.cmd_omni = (vx, vy, wz)
        self.t_cmd_omni = t

    def _omni_activo(self, t):
        """Navegando hacia una meta, con rumbo nuevo de go2_planlocal y orden nueva del pathFollower omni, sin el control."""
        o = self.omni
        if o is None or self.rumbo_obj is None or self.cmd_omni is None or self.manual or self.yaw_act is None:
            return False
        if t - self.t_rumbo > o["vigencia"] or t - self.t_cmd_omni > self.vigencia or t - self.t_yaw > 0.5:
            return False
        if t - self.t_palanca < 1.0:
            return False
        return self.meta_dist is not None and not self.meta_llego and t - self.t_meta <= 1.0

    def _giro_rumbo(self):
        o = self.omni
        err = math.atan2(math.sin(self.rumbo_obj - self.yaw_act), math.cos(self.rumbo_obj - self.yaw_act))
        return recortar(o["k"] * err, o["giro_max"])

    def orden_escalera(self, t, vx, vy, wz, edad_odom=None):
        """Orden de go2_escaleras (vale 'vigencia' s, como la del planificador)."""
        self.cmd_esc = (vx, vy, wz)
        self.t_cmd_esc = t
        self.edad_odom_esc = edad_odom

    def escalera_activa(self, t):
        return self.cmd_esc is not None and t - self.t_cmd_esc <= self.vigencia and not self.manual

    def orden_acople(self, t, vx, vy, wz):
        """Orden de go2_aruco (el tramo final del docking; vale 'vigencia' s)."""
        self.cmd_aco = (vx, vy, wz)
        self.t_cmd_aco = t

    def acople_activo(self, t):
        return (self.cmd_aco is not None and t - self.t_cmd_aco <= self.vigencia and not self.manual
                and t - self.t_palanca >= 1.0)

    # ------------------------------------------------------------------ marcha (01/11 tarde)
    def _api_marcha(self):
        return (API_WALKSTAIR, {"data": True}) if self.marcha == "escalera" else (API_FREEWALK, {"data": True})

    def poner_marcha(self, t, cual, por=""):
        """cual: 'escalera', 'normal' o 'alternar'. Para (StopMove), cambia y espera 1 s quieto. Acostado o bloqueado: se
        guarda y se pone al levantarse."""
        if cual == "alternar":
            cual = "normal" if self.marcha == "escalera" else "escalera"
        if cual not in ("escalera", "normal"):
            self.avisos.append("MARCHA: no conozco '%s' (escalera / normal)" % cual)
            return []
        if cual == self.marcha:
            return []
        self.marcha, self.marcha_por, self.t_marcha = cual, por or None, t
        txt = "MARCHA: %s%s" % ("ESCALERAS (WalkStair)" if cual == "escalera" else "normal (FreeWalk)",
                               " - " + por if por else "")
        if self.acostado or self.bloqueado:
            self.avisos.append(txt + " (se pone al levantarse / desbloquear)")
            return []
        self.avisos.append(txt)
        out = self._cortar(t)
        self.agenda.append((t + 0.3, ) + self._api_marcha())
        self.agenda.sort(key=lambda e: e[0])
        self.quieto_hasta = max(self.quieto_hasta, t + 1.0)
        return out

    def _marcha_al_pararse(self, t):
        """Despues de levantarse / recuperarse / desbloquearse (que vuelven a FreeWalk): la de escaleras otra vez."""
        if self.marcha == "escalera":
            self.agenda.append((t, API_WALKSTAIR, {"data": True}))
            self.agenda.sort(key=lambda e: e[0])
            self.quieto_hasta = max(self.quieto_hasta, t + 0.5)

    def quieto(self, t, valor):
        """/go2/quieto (go2_patas): las patas dicen que el perro esta quieto."""
        self.quieto_patas = bool(valor)
        self.t_quieto_patas = t

    def patas_vel(self, t, vx, vy, wz):
        """/go2/vel_patas (go2_patas, ~50 Hz): velocidad del cuerpo segun las patas de Unitree."""
        if self.odo and t - self.odo[-1][0] < 0.5:
            t0, m0, r0 = self.odo[-1]
            dt = max(0.0, t - t0)
            self.odo.append((t, m0 + math.hypot(vx, vy) * dt, r0 + abs(wz) * dt))
        else:
            m0, r0 = (self.odo[-1][1], self.odo[-1][2]) if self.odo else (0.0, 0.0)
            self.odo.append((t, m0, r0))
        if len(self.odo) > 1200:                      # ~20 s a 50 Hz
            self.odo = self.odo[-600:]

    def _odometro_patas(self, t0, t1):
        """(metros, radianes) que caminaron/giraron las patas entre t0 y t1, o None si no hay datos de ese rato."""
        if len(self.odo) < 2 or self.odo[0][0] > t0 + 0.2 or self.odo[-1][0] < t1 - 0.3:
            return None
        a = b = None
        for e in self.odo:
            if a is None and e[0] >= t0:
                a = e
            if e[0] <= t1:
                b = e
        if a is None or b is None:
            return None
        return max(0.0, b[1] - a[1]), max(0.0, b[2] - a[2])

    def terreno(self, t):
        self.t_terreno = t

    def lidar(self, t):
        self.t_lidar = t

    def path(self, t):
        """Llego un /path del planificador local."""
        self.t_path = t

    def slam_reiniciado(self, t):
        """Point-LIO arranco de nuevo: se olvidan el salto, la pose anterior y la duda."""
        self.salto = None
        self.pose_prev = None
        self.slam_dudoso = False
        self.pose_al_echarse = None
        self.revisar_slam_desde = None
        self.slam_corrido = None
        self.orden_usuario()
        self.avisos.append("SLAM reiniciado: el mapa empieza de cero aca (los puntos guardados ya no valen)")
        return []

    def reubicado(self, t, texto=""):
        """30/10 noche: FAST-LIO puso la pose contra el MAPA GUARDADO (go2_ubicar o RViz): el salto es a proposito y la pose
        nueva es la buena. Se olvidan el salto, la deriva y las ventanas de pose (si no, el salto se veria como 'el SLAM
        salto' o 'deriva')."""
        self.salto = None
        self.pose_prev = None
        self.deriva = None
        self.t_deriva_firme = None
        self.poses_quieto = []
        self.giro_poses = []
        self.giro_env = []
        self.hist = []
        self.poses = []
        self.envios = []
        self.centros = []
        self.slam_corrido = None
        if self.slam_dudoso:
            self.pose_al_echarse = None
            self.slam_dudoso = False
            self.revisar_slam_desde = None
        self.avisos.append("REUBICADO en el mapa guardado %s" % texto)

    def ubicar_estado(self, t, modo, motivo=""):
        """/go2/ubicar_estado de go2_ubicar (1 Hz)."""
        self.ubicacion = (t, str(modo), str(motivo or ""))

    def _no_ubicado(self, t):
        if self.ubicacion is None or t - self.ubicacion[0] > 3.0:
            return None
        _, modo, motivo = self.ubicacion
        if modo == "ubicado":
            return None
        return ("no se DONDE esta en el mapa guardado (go2_ubicar: %s%s). Marcalo en RViz con '2D Pose Estimate' o "
                "'go2v2 ubicar'" % (modo, (": " + motivo) if motivo else ""))

    def pose(self, t, x, y, yaw):
        """Pose de Point-LIO (llamar ~10 Hz). Detecta saltos del SLAM."""
        self.yaw_act, self.t_yaw = float(yaw), t          # 01/11: para el giro omni (_giro_omni)
        if self.pose_prev is not None and self.salto is None:
            t0, x0, y0, yaw0 = self.pose_prev
            dt = t - t0
            if dt >= 0.05:
                d = math.hypot(x - x0, y - y0)
                dyaw = abs(math.atan2(math.sin(yaw - yaw0), math.cos(yaw - yaw0)))
                rapido = (self.salto_vel > 0 and d > 0.3 and d / dt > self.salto_vel) or \
                         (self.salto_giro > 0 and dyaw > 0.5 and dyaw / dt > self.salto_giro)
                # 30/10: con un HUECO sin pose (Point-LIO reiniciado o colgado) el salto se reparte en ese tiempo y
                # la cuenta de velocidad no lo ve. Sin pose el guardian para al perro en 'odom_max' s: mas de
                # 0.6 m o 40 grados a traves de un hueco es un salto. Y Point-LIO que renace vuelve a (0, 0).
                hueco = dt > 0.5 and self.salto_vel > 0 and (d > 0.6 or dyaw > 0.7)
                # 31/10: a traves de un HUECO el perro puede haber caminado de verdad (se corto la nube 3 s
                # caminando a 0.8 m/s = 2.4 m). Si las patas dicen cuanto camino y giro en ese tiempo (/go2/vel_patas),
                # solo es salto lo que no se explica con eso (antes: 4.84 m en 5.6 s manejando con el control = 'salto'
                # y el perro no caminaba solo nunca mas hasta un slam-reset)
                if hueco and not renacio_prev(x, y, x0, y0):
                    od = self._odometro_patas(t0, t)
                    if od is not None:
                        d_pat, g_pat = od
                        hueco = d > max(0.6, 2.0 * d_pat + 0.4) or dyaw > max(0.7, 1.8 * g_pat + 0.5)
                renacio = abs(x) < 1e-3 and abs(y) < 1e-3 and math.hypot(x0, y0) > 0.3
                if rapido or hueco or renacio:
                    self.salto = ("el SLAM salto %.2f m y %.0f grados en %.2f s (%s: el mapa quedo doble). Con el "
                                  "perro PARADO y quieto: SHARE + L1 en el control (o go2v2 slam-reset)"
                                  % (d, math.degrees(dyaw), dt, "Point-LIO se reinicio solo" if renacio else
                                     "perdio el rastro"))
                    self.avisos.append("ERROR: " + self.salto)
        if self.pose_prev is None or t - self.pose_prev[0] >= 0.05:
            self.pose_prev = (t, x, y, yaw)
        self.pose_ult = (t, x, y, yaw)
        self._giro_real(t, yaw)
        self._deriva(t, x, y, yaw)
        if self.coherencia_m > 0 and self.incoherente is None and not self.manual:
            self._coherencia(t, x, y, yaw)
        if self.vueltas_rad > 0 and not self.manual and self.vueltas is None and not self.escalera_activa(t) \
                and not self.acople_activo(t):
            cx, cy = x - self.sensor_x * math.cos(yaw), y - self.sensor_x * math.sin(yaw)   # centro del cuerpo
            self.hist.append((t, cx, cy, yaw))
            self.hist = [h for h in self.hist if t - h[0] <= self.vueltas_s]
            if self.moviendo and t - self.hist[0][0] >= self.vueltas_s * 0.75:
                giro = sum(abs(math.atan2(math.sin(b[3] - a[3]), math.cos(b[3] - a[3])))
                           for a, b in zip(self.hist, self.hist[1:]))
                lejos = max(math.hypot(h[1] - self.hist[0][1], h[2] - self.hist[0][2]) for h in self.hist)
                if giro > self.vueltas_rad and lejos < 0.5:
                    self.vueltas = ("da vueltas sin avanzar (giro %.0f grados en %.0f s, se movio %.2f m): no "
                                    "encuentra camino. Quieto hasta una orden nueva (otra meta, teclado o PS4)"
                                    % (math.degrees(giro), t - self.hist[0][0], lejos))
                    self.avisos.append("PARO: " + self.vueltas)

    def _giro_real(self, t, yaw):
        """Manda girar en el sitio y el SLAM no ve el giro (ver __init__)."""
        if self.t_giro is None or self.manual:
            self.giro_poses = []
            return
        self.giro_poses = [p for p in self.giro_poses if t - p[0] <= self.giro_ventana] + [(t, yaw)]
        env = [e for e in self.giro_env if t - e[0] <= self.giro_ventana]
        if t - self.t_giro < self.giro_ventana or len(self.giro_poses) < 5 or self.no_gira is not None:
            return
        mandado = sum(abs(e[1]) for e in env) * self.periodo
        visto = sum(abs(math.atan2(math.sin(b[1] - a[1]), math.cos(b[1] - a[1])))
                    for a, b in zip(self.giro_poses, self.giro_poses[1:]))
        if mandado >= self.giro_cmd_min and visto < self.giro_frac * mandado:
            self.no_gira = ("manda girar y NO gira (en %.0f s se mandaron %.0f grados y el SLAM vio %.0f): trabado o el "
                            "SLAM no ve el giro. Quieto %.0f s y pruebo otra vez"
                            % (self.giro_ventana, math.degrees(mandado), math.degrees(visto), self.giro_reintento))
            self.t_no_gira = t
            self.avisos.append("PARO: " + self.no_gira)

    def _deriva(self, t, x, y, yaw):
        """El SLAM se mueve con el perro quieto segun las patas (ver __init__)."""
        if self.deriva_m <= 0:
            return
        quieto = self.quieto_patas and t - self.t_quieto_patas < 0.5
        if not quieto:
            self.poses_quieto = []
            self.t_deriva_firme = None
            return
        self.poses_quieto = [p for p in self.poses_quieto if t - p[0] <= self.deriva_s] + [(t, x, y, yaw)]
        p0 = self.poses_quieto[0]
        d = math.hypot(x - p0[1], y - p0[2])
        dy = math.degrees(abs(math.atan2(math.sin(yaw - p0[3]), math.cos(yaw - p0[3]))))
        # 31/10: el rumbo NO cuenta (deriva_grados 0): 'quieto' de las patas deja girar hasta ~4.6 grados/s (el perro se
        # acomoda), y el SLAM lo ve bien: 'el SLAM se mueve con el perro QUIETO (2 cm y 3.6 grados)' era el perro girando
        if d > self.deriva_m or (self.deriva_grados > 0 and dy > self.deriva_grados):
            if self.deriva is None:
                self.deriva = ("el SLAM se mueve con el perro QUIETO (%.0f cm y %.1f grados en %.1f s): el mapa se "
                               "corre. No camino solo hasta que la pose quede firme" % (100 * d, dy, t - p0[0]))
                self.avisos.append("PARO: " + self.deriva)
            self.t_deriva_firme = None
        elif self.deriva is not None and t - p0[0] >= min(self.deriva_s, 1.0):
            self.t_deriva_firme = self.t_deriva_firme or t
            if t - self.t_deriva_firme >= 3.0:
                self.avisos.append("la pose del SLAM quedo firme otra vez: sigo")
                self.deriva = None
                self.t_deriva_firme = None

    def _coherencia(self, t, x, y, yaw):
        """Girando en el sitio, el lidar (adelante en la cabeza) describe un circulo alrededor del centro del
        cuerpo: con el SLAM sano el centro de giro queda ~0.2-0.3 m DETRAS del lidar (26/10 14:13: 0.20 m).
        Con el SLAM roto queda adelante o en cualquier lado (14:28: -0.21 m, y el perro daba vueltas)."""
        self.poses = [p for p in self.poses if t - p[0] <= 0.35] + [(t, x, y, yaw)]
        self.envios = [e for e in self.envios if t - e[0] <= 0.35]
        p0 = self.poses[0]
        if t - p0[0] < 0.25 or len(self.envios) < 5:
            return
        wz = sum(e[3] for e in self.envios) / len(self.envios)
        quieto = all(abs(e[1]) < 0.05 and abs(e[2]) < 0.05 for e in self.envios)
        dyaw = math.atan2(math.sin(yaw - p0[3]), math.cos(yaw - p0[3]))
        if not quieto or abs(wz) < 0.5 or abs(dyaw) < 0.1:
            return
        h = p0[3] + dyaw / 2
        lateral = -(x - p0[1]) * math.sin(h) + (y - p0[2]) * math.cos(h)
        self.centros.append(lateral / dyaw)
        self.centros = self.centros[-20:]
        self.poses = [self.poses[-1]]                 # muestras sin solaparse
        if len(self.centros) >= 15:
            med = sorted(self.centros)[len(self.centros) // 2]
            if med < self.coherencia_m:
                self.incoherente = ("el SLAM no coincide con el perro: girando en el sitio, el lidar parece "
                                    "estar %.2f m %s del centro de giro (de verdad esta ~0.3 m adelante). El "
                                    "mapa quedo corrido: go2v2 slam-reset (perro parado y quieto)"
                                    % (abs(med), "adelante" if med > 0 else "ATRAS"))
                self.avisos.append("PARO: " + self.incoherente)

    def meta(self, t, distancia, llego):
        """De go2_metas (~5 Hz): distancia a la meta (None = sin meta) y si ya llego."""
        self.meta_dist = distancia
        self.meta_llego = bool(llego) and distancia is not None
        self.t_meta = t
        if not self.meta_llego:
            self.en_meta_avisado = False

    def palanca(self, t):
        """Alguien esta manejando (sticks del PS4 o teclado): la llegada no se mete."""
        self.t_palanca = t

    def _llegando(self, t):
        """Distancia a la meta si hay que aplicar la llegada suave, si no None."""
        if self.llegada is None or self.manual or self.meta_dist is None:
            return None
        if t - self.t_meta > 1.0 or t - self.t_palanca < 1.0:
            return None
        return self.meta_dist

    def _frenar_llegada(self, t, vx, vy, wz):
        d = self._llegando(t)
        if d is None:
            return vx, vy, wz
        if self.meta_llego:
            if not self.en_meta_avisado:
                self.en_meta_avisado = True
                self.avisos.append("llego a la meta (a %.2f m): quieto hasta otra meta" % d)
            return 0.0, 0.0, 0.0
        L = self.llegada
        if d >= L["frenar_desde"]:
            return vx, vy, wz
        f = max(0.0, min(1.0, (d - L["d_llegada"]) / max(L["frenar_desde"] - L["d_llegada"], 1e-3)))
        vtope = L["v_llegada"] + f * (L["v_lejos"] - L["v_llegada"])
        wtope = L["giro_llegada"] + f * (self.wz_max - L["giro_llegada"])
        v = (vx * vx + vy * vy) ** 0.5
        if v > vtope:
            vx, vy = vx * vtope / v, vy * vtope / v
        return vx, vy, recortar(wz, wtope)

    def obstaculos(self, t, xy):
        """Obstaculos cercanos (n, 2) en el marco del CENTRO del cuerpo (x adelante, y izquierda)."""
        self.obs_cuerpo = np.asarray(xy, np.float64).reshape(-1, 2)
        self.t_obs = t

    def _frenar_angosto(self, vx, vy, t=None):
        """Limita la velocidad en pasillos estrechos segun la holgura del planlocal.
        holgura <= holgura_lenta (6 cm): limita a v_lenta (0.22 m/s).
        holgura >= holgura_rapida (25 cm): sin limite.
        Entre ambos: rampa lineal."""
        # 30/10 noche: manejando a mano (PS4 / teclado) no aplica, ni con una holgura vieja (> 1 s)
        if not self.angosto_lento or self.holgura is None or self.manual:
            return vx, vy
        if t is not None and self.t_holgura is not None and t - self.t_holgura > 1.0:
            return vx, vy
        h = self.holgura
        if h >= self.holgura_rapida:
            return vx, vy
        if h <= self.holgura_lenta:
            v_max = self.v_lenta
        else:
            # rampa lineal de v_lenta a vx_max
            t_frac = (h - self.holgura_lenta) / (self.holgura_rapida - self.holgura_lenta)
            v_max = self.v_lenta + t_frac * (self.vx_max - self.v_lenta)
        v = math.sqrt(vx * vx + vy * vy)
        if v > v_max and v > 1e-6:
            k = v_max / v
            return vx * k, vy * k
        return vx, vy

    def _frenar_cerca(self, t, vx, vy, acople=False):
        F = self.freno
        if F is None or self.manual or self.obs_cuerpo is None or t - self.t_obs > 1.0:
            self.freno_activo = None
            return vx, vy
        o = self.obs_cuerpo
        x, y = o[:, 0], o[:, 1]
        hl, hw = F["largo"] / 2, F["ancho"] / 2
        # 01/11 tarde (4): en el DOCKING (go2_aruco) va a 0.22-0.3 m/s y sabe donde esta la pared: margen chico. Con el de
        # caminar (12 cm + 60 cm por m/s = 25-30 cm) frenaba justo antes de dejar la cola a 25 cm del codigo
        margen, margen_v = (F.get("margen_acople", 0.06), 0.2) if acople else (F["margen"], F["margen_v"])
        mx = margen + margen_v * abs(vx)
        lado = F.get("lado", 0.7)        # 08/11: FRENO_LADO_FRAC de medidas_robot.py (antes fijo 0.7)
        my = lado * margen + margen_v * abs(vy)
        motivo = None
        if vx > 0 and np.any((x > hl) & (x < hl + mx) & (np.abs(y) < hw)):
            vx, motivo = 0.0, "adelante"
        elif vx < 0 and np.any((x < -hl) & (x > -hl - mx) & (np.abs(y) < hw)):
            vx, motivo = 0.0, "atras"
        if vy > 0 and np.any((y > hw) & (y < hw + my) & (np.abs(x) < hl)):
            vy, motivo = 0.0, motivo or "a la izquierda"
        elif vy < 0 and np.any((y < -hw) & (y > -hw - my) & (np.abs(x) < hl)):
            vy, motivo = 0.0, motivo or "a la derecha"
        # 01/11: en DIAGONAL (omni) lo de arriba no mira la ESQUINA hacia donde va (adelante solo cuenta |y| < medio ancho, de
        # lado solo |x| < medio largo): algo delante a la izquierda quedaba fuera de las dos franjas. Si sigue yendo en
        # diagonal: que distancia recorre el cuerpo (rectangulo) en esa direccion antes de tocar cada punto; si es menos que
        # el margen, no se traslada (girar si).
        # 01/11 (3): solo la ESQUINA (lo que esta mas alla del frente/cola Y del costado hacia donde va) y frena solo lo de
        # costado: derecho no la toca (queda fuera del ancho). Antes miraba todo y frenaba todo: en una puerta justa, con el
        # marco a 3 cm al costado, el pathFollower corrige con un poco de vy hacia el marco -> el perro se quedaba quieto
        # (las franjas de arriba ya frenan el vy hacia lo que esta al costado y dejan seguir adelante, como antes).
        if vx != 0.0 and vy != 0.0 and len(o):
            v = math.hypot(vx, vy)
            ux, uy = vx / v, vy / v
            m = margen * (abs(ux) + lado * abs(uy)) + margen_v * v
            esq = (x * math.copysign(1.0, vx) > hl) & (y * math.copysign(1.0, vy) > hw)
            with np.errstate(divide="ignore", invalid="ignore"):
                ax = np.sort(np.stack([(x - hl) / ux, (x + hl) / ux]), axis=0)
                ay = np.sort(np.stack([(y - hw) / uy, (y + hw) / uy]), axis=0)
            entra = np.maximum(ax[0], ay[0])          # recorrido hasta que el punto queda dentro del cuerpo
            sale = np.minimum(ax[1], ay[1])
            if np.any(esq & (entra <= sale) & (entra > 0.0) & (entra < m)):
                vy, motivo = 0.0, motivo or "en diagonal"
        if motivo and motivo != self.freno_activo:
            self.avisos.append("FRENO: algo a menos de %.0f cm %s del perro (el planificador queria ir para alla)"
                               % (100 * (mx if motivo in ("adelante", "atras") else my), motivo))
        self.freno_activo = motivo
        return vx, vy

    def orden_usuario(self):
        """Meta nueva, teclado o PS4: se olvida el 'da vueltas' y el 'no avanza'."""
        self.vueltas = None
        self.hist = []
        self.incoherente = None
        self.t_giro = None              # 30/10: antes una meta nueva NO soltaba el "gira en el sitio"
        self.giro_env = []
        self.giro_poses = []
        self.no_gira = None
        self.envios = []
        self.poses = []
        self.centros = []

    def modo_manual(self, ejes):
        """/joy de 'go2v2 manejar': solo el gatillo R2 (manual sin evasion), sin combinaciones."""
        self.manual = len(ejes) > EJE_R2 and ejes[EJE_R2] < -0.1

    def _suavizar(self, vx, vy, wz):
        s = self.suavizado
        dt = self.periodo
        px, py, pw = self.suave

        def lim(p, objetivo, sube, baja):
            # mas rapido en el mismo sentido -> 'sube'; frenar o cambiar de sentido -> 'baja' (pasa por 0)
            a = sube if (abs(objetivo) > abs(p) and objetivo * p >= 0) else baja
            d = objetivo - p
            return p + max(-a * dt, min(a * dt, d))
        nx = lim(px, vx, s["acc_lin"], s["dec_lin"])
        ny = lim(py, vy, s["acc_lat"], s["dec_lat"])
        # filtro solo mientras gira (para frenar no: el filtro haria la parada lenta)
        wf = wz if wz == 0.0 else pw + (wz - pw) * min(1.0, dt / max(s["tau_giro"], 1e-3))
        nw = lim(pw, wf, s["acc_giro"], s["dec_giro"])
        self.suave = (nx, ny, nw)
        return nx, ny, nw

    def _cortar(self, t):
        """Deja de caminar YA: StopMove ahora y otro un poco despues (por si se pierde uno)."""
        self.suave = (0.0, 0.0, 0.0)
        self.cmd = (0.0, 0.0, 0.0)
        self.t_cmd = -1e9
        self.moviendo = False
        self.stops_pendientes = 1          # uno de respaldo 0.15 s despues
        self.t_stop = t
        return [(API_STOPMOVE, None)]

    def _soltar(self):
        """Olvida la orden en curso sin mandar nada (antes de pararse: un StopMove a mitad de un
        StandUp podria cortarlo)."""
        self.cmd = (0.0, 0.0, 0.0)
        self.t_cmd = -1e9
        self.moviendo = False
        self.stops_pendientes = 0

    def sentar(self, t):
        """01/11 tarde (2): se sienta (el puesto de la escalera, go2_aruco). Como acostarse: no camina hasta 'levantar' y al
        pararse se revisa que el SLAM no se haya corrido."""
        if self.acostado:
            self.avisos.append("SENTAR: esta acostado (primero levantar)")
            return []
        if not self.sentado:
            self.pose_al_echarse = self.pose_ult
            self.slam_corrido = None
            self.revisar_slam_desde = None
        self.sentado = True
        self.slam_dudoso = True
        self.agenda = [(t + 0.5, API_SIT, None)]
        self.quieto_hasta = t + 2.0
        self.avisos.append("SENTADO: no camina hasta 'levantar' (TRIANGULO o go2v2 levantar)")
        return self._cortar(t)

    def acostar(self, t):
        self.sentado = False
        if not self.acostado:
            # la pose de pie, antes de echarse: al pararse se compara contra esta
            self.pose_al_echarse = self.pose_ult
            self.slam_corrido = None
            self.revisar_slam_desde = None
        self.acostado = True
        self.slam_dudoso = True
        self.agenda = [(t + 0.5, API_STANDDOWN, None)]
        self.quieto_hasta = t + 2.0
        self.avisos.append("ACOSTADO: no camina hasta 'levantar' (L1+TRIANGULO o go2v2 levantar)")
        return self._cortar(t)

    def levantar(self, t):
        sentado = self.sentado
        self.acostado = False
        self.sentado = False
        self.bloqueado = False
        self.pausa = False
        # sentado: RiseSit (de sentado a parado); si no: StandUp
        self.agenda = [(t, API_RISESIT if sentado else API_STANDUP, None), (t + 1.5, API_BALANCESTAND, None)]
        if self.freewalk:
            self.agenda.append((t + 2.5, API_FREEWALK, None))
        # que no arranque a caminar a medio pararse (el planificador puede tener una orden lista)
        self.quieto_hasta = t + (3.0 if self.freewalk else 2.0)
        self._marcha_al_pararse(t + 3.0)
        if self.slam_dudoso:
            self.revisar_slam_desde = self.quieto_hasta + 1.0    # parado del todo + 1 s para Point-LIO
        self.avisos.append("levantando")
        self._soltar()
        return []

    def recuperar(self, t):
        """Se cayo o quedo raro: RecoveryStand (se para desde cualquier posicion) y equilibrio."""
        if not self.slam_dudoso:
            # si se cayo la pose ya pudo cambiar: la revision lo va a ver y pedir slam-reset (lo seguro)
            self.pose_al_echarse = self.pose_ult
            self.slam_corrido = None
        self.slam_dudoso = True
        self.acostado = False
        self.bloqueado = False
        self.agenda = [(t, API_RECOVERYSTAND, None), (t + 2.5, API_BALANCESTAND, None)]
        if self.freewalk:
            self.agenda.append((t + 3.5, API_FREEWALK, None))
        self.quieto_hasta = t + (4.0 if self.freewalk else 3.0)
        self._marcha_al_pararse(t + 4.0)
        self.revisar_slam_desde = self.quieto_hasta + 1.0
        self.avisos.append("recuperando (RecoveryStand)")
        self._soltar()
        return []

    def bloquear(self, t):
        self.bloqueado = True
        self.agenda = [] if self.acostado else [(t + 0.5, API_STANDUP, None)]
        self.avisos.append("BLOQUEADO: quieto y trabado (L1+SHARE o go2v2 desbloquear)")
        return self._cortar(t)

    def desbloquear(self, t):
        if not self.bloqueado:
            return []
        self.bloqueado = False
        if not self.acostado:
            self.agenda = [(t, API_BALANCESTAND, None)]
            if self.freewalk:
                self.agenda.append((t + 1.0, API_FREEWALK, None))
            self.quieto_hasta = t + 1.5
            self._marcha_al_pararse(t + 1.5)
        self.avisos.append("desbloqueado")
        return []

    def alternar_pausa(self, t):
        self.pausa = not self.pausa
        self.avisos.append("PAUSA: freno de emergencia (CIRCULO otra vez para seguir)" if self.pausa
                           else "pausa terminada: sigo")
        return self._cortar(t) if self.pausa else []

    def joystick(self, t, botones, ejes=()):
        """Botones del PS4 (flanco de subida; L1 y R1 son de CMU):
        CRUZ = acostar, TRIANGULO = levantar, CIRCULO = pausa (freno de emergencia),
        SHARE + CUADRADO = bloquear/desbloquear, SHARE + CIRCULO = recuperar (RecoveryStand).
        01/11 tarde (2): CUADRADO (solo) y PS los atiende go2_aruco (ir a la escalera / a la base).
        (SHARE + CRUZ / SHARE + TRIANGULO tambien acuestan / levantan, como antes)"""
        prev = self.botones_prev
        self.botones_prev = list(botones)
        self.manual = len(ejes) > EJE_R2 and ejes[EJE_R2] < -0.1

        def apretado(nombre):
            i = BOTON[nombre]
            return i < len(botones) and botones[i] and not (i < len(prev) and prev[i])

        def sostenido(nombre):
            i = BOTON[nombre]
            return i < len(botones) and bool(botones[i])
        out = []
        if apretado("cruz"):
            out += self.acostar(t)
        elif apretado("triangulo"):
            out += self.levantar(t)
        elif sostenido("share"):
            if apretado("cuadrado"):
                out += self.desbloquear(t) if self.bloqueado else self.bloquear(t)
            elif apretado("circulo"):
                out += self.recuperar(t)
            elif apretado("l1"):
                out += self.pedir_reset(t)
        elif apretado("circulo"):
            out += self.alternar_pausa(t)
        return out

    def pedir_reset(self, t):
        """31/10: SHARE + L1 (o el servicio /go2/slam_reset) = 'go2v2 slam-reset' sin terminal: el SLAM, el terreno, las rutas
        y el mapa desde cero, con el origen donde esta el perro. Solo con el perro PARADO y QUIETO (las patas lo dicen): si
        camina, el mapa nuevo naceria torcido. Lo hace el nodo (guardian.py) al ver 'reset_pedido'."""
        quieto = self.quieto_patas and t - self.t_quieto_patas < 0.5
        if self.acostado:
            self.avisos.append("SLAM-RESET: no con el perro acostado (levantalo, quieto, y otra vez SHARE + L1)")
            return []
        if not quieto:
            self.avisos.append("SLAM-RESET: el perro se esta moviendo. Dejalo PARADO y quieto y otra vez SHARE + L1")
            return []
        self.reset_pedido = True
        self.quieto_hasta = max(self.quieto_hasta, t + 6.0)       # que nadie lo mueva mientras el SLAM renace
        self.avisos.append("SLAM-RESET pedido: no lo muevas ~6 s (SLAM, terreno, rutas y mapa desde cero)")
        return self._cortar(t)

    def _revisar_slam(self, t):
        """Despues de echarse / recuperarse: None si el SLAM sigue sano (y se olvida la duda), si no el motivo
        para no caminar. Compara la pose de AHORA (ya parado) con la de antes de echarse."""
        if self.slam_corrido is not None:
            return self.slam_corrido
        if self.pose_al_echarse is None:
            return ("el perro se acosto o se cayo sin pose del SLAM antes: no puedo revisar el mapa. Con el perro "
                    "PARADO y quieto: go2v2 slam-reset")
        if self.revisar_slam_desde is None or t < self.revisar_slam_desde:
            return "revisando el SLAM despues de pararse (perro quieto ~1 s)"
        if self.pose_ult is None or t - self.pose_ult[0] > 0.5:
            return "revisando el SLAM despues de pararse: espero la pose de Point-LIO"
        _, x0, y0, yaw0 = self.pose_al_echarse
        _, x, y, yaw = self.pose_ult
        d = math.hypot(x - x0, y - y0)
        dyaw = math.degrees(abs(math.atan2(math.sin(yaw - yaw0), math.cos(yaw - yaw0))))
        if d <= self.slam_tol_m and dyaw <= self.slam_tol_grados:
            self.slam_dudoso = False
            self.pose_al_echarse = None
            self.revisar_slam_desde = None
            self.avisos.append("SLAM revisado despues de echarse: sano (se corrio %.0f cm y %.1f grados), sigo con "
                               "el mismo mapa" % (100 * d, dyaw))
            return None
        self.slam_corrido = ("con el perro echado el SLAM se corrio %.2f m y %.0f grados (tope %.2f m / %.0f): el "
                             "mapa ya no coincide. Con el perro PARADO y quieto: go2v2 slam-reset"
                             % (d, dyaw, self.slam_tol_m, self.slam_tol_grados))
        self.avisos.append("PARO: " + self.slam_corrido)
        return self.slam_corrido

    def _sin_datos(self, t, escalera=False, acople=False):
        """Por que no se puede caminar ahora (None = se puede). acople (01/11 tarde, el docking): sin el planificador
        local ni su giro (no los usa), lo demas igual."""
        # 30/10 noche: MANEJANDO A MANO (PS4 sin evasion / R2) nada de esto frena, tampoco el salto del SLAM: el salto
        # es un problema del mapa, no de seguridad, y con el SLAM perdido es justo cuando hay que poder moverlo a mano
        # (antes el salto dejaba al perro sin control: "el stick ya no funciona")
        if self.manual:
            return None
        if self.salto is not None:
            return self.salto
        if self.vueltas is not None:
            return self.vueltas
        if self.incoherente is not None:
            return self.incoherente
        if self.deriva is not None:
            return self.deriva
        ub = self._no_ubicado(t)
        if ub is not None:
            return ub
        if self.no_gira is not None:
            if t - self.t_no_gira < self.giro_reintento:
                return self.no_gira
            self.no_gira = None                       # pruebo otra vez (antes: quieto para siempre)
            self.giro_env = []
            self.giro_poses = []
            self.t_giro = t
            self.avisos.append("pruebo girar otra vez")
        if self.slam_dudoso:
            motivo = self._revisar_slam(t)
            if motivo is not None:
                return motivo
        edad = self.edad_odom_esc if escalera else self.edad_odom
        if edad is not None and edad > self.odom_max:
            return "la odometria (Point-LIO) tiene %.1f s de atraso" % edad
        if self.lidar_max > 0:
            if self.t_lidar is None:
                return "todavia no llega la nube del lidar (Point-LIO iria a ciegas)"
            if t - self.t_lidar > self.lidar_max:
                return ("no llega la nube del lidar hace %.1f s (Point-LIO va solo con la IMU y se corre)"
                        % (t - self.t_lidar))
        if not escalera and not acople and self.path_max > 0 and self.t_path is not None and \
                self.path_max < t - self.t_path < 10.0:
            return ("el planificador local no publica camino hace %.1f s (se cayo?): el seguidor iria por el "
                    "ultimo camino a ciegas" % (t - self.t_path))
        if not escalera and not acople and self.giro_max > 0 and self.t_giro is not None and t - self.t_giro > self.giro_max:
            return ("gira en el sitio hace %.0f s sin avanzar: el planificador no ve camino libre "
                    "(mira TerrainMap en RViz; R borra el mapa de terreno)" % (t - self.t_giro))
        if self.t_terreno is None:
            return "todavia no llega el mapa de terreno (la evasion no ve nada)"
        if t - self.t_terreno > self.terreno_max:
            return "no llega el mapa de terreno hace %.1f s (la evasion no ve)" % (t - self.t_terreno)
        return None

    # ------------------------------------------------------------------ salida
    def paso(self, t):
        """Lo que hay que mandarle al perro ahora (llamar cada 'periodo' s)."""
        out = []
        while self.agenda and self.agenda[0][0] <= t:
            _, api, par = self.agenda.pop(0)
            out.append((api, par))
        if self.stops_pendientes and t - self.t_stop >= 0.15:
            out.append((API_STOPMOVE, None))
            self.stops_pendientes -= 1
            self.t_stop = t
            self.n_stop += 1
        if self.acostado or self.sentado or self.bloqueado or self.pausa or t < self.quieto_hasta:
            return out
        esc = self.escalera_activa(t)
        aco = not esc and self.acople_activo(t)          # 01/11 tarde: el docking (go2_aruco)
        omni = not esc and not aco and self._omni_activo(t)
        cmd = self.cmd_esc if esc else (self.cmd_aco if aco else (self.cmd_omni if omni else self.cmd))
        self.omni_usado = omni
        fresca = esc or aco or t - self.t_cmd <= self.vigencia
        if not fresca:
            if self.moviendo:
                # la orden se vencio en pleno movimiento: parar YA
                self.n_vencidas += 1
                self.avisos.append("sin ordenes del planificador hace %.2f s: StopMove" % (t - self.t_cmd))
                out += self._cortar(t)
                self.n_stop += 1
            return out
        motivo = self._sin_datos(t, esc, acople=aco)
        if motivo is not None:
            if self.motivo_parada is None:
                self.avisos.append("PARO: " + motivo)       # una vez, no 50 por segundo
            self.motivo_parada = motivo
            if self.moviendo:
                out += self._cortar(t)
                self.n_stop += 1
            return out
        # 31/10: manejando a mano nada frena (ver _sin_datos), pero el motivo SIGUE: no decir 'sigo' (y despues 'PARO'
        # otra vez) cada vez que se suelta el control. En la terminal salian 20 PARO / 'datos al dia' por minuto
        if self.motivo_parada is not None and not self.manual:
            self.avisos.append("datos al dia otra vez: sigo")
            self.motivo_parada = None
        # avance y lateral se escalan JUNTOS: recortarlos por separado le cambiaria la direccion a la
        # diagonal con la que el planificador esquiva (y podria rozar lo que estaba evitando)
        vx, vy = cmd[0], cmd[1]
        k = 1.0
        if abs(vx) > self.vx_max:
            k = min(k, self.vx_max / abs(vx))
        if abs(vy) > self.vy_max:
            k = min(k, self.vy_max / abs(vy))
        vx, vy = vx * k, vy * k
        wz = recortar(self._giro_rumbo() if omni else cmd[2], self.wz_max)
        if not esc and not aco:
            vx, vy, wz = self._frenar_llegada(t, vx, vy, wz)
        # angosto: baja la velocidad si la holgura del planlocal es chica (pasillo estrecho)
        if not esc and not aco:
            vx, vy = self._frenar_angosto(vx, vy, t)
        # el freno de cercania sigue en la escalera (sin la bajada ni los escalones: ver guardian.revisar_cerca)
        vx, vy = self._frenar_cerca(t, vx, vy, acople=aco)
        z = self.zona_muerta
        objetivo_cero = abs(vx) < z and abs(vy) < z and abs(wz) < z
        if self.suavizado is not None and (self.moviendo or not objetivo_cero):
            vx, vy, wz = self._suavizar(0.0 if objetivo_cero else vx, 0.0 if objetivo_cero else vy,
                                        0.0 if objetivo_cero else wz)
        if abs(vx) < z and abs(vy) < z and abs(wz) < z:
            if self.moviendo:
                out += self._cortar(t)
                self.n_stop += 1
            return out
        if self.v_min_caminar > 0:
            v = (vx * vx + vy * vy) ** 0.5
            if 0.05 < v < self.v_min_caminar:
                k = self.v_min_caminar / v
                vx, vy = vx * k, vy * k
        self.moviendo = True
        self.stops_pendientes = 0
        self.n_move += 1
        out.append((API_MOVE, {"x": round(vx, 4), "y": round(vy, 4), "z": round(wz, 4)}))
        if self.t_giro is not None and not esc and not aco:
            self.giro_env.append((t, wz))
            if len(self.giro_env) > 2000:
                self.giro_env = [e for e in self.giro_env if t - e[0] <= self.giro_ventana]
        if self.coherencia_m > 0:
            self.envios.append((t, vx, vy, wz))
        return out
