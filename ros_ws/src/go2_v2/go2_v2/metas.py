"""go2_metas: decide COMO ir a cada meta. Es el unico que publica /way_point (lo que sigue el
planificador local de CMU).

Por que existe (grabacion del 26/10): con metas cortas (1-2 m) dentro de una pieza, FAR planner salta
de un vertice a otro de su grafo (way_points a la izquierda, a la derecha, atras...). El perro
persigue cada uno: gira a +80 grados/s, despues a -80, y se queda trabado a 0.6 m de la meta porque
FAR nunca le da la meta final. FAR esta hecho para rutas largas por lugares desconocidos.

Regla:
  * meta a menos de 'directo_max' m y con la linea recta libre en el mapa de terreno
      -> DIRECTO: /way_point = la meta (el planificador local esquiva solo, a 100 Hz)
  * si no -> FAR: la meta va a FAR (/far_goal) y sus way_points se pasan a /way_point
  * yendo con FAR, en cuanto la meta queda a menos de 'directo_max' con la linea libre -> DIRECTO
    (llega a la meta exacta, no al ultimo vertice de FAR)
  * yendo DIRECTO, si la linea se tapa y falta mas de 1 m -> vuelve a FAR

  /goal_point (RViz Goalpoint, 'go2v2 ir') -> /far_goal (a FAR) o /way_point (directo)
  /far_way_point (salida de FAR, remapeada) -> /way_point (solo en modo FAR)
  /go2/metas_estado (JSON 2 Hz): modo, distancia, linea libre
"""
import json
import time
import math
import os

import numpy as np

ALTURA_OBSTACULO = 0.3      # m: igual que obstacleHeightThre del planificador local


def linea_libre(origen, meta, obs_xy, ancho=0.25, ignorar_cerca=0.35):
    """True si no hay obstaculos (obs_xy: (n, 2) en el mapa) a menos de 'ancho' m del segmento
    origen -> meta. Se ignora lo que esta pegado al perro (sus patas, ruido del L1) y pegado a la meta
    (si la meta esta contra una pared, igual se puede llegar cerca)."""
    if len(obs_xy) == 0:
        return True
    a = np.asarray(origen[:2], float)
    b = np.asarray(meta[:2], float)
    ab = b - a
    largo = float(np.hypot(*ab))
    if largo < 1e-6:
        return True
    p = np.asarray(obs_xy, float)
    s = np.clip(((p - a) @ ab) / (largo * largo), 0.0, 1.0)
    cerca = p - (a + s[:, None] * ab)
    d = np.hypot(cerca[:, 0], cerca[:, 1])
    da = np.hypot(*(p - a).T)
    db = np.hypot(*(p - b).T)
    bloquea = (d < ancho) & (da > ignorar_cerca) & (db > ignorar_cerca)
    return int(bloquea.sum()) < 2           # como pointPerPathThre de CMU: 2 puntos bloquean


class Metas(object):
    """Logica sin ROS. Devuelve listas de ('far', (x,y,z)) / ('way', (x,y,z)) para publicar."""

    def __init__(self, directo_max=3.0, volver_far=1.0, espera_far=4.0):
        self.directo_max = directo_max
        self.volver_far = volver_far
        # s sin un solo way_point de FAR = FAR no encuentra ruta (26/10: meta en la escalera, FAR callado
        # 30 s y el perro dando vueltas con un way_point viejo) -> el perro se queda quieto y avisa
        self.espera_far = espera_far
        self.meta = None
        self.modo = None            # 'directo' | 'far' | 'sin_ruta' | None
        self.t_far = None           # ultimo way_point de FAR (o cuando se paso a FAR)
        self.avisos = []

    def nueva_meta(self, meta, pos, obs_xy, t=0.0):
        self.meta = tuple(meta)
        if self._puede_directo(pos, obs_xy):
            self.modo = "directo"
            return [("way", self.meta)]
        self.modo = "far"
        self.t_far = t
        return [("far", self.meta)]

    def _puede_directo(self, pos, obs_xy):
        if pos is None:
            return False
        dist = math.hypot(self.meta[0] - pos[0], self.meta[1] - pos[1])
        return dist <= self.directo_max and linea_libre(pos, self.meta, obs_xy)

    def way_de_far(self, w, t=0.0):
        if self.modo == "sin_ruta":
            return []
        self.t_far = t
        return [("way", tuple(w))] if self.modo == "far" else []

    def paso(self, pos, obs_xy, t=0.0):
        """Llamar seguido (5 Hz). Cambia de modo si hace falta y repite la meta en modo directo."""
        if self.meta is None or pos is None or self.modo == "sin_ruta":
            return []
        if self.modo == "far" and self._puede_directo(pos, obs_xy):
            self.modo = "directo"
        elif self.modo == "far" and self.t_far is not None and t - self.t_far > self.espera_far:
            self.modo = "sin_ruta"
            self.avisos.append("FAR no encuentra ruta a (%.2f, %.2f) hace %.0f s: me quedo quieto. La meta "
                               "esta en un lugar al que no se llega (escalera, otro piso, detras de algo "
                               "cerrado) o todavia no conoce el camino: acercalo o pon la meta mas cerca"
                               % (self.meta[0], self.meta[1], t - self.t_far))
            return [("way", (pos[0], pos[1], pos[2]))]
        elif self.modo == "directo":
            dist = math.hypot(self.meta[0] - pos[0], self.meta[1] - pos[1])
            if dist > self.volver_far and not linea_libre(pos, self.meta, obs_xy):
                self.modo = "far"
                self.t_far = t
                return [("far", self.meta)]
        if self.modo == "directo":
            return [("way", self.meta)]
        return []


class MetasPropio(object):
    """Planificador propio (go2_v2/ruta.py, A*): replanifica en cada paso sobre la grilla y le da al
    planificador local de CMU un way_point 'adelante' m mas alla sobre la ruta. Si la meta no se alcanza
    (escalera, contra algo), va al punto alcanzable mas cerca y avisa una vez."""

    def __init__(self, grilla, adelante=1.2, espera=4.0, llegada=0.5, llegada_lado=0.7, angulo_recto=35.0):
        self.g = grilla
        self.adelante = adelante
        self.espera = espera            # s sin ruta posible -> quieto y aviso
        # LLEGADA (26/10: al llegar daba vueltas; no hace falta exactitud). Meta DE FRENTE (a menos de
        # 'angulo_recto' grados de donde mira): llega a 'llegada' m del centro (~15 cm de la nariz). Meta al
        # COSTADO o atras: se queda a 'llegada_lado' m SIN girar: el seguidor de CMU giraba en el sitio para
        # encararla. Al llegar, el way_point pasa a ser donde esta el perro (CMU no tiene a donde girar)
        self.llegada = llegada
        self.llegada_lado = llegada_lado
        self.angulo_recto = math.radians(angulo_recto)
        self.meta = None
        self.modo = None                # 'propio' | 'llegando' | 'sin_ruta' | None
        self.camino = None
        self.t_ok = None
        self.parcial_avisado = False
        self.avisos = []
        self.way = None             # el way_point que tiene el planificador local

    def nueva_meta(self, meta, t=0.0):
        self.meta = tuple(meta)
        self.modo = "propio"
        self.camino = None
        self.t_ok = t
        self.parcial_avisado = False
        self.way = None

    def de_frente(self, pos, yaw):
        if yaw is None:
            return True
        r = math.atan2(self.meta[1] - pos[1], self.meta[0] - pos[0]) - yaw
        return abs(math.atan2(math.sin(r), math.cos(r))) <= self.angulo_recto

    def paso(self, pos, t=0.0, yaw=None):
        if self.meta is None or pos is None or self.modo == "sin_ruta":
            return []
        dist = math.hypot(self.meta[0] - pos[0], self.meta[1] - pos[1])
        if self.modo == "llego":
            if dist < max(self.llegada, self.llegada_lado) + 0.4:   # quieto en la meta: no replanificar
                return []
            self.modo = "propio"                    # lo movieron lejos: vuelve
            self.way = None
        if dist < self.llegada or (dist < self.llegada_lado and not self.de_frente(pos, yaw)):
            self.modo = "llego"
            self.camino = None
            self.way = (pos[0], pos[1], self.meta[2])   # se queda donde esta (sin girar hacia la meta)
            self.avisos.append("llegue: a %.2f m de la meta" % dist)
            return [("way", self.way)]
        c = self.g.planificar(pos[:2], self.meta[:2], lo_mas_cerca=True)
        if c is None or len(c) < 2:
            if c is not None:                      # ya esta en el destino
                return [("way", (pos[0], pos[1], pos[2]))]
            if t - self.t_ok > self.espera:
                self.modo = "sin_ruta"
                self.avisos.append("no hay ruta a (%.2f, %.2f) desde donde esta el perro (encerrado o "
                                   "el mapa todavia no lo conoce): me quedo quieto" % self.meta[:2])
                return [("way", (pos[0], pos[1], pos[2]))]
            return []
        self.t_ok = t
        self.camino = c
        fin = c[-1]
        falta = math.hypot(fin[0] - self.meta[0], fin[1] - self.meta[1])
        if falta > 0.5 and not self.parcial_avisado:
            self.parcial_avisado = True
            self.avisos.append("la meta (%.2f, %.2f) no se alcanza (escalera, pared, algo cerrado): voy lo mas "
                               "cerca que se puede, a %.1f m de ella" % (self.meta[0], self.meta[1], falta))
        from .ruta import punto_adelante
        w = punto_adelante(c, self.adelante)
        # no mover el way_point por cada replanificacion (la ruta tiembla 10 cm y el perro cambiaba de
        # rumbo a cada rato): solo si cambio de verdad o si ya se esta acercando al anterior
        if self.way is not None and w != c[-1]:
            cambio = math.hypot(w[0] - self.way[0], w[1] - self.way[1])
            cerca = math.hypot(pos[0] - self.way[0], pos[1] - self.way[1])
            if cambio < 0.4 and cerca > 0.6:
                return []
        self.way = (w[0], w[1], self.meta[2])
        return [("way", self.way)]


def main():
    import rclpy
    from geometry_msgs.msg import PointStamped
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import String

    from .filtros import xyz_de_nube

    class Nodo(Node):
        def __init__(self):
            super().__init__("go2_metas")
            P = self.declare_parameter
            self.sensor_x = float(P("sensorOffsetX", 0.3).value)
            self.m = Metas(directo_max=float(P("directo_max", 3.0).value))
            self.altura = float(P("altura_obstaculo", ALTURA_OBSTACULO).value)
            # planificador: 'propio' (A* de go2_v2/ruta.py, por defecto) o 'far' (FAR de CMU + directo)
            self.propio = str(P("planificador", "propio").value) != "far"
            from .ruta import GrillaPisos
            # una grilla por PISO (al subir/bajar una escalera no se mezclan) y con EVIDENCIA (una nube sola ya
            # no borra una pared): ver ruta.py
            self.grilla = GrillaPisos(salto=float(P("salto_piso", 1.2).value), res=0.1,
                                      lado=float(P("mapa_lado", 60.0).value),
                                      altura=float(P("ruta_altura", 0.3).value),
                                      radio=float(P("ruta_radio", 0.19).value))
            self.mp = MetasPropio(self.grilla, adelante=float(P("adelante", 1.2).value),
                                  llegada=float(P("llegada", 0.5).value),
                                  llegada_lado=float(P("llegada_lado", 0.7).value),
                                  angulo_recto=float(P("angulo_recto", 35.0).value))
            # 31/10 noche: la HUELLA medida ('go2v2 calibrar-ancho', huella.py) pone el radio de la ruta, y se actualiza
            # sola si se vuelve a calibrar. Sin huella.yaml: ruta_radio (0.19 = medio ancho de antes 0.165 + 2 cm; antes 0.25
            # con la distancia en pasos de 10 cm: ver ruta.Grilla.caja). usar_huella:=false = solo ruta_radio
            # 01/11: la grilla solo borra donde el L1 puede ver (ruta.Grilla.actualizar). borrar_solo_visible:=false = antes
            self.usar_vision = bool(P("borrar_solo_visible", True).value)
            # 01/11 (3): y borra lo que los RAYOS del L1 cruzan (ruta.Grilla.cruzadas): alguien que estaba al costado y se fue
            self.usar_rayos = bool(P("borrar_con_rayos", True).value)
            self.rayos = []                  # [(origen del L1, piso de la nube)] de las nubes desde la ultima grilla
            self.odom_ult = None
            self.radio_param = float(self.grilla.radio)
            # 08/11: lo de antes, para volver si se borra un valor de medidas_robot.py (huella.py)
            self.base_med = {"RUTA_MARGEN_CENTRO": float(self.grilla.margen), "RUTA_MIN_PUNTOS": int(self.grilla.min_puntos)}
            self.vigia_huella = None
            if bool(P("usar_huella", True).value):
                try:
                    from . import huella as HU
                    self.vigia_huella = HU.Vigia()
                    self.revisar_huella()
                    self.create_timer(3.0, self.revisar_huella)
                except ImportError:
                    self.get_logger().warn("no encuentro go2_v2/huella.py: la ruta usa ruta_radio ('go2v2 instalar')")
            from nav_msgs.msg import Path
            self.Path = Path
            self.pub_ruta = self.create_publisher(Path, "/go2/ruta", 2)
            # el mapa de terreno de CMU, SIN los fantasmas que el perro ya atraveso (pisadas): lo usan el
            # planificador local y el guardian (launch: remap /terrain_map -> /terrain_map_go2)
            self.pub_terreno = self.create_publisher(PointCloud2, "/terrain_map_go2", 2)
            from nav_msgs.msg import OccupancyGrid
            self.OccupancyGrid = OccupancyGrid
            self.pub_grilla = self.create_publisher(OccupancyGrid, "/go2/grilla", 1)
            self.carpeta = os.path.expanduser(str(P("carpeta", "~/.go2_v2/mapas").value))
            self.dir_rutas = os.path.expanduser(str(P("carpeta_rutas", "~/.go2_v2/rutas").value))
            self.foto_pend = None          # 31/10 noche: motivo de la proxima foto de la ruta (ver foto_ruta)
            self.foto_sin_ruta = False
            self.yaw = 0.0
            self.nube = None
            self.crudo = None              # el terreno SIN filtrar (para confirmar fantasmas bajo el cuerpo)
            self.n_confirmados = 0         # celdas de fantasma confirmadas (el cuerpo paso por encima)
            self.n_borrados = 0
            cargar = str(P("cargar_mapa", "").value)
            if cargar:
                ruta = os.path.join(self.carpeta, "grilla_ultima.npz") if cargar == "ultimo" else os.path.expanduser(cargar)
                # 10/11 noche: 'go2v2 mapa-hd ... usar' cambia mapa_ultimo.pcd pero NO la grilla: la grilla vieja es de OTRA
                # sesion (otro origen) y el A* veia paredes donde no hay. Si la grilla es mas vieja que el mapa, no se carga
                # (el mapa de rutas se arma solo con lo que ve, ya ubicado en el mapa HD)
                vieja = False
                if cargar == "ultimo":
                    try:
                        vieja = os.path.getmtime(ruta) < os.path.getmtime(
                            os.path.join(self.carpeta, "mapa_ultimo.pcd")) - 60.0
                    except OSError:
                        pass
                try:
                    if vieja:
                        raise ValueError("es de antes que mapa_ultimo.pcd (mapa-hd usar): no corresponde, no la cargo")
                    self.grilla.cargar(ruta)
                    self.get_logger().warn("mapa cargado: %s. El perro tiene que haber arrancado DONDE y MIRANDO "
                                           "hacia donde arranco cuando se guardo" % ruta)
                except (OSError, ValueError, KeyError) as e:
                    self.get_logger().error("no pude cargar el mapa %s: %s (sigo con el mapa vacio)" % (ruta, e))
            from std_srvs.srv import Trigger
            self.create_service(Trigger, "/go2/guardar_grilla", self.srv_guardar)
            self.create_service(Trigger, "/go2/olvidar_pisadas", self.srv_olvidar)
            # EXPLORAR (go2v2 explorar): arma el mapa solo, yendo a los bordes de lo desconocido (explorar.py)
            from .explorar import Explorador
            self.ex = Explorador(self.grilla, d_max=float(P("explorar_radio", 15.0).value),
                                 sin_avance_s=float(P("explorar_sin_avance_s", 10.0).value),   # 09/11: 20 -> 10
                                 cerrar_m=float(P("explorar_cerrar_hueco", 0.5).value),  # 09/11: pared estimada
                                 max_s=60.0 * float(P("explorar_max_min", 15.0).value),
                                 volver=bool(P("explorar_volver", True).value))
            self.meta_explorar = None
            self.t_manual = -1e9           # ultima vez que lo manejaron (PS4 / teclado)
            self.manual_antes = False
            self.guardian = {}             # /go2/guardian_estado (pausa, acostado, parado_por...)
            self.t_guardian = None
            # 30/10: las PISADAS (borrar lo que queda debajo del cuerpo) solo con el SLAM sano: con la pose corrida el
            # "cuerpo" cae encima de paredes REALES y se borraban 5 minutos del mapa del planificador y del freno
            self.mapa_ok = True
            self.t_mapa_ok = None
            self.n_pisar_salteado = 0
            from std_msgs.msg import Bool
            self.create_subscription(Bool, "/go2/mapa_ok", self.cb_mapa_ok, 10)
            self.create_service(Trigger, "/go2/explorar", self.srv_explorar)
            self.create_service(Trigger, "/go2/explorar_parar", self.srv_explorar_parar)
            self.cli_mapa = self.create_client(Trigger, "/go2/guardar_mapa")
            from sensor_msgs.msg import Joy
            self.pub_joy = self.create_publisher(Joy, "/joy", 5)
            self.pub_meta = self.create_publisher(PointStamped, "/goal_point", 5)
            self.pub_fronteras = self.create_publisher(PointCloud2, "/go2/fronteras", 2)
            self.create_subscription(Joy, "/joy", self.cb_joy, 10)
            self.create_subscription(String, "/go2/guardian_estado", self.cb_guardian, 5)
            # 25/11: cuando go2_aruco TERMINA un puesto (docking / escalera / salir; bien o mal) la meta que lo llevo hasta
            # alli se borra: el 25/11 16:11 el docking fallo dentro de la caja, la meta seguia a 1 m y el planificador lo
            # saco 25 cm en reversa para 'girar'
            self.aruco_en_curso = None
            self.t_meta_nueva = -1e9
            self.create_subscription(String, "/go2/aruco", self.cb_aruco, 5)
            self.create_timer(1.0, self.publicar_grilla)
            self.odom = None
            self.terreno = None
            self.pub_way = self.create_publisher(PointStamped, "/way_point", 5)
            self.pub_far = self.create_publisher(PointStamped, "/far_goal", 5)
            self.pub_est = self.create_publisher(String, "/go2/metas_estado", 5)
            # para el guardian (5 Hz): distancia a la meta y si llego -> frena al llegar y se queda quieto
            self.pub_llegada = self.create_publisher(String, "/go2/llegada", 5)
            # la pose sale a miles por segundo: se guarda cruda y se lee cuando hace falta
            self.create_subscription(Odometry, "/state_estimation", self.cb_odom, qos_profile_sensor_data, raw=True)
            self.create_subscription(PointCloud2, "/terrain_map", self.cb_terreno, 2)
            if self.usar_rayos:
                self.create_subscription(PointCloud2, "/registered_scan", self.cb_nube, qos_profile_sensor_data)
            self.create_subscription(PointStamped, "/goal_point", self.cb_meta, 5)
            self.create_subscription(PointStamped, "/far_way_point", self.cb_far, 5)
            # SLAM reiniciado (go2v2 slam-reset): la meta vieja esta en el mapa viejo -> se olvida
            from std_msgs.msg import Empty
            self.create_subscription(Empty, "/reset_visibility_graph", self.cb_reset, 5)
            self.create_timer(0.2, self.paso)
            self.create_timer(0.5, self.estado)
            self.pos = None
            if self.propio:
                self.get_logger().info("go2_metas: planificador PROPIO (A*, ruta en /go2/ruta); FAR no se usa")
            else:
                self.get_logger().info("go2_metas: metas a menos de %.1f m con la linea libre van DIRECTO; "
                                       "el resto, con FAR" % self.m.directo_max)

        def t(self):
            return self.get_clock().now().nanoseconds * 1e-9

        def foto_ruta(self, pos, motivo):
            """Guarda ~/.go2_v2/rutas/ruta_FECHA.png (lo que vio el A*) y dice largo, cuanto va por zona sin mapear y el
            paso mas angosto. Para entender rutas raras ('se fue por otro lado: penso que no cabia por la puerta')."""
            try:
                from . import ruta as RU
                import datetime
                c = self.mp.camino
                r = RU.resumen_ruta(self.grilla, c) if c else None
                os.makedirs(self.dir_rutas, exist_ok=True)
                f = os.path.join(self.dir_rutas, "ruta_%s.png" % datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3])
                with open(f, "wb") as fh:
                    fh.write(RU.foto_ruta(self.grilla, pos, self.mp.meta, c))
                viejas = sorted(x for x in os.listdir(self.dir_rutas) if x.startswith("ruta_") and x.endswith(".png"))
                for x in viejas[:-40]:
                    os.remove(os.path.join(self.dir_rutas, x))
                if r is None:
                    txt = "SIN RUTA a la meta"
                else:
                    txt = "%.1f m, %.1f m por zona SIN MAPEAR, paso mas angosto %s" % (
                        r["largo"], r["sin_mapear"],
                        "-" if r["angosto"] is None else "%.0f cm del centro de la ruta a lo solido (en %.1f, %.1f)"
                        % (100 * r["angosto"], r["angosto_xy"][0], r["angosto_xy"][1]))
                self.get_logger().info("ruta (%s): %s; radio %.0f cm. Foto: %s" % (
                    motivo, txt, 100 * self.grilla.radio, f.replace(os.path.expanduser("~"), "~")))
            except Exception as e:      # noqa: BLE001  (el diagnostico nunca tira abajo las metas)
                self.get_logger().warn("foto de la ruta: %s" % e, throttle_duration_sec=30.0)

        def revisar_huella(self):
            # 09/11: un valor raro en medidas_robot.py nunca puede tumbar el nodo (si se cae, el perro no se mueve)
            try:
                self._revisar_huella()
            except Exception as e:  # noqa: BLE001
                self.get_logger().error('medidas_robot.py / huella: no pude aplicar (%s: %s); sigo con lo de antes'
                                        % (type(e).__name__, e))

        def _revisar_huella(self):
            p = self.vigia_huella.cambio()
            for av in self.vigia_huella.avisos:
                self.get_logger().warn(av)
            self.vigia_huella.avisos = []
            if p is None:
                return
            r = float(p["ruta_radio"]) if p.get("_cuerpo") else self.radio_param
            med = p.get("_medidas", {})
            self.grilla.poner(radio=r, margen=float(med.get("RUTA_MARGEN_CENTRO", self.base_med["RUTA_MARGEN_CENTRO"])),
                              min_puntos=int(med.get("RUTA_MIN_PUNTOS", self.base_med["RUTA_MIN_PUNTOS"])))
            self.get_logger().info("ruta (A*): radio %.1f cm -> pasa huecos de ~%.0f cm o mas (%s)" % (
                100 * r, 100 * (2 * r + 0.10), p["_texto"] if p.get("_cuerpo") else "sin huella: radio de antes"))

        def cb_odom(self, raw):
            self.odom = raw
            self.odom_ult = raw

        def cb_nube(self, m):
            """01/11 (3): la nube de AHORA (marco del mapa) con el L1 de ahora: sus puntos de piso son los rayos que borran
            (ruta.Grilla.cruzadas). Solo lo que esta cerca del piso (> 20 cm debajo del L1) y a menos de 4 m."""
            n = m.width * m.height
            campos = {f.name: f.offset for f in m.fields}
            if n == 0 or self.odom_ult is None or not all(c in campos for c in "xyz"):
                return
            try:
                p = deserialize_message(self.odom_ult, Odometry).pose.pose.position
                o = (float(p.x), float(p.y), float(p.z))
                xyz, _ = xyz_de_nube(m.data, n, m.point_step, [campos[c] for c in ("x", "y", "z")])
            except Exception:       # noqa: BLE001  (los rayos son un extra: nunca tiran abajo metas)
                return
            xyz = xyz[(xyz[:, 2] < o[2] - 0.2) & ((xyz[:, 0] - o[0]) ** 2 + (xyz[:, 1] - o[1]) ** 2 < 16.0)]
            self.rayos = (self.rayos + [(o, xyz)])[-4:]

        def cb_terreno(self, m):
            """Saca los fantasmas pisados y lo pasa al planificador local (en el momento: es su entrada)."""
            n = m.width * m.height
            campos = {f.name: f.offset for f in m.fields}
            if n == 0 or "intensity" not in campos or self.grilla.pisadas is None:
                self.pub_terreno.publish(m)
                return
            xyz, crudo = xyz_de_nube(m.data, n, m.point_step, [campos[c] for c in ("x", "y", "z")])
            o = campos["intensity"]
            h = np.ascontiguousarray(crudo[:, o:o + 4]).view(np.float32)[:, 0]
            p = np.c_[xyz, h]
            ok = self.grilla.filtrar_pisadas(p)
            if ok.all():
                self.pub_terreno.publish(m)
            else:
                self.n_borrados += int((~ok).sum())
                import array
                out = PointCloud2()
                out.header = m.header
                out.height, out.width = 1, int(ok.sum())
                out.fields = m.fields
                out.is_bigendian = m.is_bigendian
                out.point_step = m.point_step
                out.row_step = m.point_step * out.width
                out.is_dense = m.is_dense
                buf = array.array("B")
                buf.frombytes(crudo[ok].tobytes())
                out.data = buf
                self.pub_terreno.publish(out)
            self.nube = p[ok & (p[:, 3] < 1.49)]       # sin las 'paredes sin datos' pegadas al perro
            if self.pos is not None:                   # lo de cerca, sin filtrar: para 'pisar'
                cerca = np.hypot(p[:, 0] - self.pos[0], p[:, 1] - self.pos[1]) < 0.8
                self.crudo = p[cerca & (p[:, 3] < 1.49)]

        def srv_guardar(self, _req, res):
            os.makedirs(self.carpeta, exist_ok=True)
            import datetime
            nombre = os.path.join(self.carpeta, "grilla_%s.npz" % datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
            self.grilla.guardar(nombre)
            import shutil
            shutil.copy(nombre, os.path.join(self.carpeta, "grilla_ultima.npz"))
            res.success, res.message = True, "mapa de rutas guardado: %s (y grilla_ultima.npz)" % nombre
            self.get_logger().info(res.message)
            return res

        class _Res(object):
            success, message = False, ""

        def srv_explorar(self, _req, res):
            if not self.propio:
                res.success, res.message = False, "explorar necesita el planificador propio (planificador:=propio)"
                return res
            self.ex.empezar(self.t(), self.pos)
            res.success, res.message = True, ("explorando: va solo a lo que no conoce; al terminar guarda el mapa y "
                                              "vuelve al inicio. Cortar: go2v2 explorar parar (o una meta en RViz)")
            return res

        def srv_explorar_parar(self, _req, res):
            self.cortar_exploracion("parada")
            res.success, res.message = True, "exploracion parada (el mapa sigue armado: go2v2 mapa lo guarda)"
            return res

        def cortar_exploracion(self, motivo):
            if not self.ex.activo:
                return
            self.ex.parar(motivo)
            self.meta_explorar = None
            self.mp.meta, self.mp.modo, self.mp.camino = None, None, None
            if self.pos is not None:                     # el planificador local: quieto donde esta
                self.publicar([("way", self.pos)])

        def cb_aruco(self, m):
            try:
                ec = (json.loads(m.data) or {}).get("en_curso")
            except (ValueError, AttributeError):
                return
            antes, self.aruco_en_curso = self.aruco_en_curso, ec
            # (una meta recien puesta no: al salir de la caja go2_aruco manda la meta pendiente justo al terminar)
            if antes and not ec and (self.mp.meta is not None or self.m.meta is not None) and \
                    time.monotonic() - self.t_meta_nueva > 2.0:
                self.m.meta, self.m.modo = None, None
                self.mp.meta, self.mp.modo, self.mp.camino = None, None, None
                if self.pos is not None:                 # el planificador local: quieto donde esta
                    self.publicar([("way", self.pos)])
                self.get_logger().warn("go2_aruco termino %s: borro la meta (quieto aca)" % antes.get("puesto", "el puesto"))

        def cb_guardian(self, m):
            try:
                self.guardian = json.loads(m.data)
                self.t_guardian = self.t()
            except ValueError:
                pass

        def cb_mapa_ok(self, m):
            self.mapa_ok = bool(m.data)
            self.t_mapa_ok = self.t()

        def slam_sano(self):
            """Se puede confiar en que la pose esta donde dice (para borrar lo que queda debajo del cuerpo)."""
            g = self.guardian
            if any(g.get(k) for k in ("salto", "incoherente", "slam_dudoso", "slam_corrido", "deriva")):
                return False
            if self.t_guardian is not None and self.t() - self.t_guardian > 2.0:
                return False                        # el guardian se callo: no se sabe
            if self.t_mapa_ok is not None and self.t() - self.t_mapa_ok < 1.0 and not self.mapa_ok:
                return False                        # golpe / caida (go2_patas)
            return True

        def detenido(self):
            g = self.guardian
            return bool(g.get("pausa") or g.get("acostado") or g.get("bloqueado") or g.get("parado_por"))

        def cb_joy(self, m):
            ejes = list(m.axes)
            if m.header.frame_id == "go2v2":
                # 'go2v2 parar' (joystick suelto desde la terminal) corta la exploracion; el nuestro no
                if self.ex.activo and len(ejes) > 2 and ejes[2] == 0.0:
                    self.cortar_exploracion("cortada (go2v2 parar)")
                return
            if m.header.frame_id in ("goalpoint_tool", "waypoint_tool", "teleop_panel"):
                return
            # PS4 (ya mapeado por go2_ps4) o teclado: si mueve algo, lo estan manejando
            if any(abs(a) > 0.12 for i, a in enumerate(ejes) if i in (0, 3, 4)) or \
                    (len(ejes) > 5 and ejes[5] < -0.1):
                self.t_manual = self.t()

        def mandar_meta_explorar(self, p):
            from .herramientas import joy_navegar
            self.meta_explorar = (p[0], p[1])
            meta = (p[0], p[1], self.pos[2] if self.pos else 0.0)
            self.mp.nueva_meta(meta, self.t())          # ya (si no, el 'llego' de la anterior contaria)
            st = self.get_clock().now().to_msg()
            j = joy_navegar()                            # modo autonomo de CMU (como el boton de RViz)
            j.header.stamp = st
            self.pub_joy.publish(j)
            msg = PointStamped()
            msg.header.stamp = st
            msg.header.frame_id = "map"
            msg.point.x, msg.point.y, msg.point.z = float(meta[0]), float(meta[1]), float(meta[2])
            self.pub_meta.publish(msg)                   # para verla en RViz (y el guardian la toma como orden)

        def guardar_todo(self, texto):
            self.get_logger().warn(texto)
            self.get_logger().warn(self.srv_guardar(None, self._Res()).message)
            from std_srvs.srv import Trigger
            if self.cli_mapa.service_is_ready():
                self.cli_mapa.call_async(Trigger.Request())
                self.get_logger().warn("nube 3D (.pcd) guardada en ~/.go2_v2/mapas")

        def paso_explorar(self):
            if not (self.propio and self.ex.activo):
                if self.ex.candidatas or getattr(self, "fronteras_vistas", False):
                    self.ex.candidatas = []
                    self.fronteras_vistas = False
                    self.publicar_fronteras()            # que no queden en RViz
                return
            t = self.t()
            manual = t - self.t_manual < 3.0
            if self.manual_antes and not manual and self.ex.objetivo is not None:
                self.get_logger().info("explorar: soltaron el control, sigo a (%.1f, %.1f)" % self.ex.objetivo)
                self.mandar_meta_explorar(self.ex.objetivo)   # el control saco a CMU del modo autonomo
            self.manual_antes = manual
            for tipo, p in self.ex.paso(t, self.pos, self.yaw, self.mp.modo, self.detenido(), manual):
                if tipo == "meta":
                    self.get_logger().info("explorar: voy a (%.1f, %.1f), %d bordes a la vista"
                                           % (p[0], p[1], self.ex.n_fronteras))
                    self.mandar_meta_explorar(p)
                elif tipo == "fin":
                    self.guardar_todo("EXPLORACION: " + p)
                elif tipo == "en_casa":
                    self.guardar_todo("EXPLORACION: " + p)
                    self.meta_explorar = None
            self.publicar_fronteras()
            self.fronteras_vistas = True

        def publicar_fronteras(self):
            """Los bordes candidatos, para verlos en RViz (display Fronteras)."""
            pts = np.array([(x, y, (self.pos[2] - 0.3) if self.pos else 0.0, 1.0) for x, y in self.ex.candidatas],
                           np.float32).reshape(-1, 4)
            nube = PointCloud2()
            nube.header.stamp = self.get_clock().now().to_msg()
            nube.header.frame_id = "map"
            nube.height, nube.width = 1, len(pts)
            from sensor_msgs.msg import PointField
            nube.fields = [PointField(name=k, offset=4 * i, datatype=7, count=1)
                           for i, k in enumerate(("x", "y", "z", "intensity"))]
            nube.is_bigendian = False
            nube.point_step, nube.row_step, nube.is_dense = 16, 16 * len(pts), True
            import array
            buf = array.array("B")
            buf.frombytes(pts.tobytes())
            nube.data = buf
            self.pub_fronteras.publish(nube)

        def srv_olvidar(self, _req, res):
            self.grilla.olvidar_pisadas()
            res.success, res.message = True, "pisadas olvidadas"
            return res

        def publicar_grilla(self):
            """La grilla del planificador en RViz (16x16 m alrededor del perro): negro = obstaculo."""
            if self.pos is None:
                return
            g = self.grilla
            ci, cj = g.celda(self.pos[0], self.pos[1])
            r = int(8.0 / g.res)
            i0, j0 = max(0, ci - r), max(0, cj - r)
            i1, j1 = min(g.n, ci + r), min(g.n, cj + r)
            sub = g.c[i0:i1, j0:j1]
            # negro = obstaculo, gris = escalera (A* puede pasar; la baja/sube go2_escaleras)
            val = np.where(sub == 1, 100, np.where(sub == 0, 0, np.where(sub == 2, 60, -1))).astype(np.int8)
            m = self.OccupancyGrid()
            m.header.stamp = self.get_clock().now().to_msg()
            m.header.frame_id = "map"
            m.info.resolution = float(g.res)
            m.info.width, m.info.height = int(i1 - i0), int(j1 - j0)
            x0, y0 = g.centro(i0, j0)
            m.info.origin.position.x = float(x0 - g.res / 2)
            m.info.origin.position.y = float(y0 - g.res / 2)
            m.info.origin.position.z = float(self.pos[2]) - 0.35
            m.info.origin.orientation.w = 1.0
            m.data = val.T.reshape(-1).tolist()        # OccupancyGrid: fila = y, columna = x
            self.pub_grilla.publish(m)

        def leer_pos(self):
            if self.odom is not None:
                o = deserialize_message(self.odom, Odometry)
                self.odom = None
                p, q = o.pose.pose.position, o.pose.pose.orientation
                yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                # centro del cuerpo (el L1 va adelante), como lo calcula CMU
                self.pos = (p.x - math.cos(yaw) * self.sensor_x, p.y - math.sin(yaw) * self.sensor_x, p.z)
                self.yaw = yaw
            return self.pos

        def nube_terreno(self):
            p, self.nube = self.nube, None
            return p

        def actualizar_grilla(self, pos):
            # 09/11 noche: explorando, la escalera bloquea el A* (un solo piso); al terminar vuelve a ser cruzable
            if getattr(self, "esc_bloq", None) != self.ex.activo and hasattr(self.grilla, "poner"):
                self.grilla.poner(escalera_bloquea=self.ex.activo)
                self.esc_bloq = self.ex.activo
            p = self.nube_terreno()
            if p is None or pos is None:
                return
            cerca = p[(np.hypot(p[:, 0] - pos[0], p[:, 1] - pos[1]) < 1.2) & (p[:, 3] < 0.1)]
            piso = float(np.median(cerca[:, 2])) if len(cerca) > 20 else pos[2] - 0.35
            # 01/11: con la pose del L1 la grilla solo borra lo que el L1 PUEDE ver (las paredes que quedan al costado, atras o
            # pegadas a la nariz ya no se borran: el A* las atravesaba). pos = centro del cuerpo, pos[2] = z del L1
            vision = (pos[0] + self.sensor_x * math.cos(self.yaw), pos[1] + self.sensor_x * math.sin(self.yaw), pos[2],
                      self.yaw) if self.usar_vision else None
            rayos, self.rayos = self.rayos, []
            if rayos and self.slam_sano():
                rayos = [(o, q[np.abs(q[:, 2] - piso) < 0.06]) for o, q in rayos]   # solo el PISO de este piso
            else:
                rayos = None
            self.grilla.actualizar(p, piso, self.t(), vision=vision, rayos=rayos)
            for c in self.grilla.cambios:
                self.get_logger().warn("PISO: cambie de la grilla %d a la %d (piso a z=%.2f m)" % c[1:])
            self.grilla.cambios = []

        def obstaculos(self):
            p = self.nube
            if p is None:
                return np.zeros((0, 2))
            return p[p[:, 3] > self.altura, :2]

        def publicar(self, salida):
            for tipo, p in salida:
                msg = PointStamped()
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.header.frame_id = "map"
                msg.point.x, msg.point.y, msg.point.z = float(p[0]), float(p[1]), float(p[2])
                (self.pub_way if tipo == "way" else self.pub_far).publish(msg)

        def cb_meta(self, m):
            meta = (m.point.x, m.point.y, m.point.z)
            self.t_meta_nueva = time.monotonic()
            if self.ex.activo:
                if self.meta_explorar is not None and \
                        math.hypot(meta[0] - self.meta_explorar[0], meta[1] - self.meta_explorar[1]) < 0.05:
                    return                               # la que mando la exploracion: ya esta puesta
                self.cortar_exploracion("cortada: meta nueva desde RViz/terminal")
            if self.propio:
                self.mp.nueva_meta(meta, self.t())
                self.get_logger().info("meta (%.2f, %.2f): planificador propio" % (meta[0], meta[1]))
                self.foto_pend, self.foto_sin_ruta = "meta", False
                return
            self.publicar(self.m.nueva_meta(meta, self.leer_pos(), self.obstaculos(), self.t()))
            self.get_logger().info("meta (%.2f, %.2f): voy %s" % (meta[0], meta[1], self.m.modo.upper()))

        def cb_reset(self, _m):
            self.cortar_exploracion("cortada: SLAM reiniciado (el mapa empieza de cero)")
            self.m.meta, self.m.modo = None, None
            self.mp.meta, self.mp.modo, self.mp.camino = None, None, None
            self.grilla.reiniciar()
            self.pos = None

        def cb_far(self, m):
            self.publicar(self.m.way_de_far((m.point.x, m.point.y, m.point.z), self.t()))

        def paso(self):
            self.paso_explorar()
            for a in self.ex.avisos:
                self.get_logger().warn(a)
            self.ex.avisos = []
            pos = self.leer_pos()
            if pos is not None and self.slam_sano():
                # por donde pasa el cuerpo no hay nada solido: si el mapa dice que si, era un fantasma
                nuevos = self.grilla.pisar(pos[0], pos[1], self.yaw, nube=self.crudo)
                self.n_confirmados += nuevos
            elif pos is not None:
                self.n_pisar_salteado += 1
            if self.propio:
                self.actualizar_grilla(pos)
                parcial_antes = self.mp.parcial_avisado
                self.publicar(self.mp.paso(pos, self.t(), self.yaw))
                self.llegada()
                for a in self.mp.avisos:
                    self.get_logger().warn(a)
                self.mp.avisos = []
                # 31/10 noche: la FOTO de lo que vio el A* (meta nueva, o cuando no llega a la meta / no hay ruta)
                if self.mp.parcial_avisado and not parcial_antes:
                    self.foto_pend = "no llega a la meta"
                elif self.mp.modo == "sin_ruta" and self.foto_pend is None and not self.foto_sin_ruta:
                    self.foto_pend, self.foto_sin_ruta = "sin ruta", True
                if self.foto_pend and pos is not None and self.mp.meta is not None and \
                        (self.mp.camino or self.mp.modo in ("sin_ruta", "llego")):
                    self.foto_ruta(pos, self.foto_pend)
                    self.foto_pend = None
                # 09/11 (Korhan): al llegar (o sin meta / sin ruta) la linea morada de RViz se BORRA (un Path vacio, una vez)
                if not (self.mp.camino and self.mp.modo == "propio"):
                    if getattr(self, "ruta_visible", False):
                        r = self.Path()
                        r.header.stamp = self.get_clock().now().to_msg()
                        r.header.frame_id = "map"
                        self.pub_ruta.publish(r)
                        self.ruta_visible = False
                if self.mp.camino and self.mp.modo == "propio":
                    self.ruta_visible = True
                    from geometry_msgs.msg import PoseStamped
                    r = self.Path()
                    r.header.stamp = self.get_clock().now().to_msg()
                    r.header.frame_id = "map"
                    for x, y in self.mp.camino:
                        ps = PoseStamped()
                        ps.header = r.header
                        ps.pose.position.x, ps.pose.position.y = float(x), float(y)
                        ps.pose.position.z = float(pos[2]) - 0.3 if pos else 0.0
                        r.poses.append(ps)
                    self.pub_ruta.publish(r)
                return
            antes = self.m.modo
            pos = self.leer_pos()
            obs = self.obstaculos() if self.m.meta is not None else np.zeros((0, 2))
            self.publicar(self.m.paso(pos, obs, self.t()))
            for a in self.m.avisos:
                self.get_logger().warn(a)
            self.m.avisos = []
            if self.m.modo != antes and antes is not None:
                self.get_logger().info("meta: cambio a %s" % self.m.modo.upper())

        def llegada(self):
            m = self.mp
            d = {"d": None, "llego": False}
            if m.meta is not None and self.pos is not None and m.modo != "sin_ruta":
                d["d"] = round(math.hypot(m.meta[0] - self.pos[0], m.meta[1] - self.pos[1]), 3)
                d["llego"] = m.modo == "llego"
            self.pub_llegada.publish(String(data=json.dumps(d)))

        def estado(self):
            m = self.mp if self.propio else self.m
            d = {"planificador": "propio" if self.propio else "far", "modo": m.modo, "meta": m.meta}
            if m.meta is not None and self.pos is not None:
                d["distancia"] = round(math.hypot(m.meta[0] - self.pos[0], m.meta[1] - self.pos[1]), 2)
            d["fantasmas_pisados_borrados"] = self.n_borrados
            d["pisadas_salteadas_slam_dudoso"] = self.n_pisar_salteado
            d["celdas_fantasma"] = int(self.grilla.fantasmas.sum())
            d["explorando"] = self.ex.activo
            if self.ex.activo:
                d["explorar"] = {"objetivo": self.ex.objetivo, "volviendo": self.ex.volviendo,
                                 "bordes": self.ex.n_fronteras, "visitados": self.ex.visitadas,
                                 "salteados": len(self.ex.lista_negra), "celdas": self.ex.diag,
                                 "minutos": round((self.t() - self.ex.t0) / 60.0, 1)}
            self.n_borrados = 0
            if self.propio and self.mp.camino:
                from .ruta import largo
                d["ruta_m"] = round(largo(self.mp.camino), 2)
            self.pub_est.publish(String(data=json.dumps(d)))

    rclpy.init()
    n = Nodo()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
