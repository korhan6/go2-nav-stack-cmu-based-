"""go2_sensores: la nube y la IMU del L1 en el marco 'body' que usa Point-LIO.

Reemplaza a transform_everything.py del stack de CMU, con la MISMA cuenta para la nube (go2_v2/
transformacion.py, probada contra la original en pruebas/prueba_transformacion.py) pero:
  * vectorizada: ~1 ms por nube (la original iba punto por punto en Python: en una laptop sumaba
    mas de 1 s de demora a todo el sistema; CMU lo cuenta en su README);
  * desfase de relojes (laptop - perro) medido BIEN: el minimo de (llegada - sello) durante el
    primer segundo, con la nube y la IMU (la original usaba la 1a nube sola: si esa llegaba tarde,
    todo quedaba corrido). Nada sale hasta tenerlo (la original mandaba las primeras IMU con la
    hora del perro y despues saltaba ~3 s);
  * sellos siempre crecientes: una IMU o nube repetida/atrasada se descarta (Point-LIO, si ve una
    que va para atras, borra todo su buffer: "loop back, clear buffer");
  * avisa si el reloj del perro salta (perro reiniciado): hay que relanzar;
  * se suscribe "best effort" (sirve tanto si el perro publica confiable como si no);
  * publica su estado (/go2/sensores_estado, JSON 1 Hz): Hz, puntos, demora, ms por nube, NIVEL.

NIVELACION (27/10). CMU le pasa a Point-LIO la IMU sin aceleracion y con gravedad [0,0,0]: el "arriba" del
mapa es la postura del primer instante (medido: mapas inclinados 5-8 grados, picos de 28 en la escalera).
  * el giro del L1 va al cuerpo con la ROTACION calibrada (la IMU del L1 esta ~15 grados torcida en los ejes
    de CMU; sus "proyecciones" solo arreglaban el rumbo girando en el piso: en la escalera el cabeceo se
    mezclaba con los otros ejes);
  * nivelar:=inicio (por defecto): Point-LIO arranca con el mapa alineado a la GRAVEDAD de verdad (la vertical
    de la IMU del cuerpo del Go2, /lowstate; de respaldo el acelerometro del L1 alineado), con gravity_align.
    La aceleracion va con modulo minimo (EPS: solo la direccion), asi la dinamica de Point-LIO queda igual a
    la de CMU (probado con la grabacion crudo_2: la de 'gravedad completa' se desarmaba en los giros);
  * nivelar:=gravedad: la gravedad completa todo el tiempo (experimental: en la grabacion se desarmo);
  * nivelar:=no: exactamente lo de antes (CMU);
  * hasta decidir la fuente no sale IMU (Point-LIO toma la vertical inicial de las primeras muestras);
  * /go2/sensores_estado -> "nivel": fuente, roll/pitch del cuerpo, cuanto esta inclinado el MAPA respecto de
    la gravedad. Si se inclina (deriva), con el perro PARADO y quieto: 'go2v2 slam-reset' lo vuelve a nivelar.

30/10 (FAST-LIO):
  * la nube sigue saliendo igual (/utlidar/transformed_cloud); FAST-LIO la usa con la IMU del CUERPO (go2_patas).
  * el desfase de relojes ya no queda FIJO desde el primer segundo: se SIGUE (relojes.RelojMin). El reloj del perro y
    el de la laptop se corren decenas de ms cada 10 minutos, y la nube tiene que quedar en la misma linea de tiempo
    que la IMU del cuerpo (que sigue al reloj de la laptop).
  * la "rotacion de 57 grados" (~/.go2_v2/imu_rot.yaml) ya NO se usa por defecto (usar_rot_medida:=true la vuelve a
    usar) ni se mide sola (medir_giro:=true): se media sin alinear el tiempo de las dos IMU y un atraso de 40-60 ms
    la inventa (pruebas/prueba_patas.py). go2_patas mide ahora atraso y rotacion bien, como diagnostico.

Entradas:  /utlidar/cloud (PointCloud2, marco del L1, reloj del perro), /utlidar/imu (Imu, ~250 Hz),
           /lowstate y /lf/lowstate (unitree_go/LowState: la IMU del cuerpo), /state_estimation (diagnostico)
Salidas:   /utlidar/transformed_cloud, /utlidar/transformed_imu (giro + gravedad; con nivelar:=false giro y
           aceleracion en cero, como CMU), /utlidar/transformed_raw_imu (completa), /go2/arriba (31/10 tarde:
           Vector3Stamped, la vertical de la IMU del cuerpo en ejes 'body', ~100 Hz: FAST-LIO la usa con go2.arriba)
Calibracion: ~/Desktop/imu_calib_data.yaml ('go2v2 calibrar').
"""
import array
import json
import math
import os
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import Vector3Stamped
from sensor_msgs.msg import Imu, PointCloud2
from std_msgs.msg import String

from . import calib_giro as CG
from . import gravedad as GR
from . import transformacion as T
from . import transformacion as L      # 31/10: la limpieza (ventana_tiempo, Reflejos) vive en transformacion.py
from .relojes import RelojMin

try:
    from . import autocalib as AC
except ImportError:          # (un modulo nuevo sin 'go2v2 instalar': sigue sin autocalibracion)
    AC = None

FLOAT32 = 7
EPS = 0.001         # m/s^2: modulo de la "gravedad" en modo 'inicio' (igual que gravity en go2_v2.launch)


def modo_nivel(v):
    v = str(v).strip().lower()
    if v in ("true", "1", "si", "inicio", "yes"):
        return "inicio"
    if v in ("gravedad", "completa"):
        return "gravedad"
    return "no"


class Sensores(Node):
    def __init__(self):
        super().__init__("go2_sensores")
        P = self.declare_parameter
        ruta = os.path.expanduser(P("calibracion", "~/Desktop/imu_calib_data.yaml").value)
        # la rotacion de la IMU del L1 MEDIDA contra la del cuerpo (la mide este nodo: ver calib_giro.py)
        self.ruta_rot = os.path.expanduser(P("rotacion_giro", "~/.go2_v2/imu_rot.yaml").value)
        # 31/10: la rotacion de la IMU del L1 ES real (~122 grados en z respecto de la nube; medida 3 veces, ver
        # transformacion.ROT_IMU_L1). Si hay una medida en imu_rot.yaml se usa esa; si no, la de transformacion.py
        self.usar_rot = bool(P("usar_rot_medida", True).value)
        self.calib, cargada = T.leer_calibracion(ruta, self.ruta_rot if self.usar_rot else None)
        # la caja del propio perro llega hasta 'caja_adelante' m delante del L1 (ver transformacion.py)
        self.caja_adelante = float(P("caja_adelante", 0.05).value)
        # 31/10: limpieza de la nube antes del SLAM (limpieza.py): hora de cada punto y reflejos del piso
        self.limpiar = bool(P("limpiar", True).value)
        # 05/11 (prueba): tiempo_al_reves = el 'time' de cada punto se da vuelta dentro del barrido (t -> tmax - t). Para
        # probar si el L1 numera los puntos al reves de como FAST-LIO endereza la nube (sin enderezar el sobre-giro baja a la
        # mitad). Solo para reprocesar; false = normal
        self.tiempo_al_reves = bool(P("tiempo_al_reves", False).value)
        self.barrido_max = float(P("barrido_max_s", 0.15).value)
        self.barrido_largo = float(P("barrido_largo_s", 0.11).value)
        self.reflejos = None
        if self.limpiar and bool(P("reflejos", True).value):
            self.reflejos = L.Reflejos(desde=float(P("reflejos_desde", 1.2).value),
                                       margen=float(P("reflejos_margen", 0.06).value))
        self._tt = None
        self._sin_perro = None
        # 30/10 noche: la calibracion del L1 contra el cuerpo ('go2v2 calibrar-lidar'): montaje real y sesgo del rango
        self.calib_lidar = None
        from . import calib_lidar as CL
        ruta_cl = os.path.expanduser(str(P("calib_lidar", "~/.go2_v2/calib_lidar.yaml").value))
        if bool(P("usar_calib_lidar", True).value):
            self.calib_lidar = CL.leer(ruta_cl)
            if self.calib_lidar is not None:
                T.fijar_calibracion(CL.matriz_correccion(self.calib_lidar), self.calib_lidar["sesgo"])
                T.fijar_tabla_rango(self.calib_lidar.get("tabla"))
                if self.calib_lidar.get("tabla"):
                    self.get_logger().warn("rango del L1 corregido segun la distancia (calibrar-ancho, L): %s" % ", ".join(
                        "%.0f cm %+.1f" % (100 * r, 100 * c) for r, c in sorted(self.calib_lidar["tabla"])))
                if self.calib_lidar.get("tabla_descartada"):
                    self.get_logger().error("rango del L1: DESCARTO de %s %s (no creible: el L1 no se equivoca tanto; medido "
                                            "contra otra cosa?). Se borra del archivo con la proxima L de calibrar-ancho" % (
                                                ruta_cl, ", ".join("%.0f cm %+.1f" % (100 * r, 100 * c)
                                                                   for r, c in self.calib_lidar["tabla_descartada"])))
                self.get_logger().warn("calibracion del L1 (%s): montaje corregido rolido %.2f, cabeceo %.2f, rumbo %.2f "
                                       "grados; sesgo del rango %.1f cm"
                                       % (ruta_cl, self.calib_lidar["roll"], self.calib_lidar["pitch"],
                                          self.calib_lidar["yaw"], 100 * self.calib_lidar["sesgo"]))
            else:
                self.get_logger().info("sin calibracion del L1 (%s): el montaje nominal del URDF. 'go2v2 calibrar-lidar' "
                                       "lo mide" % ruta_cl)
        # 31/10 22:45: lo que se aplica de verdad (la tecla L de calibrar-ancho invierte con ESTO, no con el archivo)
        try:
            CL.escribir_en_uso(ruta_cl, T.SESGO_RANGO,
                               (self.calib_lidar or {}).get("tabla") if T.TABLA_RANGO is not None else [])
        except Exception as e:
            self.get_logger().warn("no pude escribir %s: %s" % (CL.ruta_en_uso(ruta_cl), e))
        # 31/10: AUTOCALIBRACION EN VIVO (autocalib.py): la ROTACION de la IMU del L1 (corregida con lo que mide go2_patas
        # contra la IMU del cuerpo, /go2/autocalib_imu) y el MONTAJE del L1 (con el perro quieto: el piso que ve contra la
        # vertical de la IMU del cuerpo). Despacio y con topes: 6 grados de la rotacion medida 3 veces, 1.5 grados del
        # montaje de 'go2v2 calibrar-lidar'. Se guarda en ~/.go2_v2/autocalib_sensores.yaml y se carga al lanzar.
        self.R_corr_base = T.R_CORR.copy()
        self.rot_nominal = T.ROT_IMU_L1.copy()
        self.autocalib = bool(P("autocalib", True).value) and AC is not None
        self.ruta_ac = os.path.expanduser(str(P("autocalib_archivo", "~/.go2_v2/autocalib_sensores.yaml").value))
        self.montaje = None
        self.n_rot_corr = 0
        self.n_montaje_corr = 0
        self.quieto_patas = (False, -1e9)
        self.t_montaje = -1e9
        self.t_montaje_aplicado = -1e9
        self.t_ac_guardado = None
        self.ac_cambio = False
        self.rot_obj = None                      # hacia donde va la rotacion de la IMU del L1 (de a poco)
        self.rcorr_obj = None                    # hacia donde va el montaje (de a poco)
        # 01/11 noche (revision del SLAM): con el SLAM andando las rotaciones NO cambian. FAST-LIO supone FIJA la relacion
        # entre la IMU y la nube; la autocalibracion en vivo se la cambiaba debajo del mapa (en los logs: 0.3-0.7 grados
        # cada ~10 s, y justo despues de los giros, que es cuando mide). Se siguen midiendo y se GUARDAN: valen al relanzar.
        # autocalib_en_vivo:=true = como antes (se aplican de a poco mientras anda)
        self.ac_en_vivo = bool(P("autocalib_en_vivo", False).value)
        self.rot_guardar = None                  # medido y no aplicado (se guarda)
        self.rcorr_guardar = None
        self._t_rot = None
        self._t_rcorr = None
        self.ruta_leer = os.path.expanduser(str(P("autocalib_leer", "").value)) or self.ruta_ac   # 01/11 noche (reproceso)
        if self.autocalib:
            g = AC.leer(self.ruta_leer) or {}
            R = g.get("rot_imu")
            if isinstance(R, list) and len(R) == 9:
                R = AC.ortonormal(np.array(R).reshape(3, 3))
                if AC.angulo_grados(R @ self.rot_nominal.T) <= 6.0:
                    self.calib["rot_imu"] = R
                    self.get_logger().info("autocalibracion: rotacion de la IMU del L1 de %s (%.1f grados de la nominal)"
                                           % (self.ruta_ac, AC.angulo_grados(R @ self.rot_nominal.T)))
            Mc = g.get("montaje")
            if isinstance(Mc, list) and len(Mc) == 9:
                Mc = AC.ortonormal(np.array(Mc).reshape(3, 3))
                if AC.angulo_grados(Mc @ self.R_corr_base.T) <= 1.5:
                    T.fijar_calibracion(Mc, T.SESGO_RANGO)
                    self.get_logger().info("autocalibracion: montaje del L1 de %s (%.2f grados de calibrar-lidar)"
                                           % (self.ruta_ac, AC.angulo_grados(Mc @ self.R_corr_base.T)))
            self.montaje = AC.MontajePiso()
            from std_msgs.msg import Bool
            self.create_subscription(String, "/go2/autocalib_imu", self.cb_ac_imu, 5)
            self.create_subscription(Bool, "/go2/quieto", self.cb_quieto, 10)
        if cargada:
            self.get_logger().info("calibracion de la IMU cargada: %s" % ruta)
        else:
            self.get_logger().warn("SIN calibracion de la IMU (%s): uso los valores de CMU. "
                                   "Corre 'go2v2 calibrar' una vez (perro de pie)." % ruta)
        # 'nivelar' puede llegar como texto (gravedad/inicio) o como bool (true/false): tipo dinamico
        try:
            from rcl_interfaces.msg import ParameterDescriptor
            desc = ParameterDescriptor(dynamic_typing=True)
            self.modo = modo_nivel(P("nivelar", "inicio", desc).value)
        except (ImportError, TypeError):
            self.modo = modo_nivel(P("nivelar", "inicio").value)
        self.nivelar = self.modo != "no"
        self.grav = None
        if self.nivelar:
            self.grav = GR.Gravedad(fuente=str(P("fuente_gravedad", "go2").value),
                                    rot_cuerpo=self.calib["rot_cuerpo"],
                                    espera_s=float(P("espera_cuerpo_s", 3.0).value),
                                    edad_max=float(P("edad_max_cuerpo", 0.5).value),
                                    tau=float(P("tau_acel", 0.1).value))
            R = self.calib["rot_imu"]
            self.get_logger().info("NIVELADO (%s): vertical de %s para Point-LIO; IMU del L1 rotada %.1f grados (%s)"
                                   % (self.modo, "la IMU del cuerpo (/lowstate)" if self.grav.fuente == "go2" else "el L1",
                                      math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))),
                                      ("medida contra la IMU del cuerpo (%s)" % self.ruta_rot) if self.calib["rot_imu_medida"]
                                      else "deducida de las proyecciones de CMU: todavia sin medir, se mide sola caminando"))
            if self.modo == "gravedad" and not self.calib["rot_imu_medida"]:
                self.get_logger().error("nivelar:=gravedad SIN la rotacion medida de la IMU del L1 (%s): con la rotacion "
                                        "de CMU el SLAM se puede desarmar. Usa nivelar:=inicio hasta que se mida "
                                        "(camina unos minutos: go2_sensores la mide y la guarda)" % self.ruta_rot)
        else:
            self.get_logger().warn("SIN nivelar (nivelar:=no): Point-LIO como CMU, sin gravedad (el mapa se inclina)")
        # IMU: cada muestra cuenta (Point-LIO integra el giro) -> cola larga. Nube: la mas nueva ->
        # cola corta (si el nodo se atrasa, saltea nubes viejas en vez de procesarlas tarde)
        entrada = QoSProfile(depth=100, reliability=ReliabilityPolicy.BEST_EFFORT,
                             history=HistoryPolicy.KEEP_LAST)
        entrada_nube = QoSProfile(depth=4, reliability=ReliabilityPolicy.BEST_EFFORT,
                                  history=HistoryPolicy.KEEP_LAST)
        corta = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        self.pub_nube = self.create_publisher(PointCloud2, "/utlidar/transformed_cloud", 50)
        self.pub_imu = self.create_publisher(Imu, "/utlidar/transformed_imu", 50)
        self.pub_imu_raw = self.create_publisher(Imu, "/utlidar/transformed_raw_imu", 50)
        self.pub_est = self.create_publisher(String, "/go2/sensores_estado", 5)
        # 31/10 tarde: la vertical de la IMU del CUERPO para FAST-LIO (go2.arriba): la usa en cada barrido como medida de
        # la inclinacion, asi el mapa no se inclina en los giros rapidos (sesion 20261031_214749: de 2.5 a 6 grados en un
        # giro de 75 grados/s). Ejes 'body' (los de /utlidar/transformed_raw_imu), hora de llegada (la de la nube)
        self.pub_arriba = None
        if bool(P("publicar_arriba", True).value):
            self.pub_arriba = self.create_publisher(Vector3Stamped, "/go2/arriba", 20)
        self.create_subscription(Imu, P("topico_imu", "/utlidar/imu").value, self.cb_imu, entrada)
        self.create_subscription(PointCloud2, P("topico_nube", "/utlidar/cloud").value, self.cb_nube, entrada_nube)
        self.t_cuerpo_proc = -1e9
        self.n_cuerpo = 0
        self.n_cuerpo_malos = 0
        # medicion continua de la rotacion de la IMU del L1 contra la IMU del cuerpo (calib_giro.py)
        self.medir_giro = bool(P("medir_giro", False).value)    # 30/10: apagado (ver arriba); go2_patas lo mide bien
        self.cg = CG.CalibGiro()
        # sesgo del giro del L1 medido cada vez que el perro esta quieto (calib_giro.SesgoGiro)
        # 01/11 noche (revision del SLAM): el sesgo se mide al ARRANCAR (perro quieto) y queda fijo; FAST-LIO sigue el
        # resto (estima su propio sesgo). Antes se seguia midiendo en cada parada con el cuerpo "quieto" hasta 0.04 rad/s:
        # el perro que se acomoda despacio despues de un giro (giro_20261101_210021: 0.0016 rad/s) entraba como sesgo
        # (z se movia +-0.003 rad/s = 10 grados por minuto de rumbo falso). sesgo_giro_en_vivo:=true = como antes
        self.sesgo = CG.SesgoGiro(seguir=bool(P("sesgo_giro_en_vivo", False).value))
        # 01/11 noche: FAST-LIO arranca SOLO con el perro quieto (su 'cero' del giro sale de ahi: arrancando con el perro
        # girando quedaba un sesgo de 0.26 rad/s y todo giro salia corrido). Antes, a los 4 s arrancaba igual
        self.espera_sesgo = float(P("espera_sesgo_s", 60.0).value)
        self.t_aviso_espera = -1e9
        # 31/10 13:50: el sesgo del ACELEROMETRO del L1 (la vertical con la que arranca FAST-LIO), medido en el mismo rato
        self.sesgo_acel = CG.SesgoAcel() if bool(P("corregir_acel", True).value) else None
        self.t_acel_prev = None
        self.t_primera_imu = None
        self.giro_cuerpo = None
        self.giro_info = {}
        self.t_eval_giro = time.monotonic()
        self.R_guardada = CG.leer(self.ruta_rot)
        if self.nivelar or self.medir_giro:
            # IMU del cuerpo: se lee CRUDA (bytes) y solo la parte de la IMU (go2_v2/gravedad.py): sin
            # deserializar los 20 motores 500 veces por segundo en Python
            try:
                from unitree_go.msg import LowState
                for top in ("/lowstate", "/lf/lowstate"):
                    self.create_subscription(LowState, top, self.cb_cuerpo, corta, raw=True)
            except ImportError:
                self.get_logger().warn("sin unitree_go: no puedo leer la IMU del cuerpo, uso el acelerometro del L1")
        # pose del SLAM (miles por segundo): se guarda cruda y se mira 1 vez por segundo (inclinacion del mapa)
        self.odom = None
        try:
            from nav_msgs.msg import Odometry
            self.Odometry = Odometry
            self.create_subscription(Odometry, "/state_estimation", self.cb_odom, corta, raw=True)
        except ImportError:
            self.Odometry = None
        self.t_medir = float(P("segundos_desfase", 1.0).value)
        self.desfase_ns = None             # hora de la laptop - hora del perro (seguido, ver relojes.RelojMin)
        self.reloj = RelojMin(arranque=self.t_medir)
        self.saltos_vistos = 0
        self.ult_imu_ns = -1
        self.ult_nube_ns = -1
        self.saltos = 0
        self.est = {"nubes": 0, "imu": 0, "puntos": 0, "cuerpo": 0, "ms": 0.0, "demora_ms": 0.0,
                    "imu_descartadas": 0, "nubes_descartadas": 0, "sin_xyz": 0, "desfase_s": None,
                    "imu_retenidas": 0}
        self.t_ult_nube = None
        self.t_ult_imu = None
        self.nivel = {}
        self.inclinado_s = 0
        self.desarmado_s = 0
        self.create_timer(1.0, self.estado)
        self.get_logger().info("go2_sensores listo: /utlidar/cloud + /utlidar/imu -> marco 'body' (Point-LIO)")

    # ------------------------------------------------------------------ relojes
    def desfase(self, st_ns, ahora_ns):
        """Desfase laptop - perro (ns), SEGUIDO (ver relojes.RelojMin). Mientras se mide devuelve None."""
        primero = self.desfase_ns is None
        d = self.reloj.actualizar(ahora_ns * 1e-9, st_ns * 1e-9)
        if d is None:
            return None
        self.desfase_ns = int(round(d * 1e9))
        self.est["desfase_s"] = round(d, 4)
        if primero:
            self.get_logger().info("desfase de relojes laptop - perro: %.3f s (se sigue: los relojes se corren)" % d)
        # el perro se reinicio / su reloj salto: este sello queda muy corrido (en el acto, sin esperar la ventana)
        atraso = (ahora_ns - st_ns) * 1e-9 - d
        if atraso < -0.5 or atraso > 5.0 or self.reloj.saltos != self.saltos_vistos:
            self.saltos_vistos = self.reloj.saltos
            self.saltos += 1
            if self.saltos in (1, 50) or self.saltos % 500 == 0:
                self.get_logger().error("el reloj del perro SALTO (%.1f s; perro reiniciado?): el SLAM se va a perder. "
                                        "Relanza la v2 (go2v2 detener; go2v2 lanzar)" % atraso)
        return self.desfase_ns

    # ------------------------------------------------------------------ nube
    def cb_nube(self, m):
        t0 = time.perf_counter()
        ahora_ns = self.get_clock().now().nanoseconds
        st_ns = m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec
        if self.desfase(st_ns, ahora_ns) is None:
            return
        if st_ns <= self.ult_nube_ns:
            self.est["nubes_descartadas"] += 1         # repetida o atrasada
            return
        self.ult_nube_ns = st_ns
        if m.row_step != m.width * m.point_step and m.height > 1:
            self.est["sin_xyz"] += 1                   # filas con relleno: formato que el L1 no usa
            return
        n = m.width * m.height
        if n == 0:
            return
        campos = {f.name: f for f in m.fields}
        if not all(k in campos and campos[k].datatype == FLOAT32 for k in ("x", "y", "z")):
            self.est["sin_xyz"] += 1
            return
        paso = m.point_step
        # 31/10: limpieza antes del SLAM (limpieza.py): la hora de cada punto (barridos de segundos) y los REFLEJOS del
        # piso (puntos debajo del piso lejos del perro)
        ct = campos.get("time")
        tt = None
        if self.limpiar and ct is not None and ct.datatype == FLOAT32:
            crudo = np.frombuffer(m.data, dtype=np.uint8, count=n * paso).reshape(n, paso)
            tt = np.ascontiguousarray(crudo[:, ct.offset:ct.offset + 4]).view(np.float32)[:, 0]
        filtro = None
        if self.limpiar:
            filtro = self._filtro_nube
            self._tt = tt
        if self.rcorr_obj is not None:
            self._paso_montaje()
        r = T.transformar_nube_bytes(m.data, n, paso, [campos[c].offset for c in ("x", "y", "z")],
                                     self.caja_adelante, filtro=filtro, off_t=None if tt is None else ct.offset)
        datos, k, corr = r if len(r) == 3 else (r[0], r[1], 0.0)
        if self.tiempo_al_reves and ct is not None and ct.datatype == FLOAT32 and k > 0:
            b = np.frombuffer(datos, dtype=np.uint8).reshape(k, paso).copy()
            t = np.ascontiguousarray(b[:, ct.offset:ct.offset + 4]).view(np.float32)[:, 0]
            t = (t.max() - t).astype(np.float32)
            b[:, ct.offset:ct.offset + 4] = np.ascontiguousarray(t).view(np.uint8).reshape(k, 4)
            datos = b.tobytes()
        if corr > 0.0:
            st_ns += int(round(corr * 1e9))
            self.ult_nube_ns = max(self.ult_nube_ns, st_ns)    # la proxima nube no puede ir para atras de esta
            self.est["barridos_largos"] = self.est.get("barridos_largos", 0) + 1
        if k == 0:
            return
        out = PointCloud2()
        out.header.frame_id = "body"
        st = st_ns + self.desfase_ns
        out.header.stamp.sec, out.header.stamp.nanosec = int(st // 1_000_000_000), int(st % 1_000_000_000)
        out.height, out.width = 1, k
        out.fields = m.fields
        out.is_bigendian = m.is_bigendian
        out.point_step = paso
        out.row_step = paso * k
        out.is_dense = m.is_dense
        # array('B') y no bytes: con bytes rclpy revisa byte por byte en Python (~20 ms por nube)
        buf = array.array("B")
        buf.frombytes(datos)
        out.data = buf
        self.pub_nube.publish(out)
        e = self.est
        e["nubes"] += 1
        e["puntos"] = k
        e["cuerpo"] = n - k
        e["ms"] = max(e["ms"], (time.perf_counter() - t0) * 1000.0)
        # demora = cuanto despues de medida llega la nube (con el desfase fijado en la 1a nube)
        e["demora_ms"] = max(e["demora_ms"], (ahora_ns - st) * 1e-6)
        self.t_ult_nube = time.monotonic()

    def _filtro_nube(self, p):
        """p: puntos en 'body' (ya sin el perro). Devuelve (mascara de los que quedan, corrimiento del sello en s)."""
        ok = np.ones(len(p), bool)
        corr = 0.0
        if self._tt is not None:
            ok_t, corr = L.ventana_tiempo(self._tt[self._sin_perro], largo=self.barrido_largo,
                                          max_barrido=self.barrido_max)
            self.est["tiempo_fuera"] = self.est.get("tiempo_fuera", 0) + int((~ok_t).sum())
            ok &= ok_t
        rpy = None
        if self.grav is not None and self.grav.rpy is not None and self.grav.t_cuerpo is not None \
                and time.monotonic() - self.grav.t_cuerpo < 0.3:
            rpy = self.grav.rpy
        if self.reflejos is not None:
            ok &= self.reflejos.mascara(p, rpy)
        if self.montaje is not None and rpy is not None:
            self._medir_montaje(p, rpy)
        return ok, corr

    # ------------------------------------------------------------------ autocalibracion (31/10)
    def cb_quieto(self, m):
        self.quieto_patas = (bool(m.data), time.monotonic())

    def cb_ac_imu(self, m):
        """go2_patas: la rotacion que falta corregir en la IMU del L1 (ya con la ganancia y revisada)."""
        try:
            R = AC.ortonormal(np.array(json.loads(m.data)["R"], np.float64).reshape(3, 3))
        except (ValueError, KeyError, TypeError):
            return
        # la medida es relativa a la rotacion APLICADA (sin aplicar, la proxima medida da lo mismo: no se acumula)
        M = self.rot_obj if (self.ac_en_vivo and self.rot_obj is not None) else self.calib["rot_imu"]
        Mn = AC.acotar(AC.acercar(M, R @ M, 1.0, math.radians(3.0)), self.rot_nominal, math.radians(6.0))
        self.n_rot_corr += 1
        self.ac_cambio = True
        if self.ac_en_vivo:
            # no de golpe: la IMU de FAST-LIO se va girando a 0.1 grados/s hacia aca (cb_imu)
            self.rot_obj = Mn
        else:
            self.rot_guardar = Mn
        self.get_logger().info("autocalibracion: IMU del L1 a corregir %.2f grados (quedara a %.1f de la nominal)%s"
                               % (AC.angulo_grados(Mn @ M.T), AC.angulo_grados(Mn @ self.rot_nominal.T),
                                  "" if self.ac_en_vivo else ": se guarda, vale al relanzar"))

    def _girar_hacia(self, actual, objetivo, t_attr, vel_grados):
        """Un paso de 'actual' hacia 'objetivo' a 'vel_grados' por segundo (t_attr: atributo con la ultima hora)."""
        ahora = time.monotonic()
        t0 = getattr(self, t_attr)
        setattr(self, t_attr, ahora)
        dt = 0.0 if t0 is None else min(max(ahora - t0, 0.0), 0.5)
        return AC.acercar(actual, objetivo, 1.0, math.radians(vel_grados) * dt)

    def _medir_montaje(self, p, rpy):
        ahora = time.monotonic()
        q, tq = self.quieto_patas
        # 04/11: cada nube (antes cada 0.5 s): MontajePiso junta las seguidas (una sola trae poco piso lejos)
        if not q or ahora - tq > 0.3 or ahora - self.t_montaje < 0.05 or self.rcorr_obj is not None:
            return
        self.t_montaje = ahora
        u = L._arriba_rp(rpy[0], rpy[1])
        piso = self.reflejos.piso if self.reflejos is not None else L.PISO_NOMINAL
        self.montaje.medir(ahora, p, u, piso)
        if self.montaje.confiable() and ahora - self.t_montaje_aplicado > 10.0:
            Rn = AC.acercar(T.R_CORR, self.montaje.correccion() @ T.R_CORR, 0.8, math.radians(0.5))
            Rn = AC.acotar(Rn, self.R_corr_base, math.radians(1.5))
            if AC.angulo_grados(Rn @ T.R_CORR.T) > 0.01:
                if self.ac_en_vivo:
                    self.rcorr_obj = Rn                # se aplica de a poco (cb_nube), 0.1 grados/s
                else:
                    self.rcorr_guardar = Rn            # se guarda: vale al relanzar (ver ac_en_vivo)
                self.n_montaje_corr += 1
                self.ac_cambio = True
            self.t_montaje_aplicado = ahora
            self.montaje.err[:] = 0.0                  # la nube va a cambiar: se vuelve a medir desde aca
            self.montaje.n = 0.0
            self.montaje.junta = []

    def _paso_montaje(self):
        """La correccion del montaje, de a poco (llamar con cada nube, antes de transformarla)."""
        if self.rcorr_obj is None:
            return
        Rn = self._girar_hacia(T.R_CORR, self.rcorr_obj, "_t_rcorr", 0.1)
        if AC.angulo_grados(Rn @ self.rcorr_obj.T) < 1e-4:
            Rn = self.rcorr_obj
            self.rcorr_obj = None
            self._t_rcorr = None
        T.fijar_calibracion(Rn, T.SESGO_RANGO)

    def _estado_autocalib(self):
        if not self.autocalib:
            return None
        ahora = time.monotonic()
        if self.ac_cambio and (self.t_ac_guardado is None or ahora - self.t_ac_guardado > 30.0):
            try:
                rot = self.rot_obj if self.rot_obj is not None else (
                    self.rot_guardar if self.rot_guardar is not None else self.calib["rot_imu"])
                mon = self.rcorr_obj if self.rcorr_obj is not None else (
                    self.rcorr_guardar if self.rcorr_guardar is not None else T.R_CORR)
                AC.guardar(self.ruta_ac, {"rot_imu": rot, "montaje": mon,
                                          "fecha": time.strftime("%Y-%m-%d_%H:%M:%S")},
                           "go2_sensores: autocalibracion en vivo (31/10). Se carga al lanzar. Borrar = de cero\n"
                           "rot_imu: IMU del L1 (ejes de CMU) -> cuerpo; montaje: correccion de la nube (calibrar-lidar + vivo)")
                self.t_ac_guardado = ahora
                self.ac_cambio = False
            except OSError as ex:
                self.get_logger().error("no pude guardar %s: %s" % (self.ruta_ac, ex), throttle_duration_sec=60.0)
        rl, pl = self.montaje.grados()
        return {"imu_vs_nominal_grados": round(AC.angulo_grados(self.calib["rot_imu"] @ self.rot_nominal.T), 2),
                "correcciones_imu": self.n_rot_corr,
                "montaje": {"falta_rolido": round(rl, 2), "falta_cabeceo": round(pl, 2), "n": round(self.montaje.n, 1),
                            "confiable": self.montaje.confiable(), "motivo": self.montaje.motivo,
                            "vs_calibrar_lidar_grados": round(AC.angulo_grados(T.R_CORR @ self.R_corr_base.T), 2),
                            "correcciones": self.n_montaje_corr},
                "guardado_hace_s": None if self.t_ac_guardado is None else round(ahora - self.t_ac_guardado, 0),
                "archivo": self.ruta_ac}

    # ------------------------------------------------------------------ IMU del cuerpo
    def cb_cuerpo(self, datos):
        ahora = time.monotonic()
        if ahora - self.t_cuerpo_proc < 0.008:        # /lowstate llega a 500 Hz: con ~100 Hz sobra
            return
        r = GR.imu_de_lowstate(bytes(datos) if not isinstance(datos, (bytes, bytearray)) else datos)
        if r is None:
            self.n_cuerpo_malos += 1
            return
        self.t_cuerpo_proc = ahora
        self.n_cuerpo += 1
        self.giro_cuerpo = (ahora, r[2])
        if self.grav is not None:
            self.grav.cuerpo(ahora, r[0], r[1])
            if self.pub_arriba is not None and self.grav.up_cuerpo is not None:
                v = Vector3Stamped()
                v.header.stamp = self.get_clock().now().to_msg()
                v.header.frame_id = "body"
                v.vector.x, v.vector.y, v.vector.z = (float(c) for c in self.grav.up_cuerpo)
                self.pub_arriba.publish(v)

    def cb_odom(self, m):
        self.odom = m

    # ------------------------------------------------------------------ imu
    def cb_imu(self, m):
        st_perro = m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec
        if self.desfase(st_perro, self.get_clock().now().nanoseconds) is None:
            self.est["imu_descartadas"] += 1          # todavia midiendo el desfase
            return
        if st_perro <= self.ult_imu_ns:
            self.est["imu_descartadas"] += 1          # repetida o atrasada
            return
        self.ult_imu_ns = st_perro
        giro = (m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z)
        acel = (m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z)
        if self.medir_giro and self.giro_cuerpo is not None and time.monotonic() - self.giro_cuerpo[0] < 0.03:
            c = self.calib
            self.cg.agregar(T.imu_ejes_cmu(giro) - np.array([c["ang_bias_x"], c["ang_bias_y"], c["ang_bias_z"]]),
                            self.giro_cuerpo[1])
        # 31/10: la IMU del L1 SIEMPRE al cuerpo con la rotacion de verdad (transformacion.ROT_IMU_L1 o la medida): es la
        # que usa FAST-LIO (imu:=l1, por defecto). Con la de CMU (transformar_imu) cabeceo y rolido iban mezclados 56 grados
        if self.rot_obj is not None:                     # 31/10: autocalibracion, de a poco (ver cb_ac_imu)
            self.calib["rot_imu"] = self._girar_hacia(self.calib["rot_imu"], self.rot_obj, "_t_rot", 0.1)
            if AC.angulo_grados(self.calib["rot_imu"] @ self.rot_obj.T) < 1e-4:
                self.calib["rot_imu"] = self.rot_obj
                self.rot_obj = None
        g, a = T.transformar_imu_nivelado(giro, acel, self.calib)
        # 31/10: a FAST-LIO la aceleracion SIN el sesgo de 'go2v2 calibrar' (el de CMU): con la rotacion de verdad ese
        # sesgo inclinaba la vertical ~4 grados (crudo_1, perro quieto: con el sesgo 4.2 grados de rolido contra la IMU del
        # cuerpo; sin el, 1.4 grados). FAST-LIO estima su propio sesgo del acelerometro.
        a_crudo = self.calib["rot_imu"] @ T.imu_ejes_cmu(acel)
        ahora = time.monotonic()
        gc = self.giro_cuerpo
        g = self.sesgo.corregir(ahora, g, None if gc is None else gc[1], None if gc is None else gc[0])
        sa = self.sesgo_acel
        if sa is not None and not sa.fijo:
            # quieto = lo mismo que usa el sesgo del giro (el cuerpo y el L1 no giran desde hace 0.5 s)
            dt = 0.0 if self.t_acel_prev is None else min(max(ahora - self.t_acel_prev, 0.0), 0.05)
            if self.grav is not None and self.sesgo.t_quieto is not None and ahora - self.sesgo.t_quieto >= 0.5 \
                    and self.grav.t_cuerpo is not None and ahora - self.grav.t_cuerpo < 0.5:
                sa.agregar(dt, a_crudo, self.grav.up_cuerpo)
        self.t_acel_prev = ahora
        if self.nivelar:
            self.grav.l1(ahora, a)
            a_slam = self.grav.vector(ahora)
            for txt in self.grav.avisos:
                self.get_logger().warn(txt)
            self.grav.avisos = []
            if self.t_primera_imu is None:
                self.t_primera_imu = ahora
            # Point-LIO arranca recien con la vertical decidida y el sesgo del giro medido (perro quieto ~1.5 s;
            # si no se queda quieto, a los 'espera_sesgo_s' arranca igual con el sesgo de la calibracion)
            # sin la IMU del cuerpo no se puede saber si esta quieto: esperar no sirve (4 s, como antes)
            espera = self.espera_sesgo if (gc is not None and ahora - gc[0] < 0.5) else min(4.0, self.espera_sesgo)
            if a_slam is None or (not self.sesgo.listo() and ahora - self.t_primera_imu < espera):
                self.est["imu_retenidas"] += 1
                if espera > 4.0 and ahora - self.t_primera_imu > 3.0 and ahora - self.t_aviso_espera > 5.0:
                    self.t_aviso_espera = ahora
                    self.get_logger().warn("el SLAM espera al perro QUIETO ~2 s para arrancar (no lo muevas ni lo toques); "
                                           "a los %.0f s arranca igual" % espera)
                return
            if not self.sesgo.listo() and self.t_aviso_espera > -1e8:
                self.get_logger().error("el SLAM arranco SIN el perro quieto: los giros pueden salir corridos. "
                                        "Con el perro quieto: go2v2 slam-reset")
                self.t_aviso_espera = -2e9
            if self.modo == "inicio":
                na = float(np.linalg.norm(a_slam))
                a_slam = a_slam * (EPS / na) if na > 1e-6 else np.array([0.0, 0.0, EPS])
        else:
            a_slam = None
        if sa is not None:
            if not sa.fijo:
                txt = sa.fijar()                 # primera IMU que sale: FAST-LIO toma su vertical de aca
                if txt:
                    if sa.motivo != "corregido":      # una linea por nivel (rclpy: 'Logger severity cannot be changed')
                        self.get_logger().warn(txt)
                    else:
                        self.get_logger().info(txt)
            a_crudo = sa.corregir(a_crudo)
        q = T.orientacion_imu((m.orientation.x, m.orientation.y, m.orientation.z, m.orientation.w))
        st = st_perro + self.desfase_ns
        i = Imu()
        i.header.stamp.sec, i.header.stamp.nanosec = int(st // 1_000_000_000), int(st % 1_000_000_000)
        i.header.frame_id = "body"
        i.orientation.x, i.orientation.y, i.orientation.z, i.orientation.w = q
        i.angular_velocity.x, i.angular_velocity.y, i.angular_velocity.z = (float(v) for v in g)
        i.linear_acceleration.x, i.linear_acceleration.y, i.linear_acceleration.z = (float(v) for v in a_crudo)
        self.pub_imu_raw.publish(i)
        # a Point-LIO: el giro y (nivelado) la gravedad; sin nivelar, como CMU: aceleracion en cero
        i.orientation.x, i.orientation.y, i.orientation.z, i.orientation.w = 0.0, 0.0, 0.0, 1.0
        if a_slam is None:
            i.linear_acceleration.x = i.linear_acceleration.y = i.linear_acceleration.z = 0.0
        else:
            i.linear_acceleration.x, i.linear_acceleration.y, i.linear_acceleration.z = (float(v) for v in a_slam)
        self.pub_imu.publish(i)
        self.est["imu"] += 1
        self.t_ult_imu = time.monotonic()

    # ------------------------------------------------------------------ nivel
    def revisar_nivel(self):
        """Cuanto esta inclinado el MAPA del SLAM respecto de la gravedad de verdad (1 vez por segundo)."""
        ahora = time.monotonic()
        nv = {"nivelado": self.modo, "sesgo_giro": [round(float(v), 4) for v in self.sesgo.sesgo],
              "sesgo_medido_s": round(self.sesgo.medido_s, 1)}
        if self.grav is not None:
            nv["fuente"] = self.grav.estado
            nv["cuerpo_hace_s"] = None if self.grav.t_cuerpo is None else round(ahora - self.grav.t_cuerpo, 2)
            nv["lowstate_ok"] = self.n_cuerpo
            nv["lowstate_malos"] = self.n_cuerpo_malos
            d = self.grav.diferencia()
            nv["dif_cuerpo_l1"] = None if d is None else round(d, 1)
            if self.grav.rpy is not None:
                nv["roll"] = round(math.degrees(self.grav.rpy[0]), 1)
                nv["pitch"] = round(math.degrees(self.grav.rpy[1]), 1)
        self.n_cuerpo = self.n_cuerpo_malos = 0
        arriba = None if self.grav is None else self.grav.arriba(ahora)
        m, self.odom = self.odom, None
        if m is not None and arriba is not None:
            try:
                if isinstance(m, (bytes, bytearray)):
                    from rclpy.serialization import deserialize_message
                    m = deserialize_message(m, self.Odometry)
                o = m.pose.pose.orientation
                inc = GR.inclinacion_mapa((o.x, o.y, o.z, o.w), arriba)
                nv["mapa_inclinado"] = round(inc, 1)
                # en la escalera el SLAM se atrasa unos grados un momento: solo cuenta con el perro derecho
                derecho = self.grav.rpy is None or (abs(self.grav.rpy[0]) < 0.14 and abs(self.grav.rpy[1]) < 0.14)
                self.inclinado_s = self.inclinado_s + 1 if (inc > 6.0 and derecho) else 0
                self.desarmado_s = self.desarmado_s + 1 if (inc > 25.0 and derecho) else 0
                if self.desarmado_s == 2:
                    self.get_logger().error("el SLAM se DESARMO (mapa a %.0f grados de la gravedad con el perro derecho): "
                                            "perro PARADO y quieto y 'go2v2 slam-reset'. Si se repite: 'go2v2 lanzar "
                                            "nivelar:=inicio' y manda una grabacion" % inc)
                if self.inclinado_s in (10, 60):
                    self.get_logger().warn("el MAPA esta inclinado %.1f grados respecto de la gravedad hace %d s. "
                                           "Con el perro PARADO y quieto: go2v2 slam-reset" % (inc, self.inclinado_s))
            except Exception as e:                      # diagnostico: nunca tirar el nodo por esto
                nv["error"] = str(e)[:80]
        self.nivel = nv
        return nv

    # ------------------------------------------------------------------ rotacion del giro
    def revisar_giro(self):
        """Cada 20 s: la rotacion de la IMU del L1 medida contra la del cuerpo. Si difiere de la que se usa,
        la guarda (~/.go2_v2/imu_rot.yaml) y avisa: se usa desde el proximo lanzamiento (cambiarla con
        Point-LIO andando lo desacomodaria)."""
        ahora = time.monotonic()
        if not self.medir_giro or ahora - self.t_eval_giro < 20.0:
            return
        self.t_eval_giro = ahora
        exc = self.cg.excitacion()
        self.giro_info = {"pares": self.cg.n, "movimiento": [round(float(v), 2) for v in exc]}
        r = self.cg.estimar()
        if r is None:
            return
        R, res, _ = r
        Rc = self.calib["rot_imu"]
        A = np.array([p[0] for p in self.cg.res])
        B = np.array([p[1] for p in self.cg.res])
        res_actual = float(np.sqrt(((B - A @ Rc.T) ** 2).mean()))
        dif = CG.angulo_entre(R, Rc)
        self.giro_info.update({"dif_grados": round(dif, 1), "residuo": round(res, 3), "residuo_en_uso": round(res_actual, 3)})
        if dif > 4.0 and res < 0.85 * res_actual:
            if self.R_guardada is None or CG.angulo_entre(R, self.R_guardada) > 2.0:
                try:
                    CG.guardar(self.ruta_rot, R, {"pares": self.cg.n, "residuo": round(res, 3)})
                    self.R_guardada = R
                    self.get_logger().warn("la IMU del L1 esta girada %.0f grados respecto de lo que se usa (giro: error "
                                           "%.2f -> %.2f rad/s). Guarde la rotacion medida en %s: RELANZA la v2 para "
                                           "usarla (go2v2 detener; go2v2 lanzar)" % (dif, res_actual, res, self.ruta_rot))
                except OSError as e:
                    self.get_logger().error("no pude guardar %s: %s" % (self.ruta_rot, e))

    # ------------------------------------------------------------------ estado
    def estado(self):
        e = dict(self.est)
        e["ms"] = round(e["ms"], 2)
        e["demora_ms"] = round(e["demora_ms"], 1)
        ahora = time.monotonic()
        e["nube_hace_s"] = None if self.t_ult_nube is None else round(ahora - self.t_ult_nube, 2)
        e["imu_hace_s"] = None if self.t_ult_imu is None else round(ahora - self.t_ult_imu, 2)
        e["nivel"] = self.revisar_nivel()
        e["calib_lidar"] = self.calib_lidar
        if self.reflejos is not None:
            e["reflejos"] = self.reflejos.estado()
        e["autocalib"] = self._estado_autocalib()
        if self.sesgo_acel is not None:
            e["acel_l1"] = self.sesgo_acel.estado()
        self.revisar_giro()
        e["giro"] = self.giro_info
        self.pub_est.publish(String(data=json.dumps(e)))
        if self.t_ult_nube is None:
            self.get_logger().warn("no llega /utlidar/cloud (cable? CycloneDDS por la interfaz del perro?)",
                                   throttle_duration_sec=10.0)
        elif ahora - self.t_ult_nube > 1.0:
            self.get_logger().warn("la nube del L1 no llega hace %.1f s" % (ahora - self.t_ult_nube),
                                   throttle_duration_sec=2.0)
        for k in ("nubes", "imu", "imu_descartadas", "nubes_descartadas", "sin_xyz", "imu_retenidas", "barridos_largos",
                  "tiempo_fuera"):
            self.est[k] = 0
        self.est["ms"] = 0.0
        self.est["demora_ms"] = 0.0


def main():
    rclpy.init()
    n = Sensores()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
