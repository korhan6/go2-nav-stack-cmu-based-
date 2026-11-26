"""Nodo go2_sensores: pasa la nube y la IMU del L1 al marco 'body' que usa el SLAM.

Hace la misma cuenta que transform_everything.py de CMU (esta en transformacion.py), pero:
  va con numpy, un milisegundo por nube (la de CMU iba punto por punto y atrasaba todo mas de un segundo),
  sigue el desfase entre el reloj del perro y el de la laptop (se corren con el tiempo),
  descarta lo repetido o atrasado (si al SLAM le llega algo para atras, borra su cola),
  avisa si el reloj del perro salta (perro reiniciado),
  limpia la nube (hora de cada punto y reflejos del piso),
  publica la vertical de la IMU del cuerpo en /go2/arriba para que el mapa no se incline,
  y se autocalibra (rotacion de la IMU del L1 y montaje del L1, ver autocalib.py).

Escucha /utlidar/cloud, /utlidar/imu, /lowstate (IMU del cuerpo) y /state_estimation.
Publica /utlidar/transformed_cloud, /utlidar/transformed_imu, /utlidar/transformed_raw_imu, /go2/arriba
y su estado en /go2/sensores_estado (lo muestra 'go2v2 estado').
La calibracion esta en ~/Desktop/imu_calib_data.yaml ('go2v2 calibrar').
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
from . import transformacion as L      # la limpieza de la nube tambien esta en transformacion.py
from .relojes import RelojMin

try:
    from . import autocalib as AC
except ImportError:  # si la imagen es vieja y no tiene autocalib.py, sigue sin autocalibrar
    AC = None

FLOAT32 = 7
EPS = 0.001         # el largo de la "gravedad" en modo inicio: solo importa la direccion (igual que en go2_v2.launch)


def modo_nivel(texto):
    """Como se nivela el mapa: 'inicio', 'gravedad' o 'no'."""
    texto = str(texto).strip().lower()
    if texto in ("true", "1", "si", "inicio", "yes"):
        return "inicio"
    if texto in ("gravedad", "completa"):
        return "gravedad"
    return "no"


class Sensores(Node):
    def __init__(self):
        super().__init__("go2_sensores")
        P = self.declare_parameter
        ruta = os.path.expanduser(P("calibracion", "~/Desktop/imu_calib_data.yaml").value)
        # la rotacion de la IMU del L1 medida contra la del cuerpo, si hay; si no, la de transformacion.py
        self.ruta_rot = os.path.expanduser(P("rotacion_giro", "~/.go2_v2/imu_rot.yaml").value)
        self.usar_rot = bool(P("usar_rot_medida", True).value)
        self.calib, cargada = T.leer_calibracion(ruta, self.ruta_rot if self.usar_rot else None)
        # hasta donde llega el cuerpo del perro delante del L1 (esos puntos se sacan)
        self.caja_adelante = float(P("caja_adelante", 0.05).value)
        # limpieza de la nube antes del SLAM
        self.limpiar = bool(P("limpiar", True).value)
        # solo para reprocesar: da vuelta la hora de los puntos dentro del barrido
        self.tiempo_al_reves = bool(P("tiempo_al_reves", False).value)
        self.barrido_max = float(P("barrido_max_s", 0.15).value)
        self.barrido_largo = float(P("barrido_largo_s", 0.11).value)
        self.reflejos = None
        if self.limpiar and bool(P("reflejos", True).value):
            self.reflejos = L.Reflejos(desde=float(P("reflejos_desde", 1.2).value),
                                       margen=float(P("reflejos_margen", 0.06).value))
        self._tt = None
        self._sin_perro = None

        # la calibracion del L1 contra el cuerpo ('go2v2 calibrar-lidar'): montaje y error del rango
        self.calib_lidar = None
        from . import calib_lidar as CL
        ruta_cl = os.path.expanduser(str(P("calib_lidar", "~/.go2_v2/calib_lidar.yaml").value))
        if bool(P("usar_calib_lidar", True).value):
            self.calib_lidar = CL.leer(ruta_cl)
            if self.calib_lidar is not None:
                T.fijar_calibracion(CL.matriz_correccion(self.calib_lidar), self.calib_lidar["sesgo"])
                # 09/11 noche: la TABLA del rango (calibrar-ancho, L) sale APAGADA por defecto. Con "51 cm +9.6" empujaba
                # 10 cm hacia afuera todo lo que estaba a medio metro (19 %!) y menos lo de lejos: la misma pared vista
                # de cerca y de lejos quedaba en dos lugares (paredes dobles caminando) y el marco de una puerta se veia
                # mas lejos de lo que estaba (se trababa en las puertas). tabla_rango:=true = como antes
                if not bool(P("tabla_rango", False).value):
                    if self.calib_lidar.get("tabla"):
                        self.get_logger().warn("rango del L1: la tabla de calibrar-ancho (%s) NO se usa (tabla_rango:=true "
                                               "para usarla)" % ", ".join("%.0f cm %+.1f" % (100 * r, 100 * c)
                                                                         for r, c in sorted(self.calib_lidar["tabla"])))
                    self.calib_lidar = dict(self.calib_lidar, tabla=None)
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
        # 10/11 noche: RANGO LINEAL del L1 (calibrar_rango.py, cinta a varias distancias): manda sobre la tabla y el sesgo
        ruta_rl = os.path.expanduser(str(P("rango_l1", "~/.go2_v2/rango_l1.yaml").value))
        self.rango_l1 = None
        if bool(P("usar_rango_l1", True).value) and os.path.exists(ruta_rl):
            try:
                import yaml
                with open(ruta_rl) as f:
                    d = yaml.safe_load(f) or {}
                self.rango_l1 = (float(d["a"]), float(d["b"]), float(d.get("r0", 0.5)))
                T.fijar_rango_lineal(*self.rango_l1)
                a, b, r0 = self.rango_l1
                self.get_logger().warn("RANGO del L1 corregido (%s): real = %.3f x medido %+.3f m (a 1 m: %.2f, a 3 m: %.2f)"
                                       % (ruta_rl, a, b, a * 1.0 + b, a * 3.0 + b))
            except Exception as ex:  # noqa: BLE001
                self.get_logger().error("no pude leer %s: %s (sin correccion del rango)" % (ruta_rl, ex))
        elif not os.path.exists(ruta_rl):
            self.get_logger().warn("rango del L1 SIN calibrar a varias distancias: corre calibrar_rango.py (ver README)")
        # anota lo que se esta usando de verdad (calibrar-ancho lo lee de aca)
        try:
            CL.escribir_en_uso(ruta_cl, T.SESGO_RANGO,
                               (self.calib_lidar or {}).get("tabla") if T.TABLA_RANGO is not None else [])
        except Exception as ex:
            self.get_logger().warn("no pude escribir %s: %s" % (CL.ruta_en_uso(ruta_cl), ex))

        # autocalibracion: la rotacion de la IMU del L1 (la mide go2_patas) y el montaje del L1 (con el piso)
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
        self.rot_obj = None                      # hacia donde va la rotacion de la IMU del L1
        self.rcorr_obj = None                    # hacia donde va el montaje
        # con el SLAM andando las rotaciones no se cambian (FAST-LIO las supone fijas): se miden, se guardan
        # y valen al relanzar. Con autocalib_en_vivo:=true se aplican de a poco
        self.ac_en_vivo = bool(P("autocalib_en_vivo", False).value)
        self.rot_guardar = None                  # medido y sin aplicar
        self.rcorr_guardar = None
        self._t_rot = None
        self._t_rcorr = None
        self.ruta_leer = os.path.expanduser(str(P("autocalib_leer", "").value)) or self.ruta_ac
        if self.autocalib:
            guardado = AC.leer(self.ruta_leer) or {}
            rot = guardado.get("rot_imu")
            if isinstance(rot, list) and len(rot) == 9:
                rot = AC.ortonormal(np.array(rot).reshape(3, 3))
                if AC.angulo_grados(rot @ self.rot_nominal.T) <= 6.0:
                    self.calib["rot_imu"] = rot
                    self.get_logger().info("autocalibracion: rotacion de la IMU del L1 de %s (%.1f grados de la nominal)"
                                           % (self.ruta_ac, AC.angulo_grados(rot @ self.rot_nominal.T)))
            montaje = guardado.get("montaje")
            if isinstance(montaje, list) and len(montaje) == 9:
                montaje = AC.ortonormal(np.array(montaje).reshape(3, 3))
                if AC.angulo_grados(montaje @ self.R_corr_base.T) <= 1.5:
                    T.fijar_calibracion(montaje, T.SESGO_RANGO)
                    self.get_logger().info("autocalibracion: montaje del L1 de %s (%.2f grados de calibrar-lidar)"
                                           % (self.ruta_ac, AC.angulo_grados(montaje @ self.R_corr_base.T)))
            self.montaje = AC.MontajePiso()
            from std_msgs.msg import Bool
            self.create_subscription(String, "/go2/autocalib_imu", self.cb_ac_imu, 5)
            self.create_subscription(Bool, "/go2/quieto", self.cb_quieto, 10)
        if cargada:
            self.get_logger().info("calibracion de la IMU cargada: %s" % ruta)
        else:
            self.get_logger().warn("SIN calibracion de la IMU (%s): uso los valores de CMU. "
                                   "Corre 'go2v2 calibrar' una vez (perro de pie)." % ruta)

        # 'nivelar' puede venir como texto o como true/false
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
            rot = self.calib["rot_imu"]
            self.get_logger().info("NIVELADO (%s): vertical de %s para Point-LIO; IMU del L1 rotada %.1f grados (%s)"
                                   % (self.modo, "la IMU del cuerpo (/lowstate)" if self.grav.fuente == "go2" else "el L1",
                                      math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(rot) - 1) / 2)))),
                                      ("medida contra la IMU del cuerpo (%s)" % self.ruta_rot) if self.calib["rot_imu_medida"]
                                      else "deducida de las proyecciones de CMU: todavia sin medir, se mide sola caminando"))
            if self.modo == "gravedad" and not self.calib["rot_imu_medida"]:
                self.get_logger().error("nivelar:=gravedad SIN la rotacion medida de la IMU del L1 (%s): con la rotacion "
                                        "de CMU el SLAM se puede desarmar. Usa nivelar:=inicio hasta que se mida "
                                        "(camina unos minutos: go2_sensores la mide y la guarda)" % self.ruta_rot)
        else:
            self.get_logger().warn("SIN nivelar (nivelar:=no): Point-LIO como CMU, sin gravedad (el mapa se inclina)")

        # la IMU con cola larga (cada muestra cuenta); la nube con cola corta (mejor saltear una vieja que atrasarse)
        entrada = QoSProfile(depth=100, reliability=ReliabilityPolicy.BEST_EFFORT,
                             history=HistoryPolicy.KEEP_LAST)
        entrada_nube = QoSProfile(depth=4, reliability=ReliabilityPolicy.BEST_EFFORT,
                                  history=HistoryPolicy.KEEP_LAST)
        corta = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        self.pub_nube = self.create_publisher(PointCloud2, "/utlidar/transformed_cloud", 50)
        self.pub_imu = self.create_publisher(Imu, "/utlidar/transformed_imu", 50)
        self.pub_imu_raw = self.create_publisher(Imu, "/utlidar/transformed_raw_imu", 50)
        self.pub_est = self.create_publisher(String, "/go2/sensores_estado", 5)
        # la vertical de la IMU del cuerpo: FAST-LIO la usa para que el mapa no se incline en los giros rapidos
        self.pub_arriba = None
        if bool(P("publicar_arriba", True).value):
            self.pub_arriba = self.create_publisher(Vector3Stamped, "/go2/arriba", 20)
        self.create_subscription(Imu, P("topico_imu", "/utlidar/imu").value, self.cb_imu, entrada)
        self.create_subscription(PointCloud2, P("topico_nube", "/utlidar/cloud").value, self.cb_nube, entrada_nube)
        self.t_cuerpo_proc = -1e9
        self.n_cuerpo = 0
        self.n_cuerpo_malos = 0
        # medir la rotacion del L1 aca quedo apagado: go2_patas la mide mejor
        self.medir_giro = bool(P("medir_giro", False).value)
        self.cg = CG.CalibGiro()
        # el sesgo del giro del L1 se mide al arrancar con el perro quieto y queda fijo (FAST-LIO sigue el resto)
        self.sesgo = CG.SesgoGiro(seguir=bool(P("sesgo_giro_en_vivo", False).value))
        # el SLAM arranca solo con el perro quieto: si no, el cero del giro queda corrido
        self.espera_sesgo = float(P("espera_sesgo_s", 60.0).value)
        self.t_aviso_espera = -1e9
        # el sesgo del acelerometro del L1, medido en el mismo rato quieto
        self.sesgo_acel = CG.SesgoAcel() if bool(P("corregir_acel", True).value) else None
        self.t_acel_prev = None
        self.t_primera_imu = None
        self.giro_cuerpo = None
        self.giro_info = {}
        self.t_eval_giro = time.monotonic()
        self.R_guardada = CG.leer(self.ruta_rot)
        if self.nivelar or self.medir_giro:
            # la IMU del cuerpo se lee de los bytes crudos, sin decodificar los 20 motores 500 veces por segundo
            try:
                from unitree_go.msg import LowState
                for topico in ("/lowstate", "/lf/lowstate"):
                    self.create_subscription(LowState, topico, self.cb_cuerpo, corta, raw=True)
            except ImportError:
                self.get_logger().warn("sin unitree_go: no puedo leer la IMU del cuerpo, uso el acelerometro del L1")
        # la pose del SLAM llega muchisimo: se guarda cruda y se mira una vez por segundo
        self.odom = None
        try:
            from nav_msgs.msg import Odometry
            self.Odometry = Odometry
            self.create_subscription(Odometry, "/state_estimation", self.cb_odom, corta, raw=True)
        except ImportError:
            self.Odometry = None
        self.t_medir = float(P("segundos_desfase", 1.0).value)
        self.desfase_ns = None             # hora de la laptop menos hora del perro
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

    # ---- relojes

    def desfase(self, sello_ns, ahora_ns):
        """Encargado del desfase laptop menos perro, en ns. Devuelve None mientras todavia lo esta midiendo."""
        es_el_primero = self.desfase_ns is None
        desfase = self.reloj.actualizar(ahora_ns * 1e-9, sello_ns * 1e-9)
        if desfase is None:
            return None
        self.desfase_ns = int(round(desfase * 1e9))
        self.est["desfase_s"] = round(desfase, 4)
        if es_el_primero:
            self.get_logger().info("desfase de relojes laptop - perro: %.3f s (se sigue: los relojes se corren)" % desfase)
        # si el reloj del perro salto (se reinicio), se avisa enseguida
        atraso = (ahora_ns - sello_ns) * 1e-9 - desfase
        if atraso < -0.5 or atraso > 5.0 or self.reloj.saltos != self.saltos_vistos:
            self.saltos_vistos = self.reloj.saltos
            self.saltos += 1
            if self.saltos in (1, 50) or self.saltos % 500 == 0:
                self.get_logger().error("el reloj del perro SALTO (%.1f s; perro reiniciado?): el SLAM se va a perder. "
                                        "Relanza la v2 (go2v2 detener; go2v2 lanzar)" % atraso)
        return self.desfase_ns

    # ---- nube

    def cb_nube(self, m):
        """Llega una nube del L1: la pasa a 'body', la limpia y la publica con la hora de la laptop."""
        empezo = time.perf_counter()
        ahora_ns = self.get_clock().now().nanoseconds
        sello_ns = m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec
        if self.desfase(sello_ns, ahora_ns) is None:
            return
        if sello_ns <= self.ult_nube_ns:
            self.est["nubes_descartadas"] += 1         # repetida o atrasada
            return
        self.ult_nube_ns = sello_ns
        if m.row_step != m.width * m.point_step and m.height > 1:
            self.est["sin_xyz"] += 1                   # filas con relleno: el L1 no manda eso
            return
        n_puntos = m.width * m.height
        if n_puntos == 0:
            return
        campos = {f.name: f for f in m.fields}
        if not all(k in campos and campos[k].datatype == FLOAT32 for k in ("x", "y", "z")):
            self.est["sin_xyz"] += 1
            return
        paso = m.point_step
        # la hora de cada punto, para la limpieza
        campo_t = campos.get("time")
        horas = None
        if self.limpiar and campo_t is not None and campo_t.datatype == FLOAT32:
            crudo = np.frombuffer(m.data, dtype=np.uint8, count=n_puntos * paso).reshape(n_puntos, paso)
            horas = np.ascontiguousarray(crudo[:, campo_t.offset:campo_t.offset + 4]).view(np.float32)[:, 0]
        filtro = None
        if self.limpiar:
            filtro = self._filtro_nube
            self._tt = horas
        if self.rcorr_obj is not None:
            self._paso_montaje()
        resultado = T.transformar_nube_bytes(m.data, n_puntos, paso, [campos[c].offset for c in ("x", "y", "z")],
                                             self.caja_adelante, filtro=filtro,
                                             off_t=None if horas is None else campo_t.offset)
        datos, quedan, corrimiento = resultado if len(resultado) == 3 else (resultado[0], resultado[1], 0.0)
        if self.tiempo_al_reves and campo_t is not None and campo_t.datatype == FLOAT32 and quedan > 0:
            puntos = np.frombuffer(datos, dtype=np.uint8).reshape(quedan, paso).copy()
            t = np.ascontiguousarray(puntos[:, campo_t.offset:campo_t.offset + 4]).view(np.float32)[:, 0]
            t = (t.max() - t).astype(np.float32)
            puntos[:, campo_t.offset:campo_t.offset + 4] = np.ascontiguousarray(t).view(np.uint8).reshape(quedan, 4)
            datos = puntos.tobytes()
        if corrimiento > 0.0:
            sello_ns += int(round(corrimiento * 1e9))
            self.ult_nube_ns = max(self.ult_nube_ns, sello_ns)    # la proxima no puede ir para atras de esta
            self.est["barridos_largos"] = self.est.get("barridos_largos", 0) + 1
        if quedan == 0:
            return
        out = PointCloud2()
        out.header.frame_id = "body"
        sello = sello_ns + self.desfase_ns
        out.header.stamp.sec, out.header.stamp.nanosec = int(sello // 1_000_000_000), int(sello % 1_000_000_000)
        out.height, out.width = 1, quedan
        out.fields = m.fields
        out.is_bigendian = m.is_bigendian
        out.point_step = paso
        out.row_step = paso * quedan
        out.is_dense = m.is_dense
        # array('B') y no bytes: con bytes rclpy revisa byte por byte (unos 20 ms por nube)
        buf = array.array("B")
        buf.frombytes(datos)
        out.data = buf
        self.pub_nube.publish(out)
        est = self.est
        est["nubes"] += 1
        est["puntos"] = quedan
        est["cuerpo"] = n_puntos - quedan
        est["ms"] = max(est["ms"], (time.perf_counter() - empezo) * 1000.0)
        # cuanto despues de medida llega la nube
        est["demora_ms"] = max(est["demora_ms"], (ahora_ns - sello) * 1e-6)
        self.t_ult_nube = time.monotonic()

    def _filtro_nube(self, p):
        """Encargado de la limpieza. Recibe los puntos en 'body' (ya sin el perro) y devuelve
        (cuales quedan, cuanto correr la hora de la nube)."""
        quedan = np.ones(len(p), bool)
        corrimiento = 0.0
        if self._tt is not None:
            en_hora, corrimiento = L.ventana_tiempo(self._tt[self._sin_perro], largo=self.barrido_largo,
                                                    max_barrido=self.barrido_max)
            self.est["tiempo_fuera"] = self.est.get("tiempo_fuera", 0) + int((~en_hora).sum())
            quedan &= en_hora
        rpy = None
        if self.grav is not None and self.grav.rpy is not None and self.grav.t_cuerpo is not None \
                and time.monotonic() - self.grav.t_cuerpo < 0.3:
            rpy = self.grav.rpy
        if self.reflejos is not None:
            quedan &= self.reflejos.mascara(p, rpy)
        if self.montaje is not None and rpy is not None:
            self._medir_montaje(p, rpy)
        return quedan, corrimiento

    # ---- autocalibracion

    def cb_quieto(self, m):
        self.quieto_patas = (bool(m.data), time.monotonic())

    def cb_ac_imu(self, m):
        """go2_patas manda la rotacion que falta corregir en la IMU del L1."""
        try:
            R = AC.ortonormal(np.array(json.loads(m.data)["R"], np.float64).reshape(3, 3))
        except (ValueError, KeyError, TypeError):
            return
        # la medida es relativa a la rotacion que ya se aplica, asi no se acumula
        actual = self.rot_obj if (self.ac_en_vivo and self.rot_obj is not None) else self.calib["rot_imu"]
        nueva = AC.acotar(AC.acercar(actual, R @ actual, 1.0, math.radians(3.0)), self.rot_nominal, math.radians(6.0))
        self.n_rot_corr += 1
        self.ac_cambio = True
        if self.ac_en_vivo:
            self.rot_obj = nueva       # se va girando de a poco en cb_imu
        else:
            self.rot_guardar = nueva
        self.get_logger().info("autocalibracion: IMU del L1 a corregir %.2f grados (quedara a %.1f de la nominal)%s"
                               % (AC.angulo_grados(nueva @ actual.T), AC.angulo_grados(nueva @ self.rot_nominal.T),
                                  "" if self.ac_en_vivo else ": se guarda, vale al relanzar"))

    def _girar_hacia(self, actual, objetivo, t_attr, vel_grados):
        """Un paso de 'actual' hacia 'objetivo' a vel_grados por segundo. t_attr guarda la hora del paso anterior."""
        ahora = time.monotonic()
        antes = getattr(self, t_attr)
        setattr(self, t_attr, ahora)
        dt = 0.0 if antes is None else min(max(ahora - antes, 0.0), 0.5)
        return AC.acercar(actual, objetivo, 1.0, math.radians(vel_grados) * dt)

    def _medir_montaje(self, p, rpy):
        """Con el perro quieto, le pasa cada nube a MontajePiso y cuando hay medida decide la correccion."""
        ahora = time.monotonic()
        quieto, cuando = self.quieto_patas
        if not quieto or ahora - cuando > 0.3 or ahora - self.t_montaje < 0.05 or self.rcorr_obj is not None:
            return
        self.t_montaje = ahora
        arriba = L._arriba_rp(rpy[0], rpy[1])
        piso = self.reflejos.piso if self.reflejos is not None else L.PISO_NOMINAL
        self.montaje.medir(ahora, p, arriba, piso)
        if self.montaje.confiable() and ahora - self.t_montaje_aplicado > 10.0:
            nueva = AC.acercar(T.R_CORR, self.montaje.correccion() @ T.R_CORR, 0.8, math.radians(0.5))
            nueva = AC.acotar(nueva, self.R_corr_base, math.radians(1.5))
            if AC.angulo_grados(nueva @ T.R_CORR.T) > 0.01:
                if self.ac_en_vivo:
                    self.rcorr_obj = nueva       # se aplica de a poco en cb_nube
                else:
                    self.rcorr_guardar = nueva   # se guarda y vale al relanzar
                self.n_montaje_corr += 1
                self.ac_cambio = True
            self.t_montaje_aplicado = ahora
            # la nube va a cambiar: se mide de nuevo desde cero
            self.montaje.err[:] = 0.0
            self.montaje.n = 0.0
            self.montaje.junta = []

    def _paso_montaje(self):
        """Aplica la correccion del montaje de a poco (con cada nube, antes de transformarla)."""
        if self.rcorr_obj is None:
            return
        nueva = self._girar_hacia(T.R_CORR, self.rcorr_obj, "_t_rcorr", 0.1)
        if AC.angulo_grados(nueva @ self.rcorr_obj.T) < 1e-4:
            nueva = self.rcorr_obj
            self.rcorr_obj = None
            self._t_rcorr = None
        T.fijar_calibracion(nueva, T.SESGO_RANGO)

    def _estado_autocalib(self):
        """Guarda la autocalibracion cada 30 s si cambio algo y arma su parte del estado."""
        if not self.autocalib:
            return None
        ahora = time.monotonic()
        if self.ac_cambio and (self.t_ac_guardado is None or ahora - self.t_ac_guardado > 30.0):
            try:
                rot = self.rot_obj if self.rot_obj is not None else (
                    self.rot_guardar if self.rot_guardar is not None else self.calib["rot_imu"])
                montaje = self.rcorr_obj if self.rcorr_obj is not None else (
                    self.rcorr_guardar if self.rcorr_guardar is not None else T.R_CORR)
                AC.guardar(self.ruta_ac, {"rot_imu": rot, "montaje": montaje,
                                          "fecha": time.strftime("%Y-%m-%d_%H:%M:%S")},
                           "go2_sensores: autocalibracion en vivo. Se carga al lanzar. Borrar = de cero\n"
                           "rot_imu: IMU del L1 (ejes de CMU) -> cuerpo; montaje: correccion de la nube (calibrar-lidar + vivo)")
                self.t_ac_guardado = ahora
                self.ac_cambio = False
            except OSError as ex:
                self.get_logger().error("no pude guardar %s: %s" % (self.ruta_ac, ex), throttle_duration_sec=60.0)
        falta_rolido, falta_cabeceo = self.montaje.grados()
        return {"imu_vs_nominal_grados": round(AC.angulo_grados(self.calib["rot_imu"] @ self.rot_nominal.T), 2),
                "correcciones_imu": self.n_rot_corr,
                "montaje": {"falta_rolido": round(falta_rolido, 2), "falta_cabeceo": round(falta_cabeceo, 2),
                            "n": round(self.montaje.n, 1),
                            "confiable": self.montaje.confiable(), "motivo": self.montaje.motivo,
                            "vs_calibrar_lidar_grados": round(AC.angulo_grados(T.R_CORR @ self.R_corr_base.T), 2),
                            "correcciones": self.n_montaje_corr},
                "guardado_hace_s": None if self.t_ac_guardado is None else round(ahora - self.t_ac_guardado, 0),
                "archivo": self.ruta_ac}

    # ---- IMU del cuerpo

    def cb_cuerpo(self, datos):
        """La IMU del cuerpo: da la vertical (para nivelar) y el giro (para saber si esta quieto)."""
        ahora = time.monotonic()
        if ahora - self.t_cuerpo_proc < 0.008:        # llega a 500 Hz, con unos 100 Hz alcanza
            return
        lectura = GR.imu_de_lowstate(bytes(datos) if not isinstance(datos, (bytes, bytearray)) else datos)
        if lectura is None:
            self.n_cuerpo_malos += 1
            return
        self.t_cuerpo_proc = ahora
        self.n_cuerpo += 1
        self.giro_cuerpo = (ahora, lectura[2])
        if self.grav is not None:
            self.grav.cuerpo(ahora, lectura[0], lectura[1])
            if self.pub_arriba is not None and self.grav.up_cuerpo is not None:
                v = Vector3Stamped()
                v.header.stamp = self.get_clock().now().to_msg()
                v.header.frame_id = "body"
                v.vector.x, v.vector.y, v.vector.z = (float(c) for c in self.grav.up_cuerpo)
                self.pub_arriba.publish(v)

    def cb_odom(self, m):
        self.odom = m

    # ---- IMU del L1

    def cb_imu(self, m):
        """Llega la IMU del L1: la gira al cuerpo, le saca los sesgos y la publica para el SLAM."""
        sello_perro = m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec
        if self.desfase(sello_perro, self.get_clock().now().nanoseconds) is None:
            self.est["imu_descartadas"] += 1          # todavia midiendo el desfase
            return
        if sello_perro <= self.ult_imu_ns:
            self.est["imu_descartadas"] += 1          # repetida o atrasada
            return
        self.ult_imu_ns = sello_perro
        giro = (m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z)
        acel = (m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z)
        if self.medir_giro and self.giro_cuerpo is not None and time.monotonic() - self.giro_cuerpo[0] < 0.03:
            c = self.calib
            self.cg.agregar(T.imu_ejes_cmu(giro) - np.array([c["ang_bias_x"], c["ang_bias_y"], c["ang_bias_z"]]),
                            self.giro_cuerpo[1])
        # la IMU del L1 va al cuerpo con la rotacion de verdad (es la que usa FAST-LIO)
        if self.rot_obj is not None:
            self.calib["rot_imu"] = self._girar_hacia(self.calib["rot_imu"], self.rot_obj, "_t_rot", 0.1)
            if AC.angulo_grados(self.calib["rot_imu"] @ self.rot_obj.T) < 1e-4:
                self.calib["rot_imu"] = self.rot_obj
                self.rot_obj = None
        giro_cuerpo, acel_nivelada = T.transformar_imu_nivelado(giro, acel, self.calib)
        # a FAST-LIO la aceleracion va sin el sesgo de CMU (inclinaba la vertical unos 4 grados)
        acel_cruda = self.calib["rot_imu"] @ T.imu_ejes_cmu(acel)
        ahora = time.monotonic()
        cuerpo = self.giro_cuerpo
        giro_cuerpo = self.sesgo.corregir(ahora, giro_cuerpo, None if cuerpo is None else cuerpo[1],
                                          None if cuerpo is None else cuerpo[0])
        sesgo_acel = self.sesgo_acel
        if sesgo_acel is not None and not sesgo_acel.fijo:
            # se mide cuando el cuerpo y el L1 no giran hace medio segundo
            dt = 0.0 if self.t_acel_prev is None else min(max(ahora - self.t_acel_prev, 0.0), 0.05)
            if self.grav is not None and self.sesgo.t_quieto is not None and ahora - self.sesgo.t_quieto >= 0.5 \
                    and self.grav.t_cuerpo is not None and ahora - self.grav.t_cuerpo < 0.5:
                sesgo_acel.agregar(dt, acel_cruda, self.grav.up_cuerpo)
        self.t_acel_prev = ahora
        if self.nivelar:
            self.grav.l1(ahora, acel_nivelada)
            acel_slam = self.grav.vector(ahora)
            for txt in self.grav.avisos:
                self.get_logger().warn(txt)
            self.grav.avisos = []
            if self.t_primera_imu is None:
                self.t_primera_imu = ahora
            # el SLAM arranca recien con la vertical decidida y el sesgo del giro medido (perro quieto).
            # Sin la IMU del cuerpo no se sabe si esta quieto: se espera solo 4 s
            espera = self.espera_sesgo if (cuerpo is not None and ahora - cuerpo[0] < 0.5) else min(4.0, self.espera_sesgo)
            if acel_slam is None or (not self.sesgo.listo() and ahora - self.t_primera_imu < espera):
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
                largo = float(np.linalg.norm(acel_slam))
                acel_slam = acel_slam * (EPS / largo) if largo > 1e-6 else np.array([0.0, 0.0, EPS])
        else:
            acel_slam = None
        if sesgo_acel is not None:
            if not sesgo_acel.fijo:
                txt = sesgo_acel.fijar()         # la primera IMU que sale: FAST-LIO toma su vertical de aca
                if txt:
                    if sesgo_acel.motivo != "corregido":   # una linea de log por nivel (rclpy no deja mezclar)
                        self.get_logger().warn(txt)
                    else:
                        self.get_logger().info(txt)
            acel_cruda = sesgo_acel.corregir(acel_cruda)
        q = T.orientacion_imu((m.orientation.x, m.orientation.y, m.orientation.z, m.orientation.w))
        sello = sello_perro + self.desfase_ns
        imu = Imu()
        imu.header.stamp.sec, imu.header.stamp.nanosec = int(sello // 1_000_000_000), int(sello % 1_000_000_000)
        imu.header.frame_id = "body"
        imu.orientation.x, imu.orientation.y, imu.orientation.z, imu.orientation.w = q
        imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = (float(v) for v in giro_cuerpo)
        imu.linear_acceleration.x, imu.linear_acceleration.y, imu.linear_acceleration.z = (float(v) for v in acel_cruda)
        self.pub_imu_raw.publish(imu)
        # para el SLAM: el giro y la gravedad (sin nivelar, como CMU: aceleracion en cero)
        imu.orientation.x, imu.orientation.y, imu.orientation.z, imu.orientation.w = 0.0, 0.0, 0.0, 1.0
        if acel_slam is None:
            imu.linear_acceleration.x = imu.linear_acceleration.y = imu.linear_acceleration.z = 0.0
        else:
            imu.linear_acceleration.x, imu.linear_acceleration.y, imu.linear_acceleration.z = (float(v) for v in acel_slam)
        self.pub_imu.publish(imu)
        self.est["imu"] += 1
        self.t_ult_imu = time.monotonic()

    # ---- nivel del mapa

    def revisar_nivel(self):
        """Una vez por segundo: cuanto esta inclinado el mapa del SLAM respecto de la gravedad."""
        ahora = time.monotonic()
        nivel = {"nivelado": self.modo, "sesgo_giro": [round(float(v), 4) for v in self.sesgo.sesgo],
                 "sesgo_medido_s": round(self.sesgo.medido_s, 1)}
        if self.grav is not None:
            nivel["fuente"] = self.grav.estado
            nivel["cuerpo_hace_s"] = None if self.grav.t_cuerpo is None else round(ahora - self.grav.t_cuerpo, 2)
            nivel["lowstate_ok"] = self.n_cuerpo
            nivel["lowstate_malos"] = self.n_cuerpo_malos
            dif = self.grav.diferencia()
            nivel["dif_cuerpo_l1"] = None if dif is None else round(dif, 1)
            if self.grav.rpy is not None:
                nivel["roll"] = round(math.degrees(self.grav.rpy[0]), 1)
                nivel["pitch"] = round(math.degrees(self.grav.rpy[1]), 1)
        self.n_cuerpo = self.n_cuerpo_malos = 0
        arriba = None if self.grav is None else self.grav.arriba(ahora)
        pose, self.odom = self.odom, None
        if pose is not None and arriba is not None:
            try:
                if isinstance(pose, (bytes, bytearray)):
                    from rclpy.serialization import deserialize_message
                    pose = deserialize_message(pose, self.Odometry)
                o = pose.pose.pose.orientation
                inclinacion = GR.inclinacion_mapa((o.x, o.y, o.z, o.w), arriba)
                nivel["mapa_inclinado"] = round(inclinacion, 1)
                # en la escalera el SLAM se atrasa un momento: solo cuenta con el perro derecho
                derecho = self.grav.rpy is None or (abs(self.grav.rpy[0]) < 0.14 and abs(self.grav.rpy[1]) < 0.14)
                self.inclinado_s = self.inclinado_s + 1 if (inclinacion > 6.0 and derecho) else 0
                self.desarmado_s = self.desarmado_s + 1 if (inclinacion > 25.0 and derecho) else 0
                if self.desarmado_s == 2:
                    self.get_logger().error("el SLAM se DESARMO (mapa a %.0f grados de la gravedad con el perro derecho): "
                                            "perro PARADO y quieto y 'go2v2 slam-reset'. Si se repite: 'go2v2 lanzar "
                                            "nivelar:=inicio' y manda una grabacion" % inclinacion)
                if self.inclinado_s in (10, 60):
                    self.get_logger().warn("el MAPA esta inclinado %.1f grados respecto de la gravedad hace %d s. "
                                           "Con el perro PARADO y quieto: go2v2 slam-reset" % (inclinacion, self.inclinado_s))
            except Exception as ex:   # es diagnostico: nunca tirar el nodo por esto
                nivel["error"] = str(ex)[:80]
        self.nivel = nivel
        return nivel

    # ---- rotacion de la IMU del L1 (apagado por defecto)

    def revisar_giro(self):
        """Cada 20 s, si medir_giro esta prendido: compara la rotacion medida con la que se usa.
        Si difiere mucho la guarda en ~/.go2_v2/imu_rot.yaml y vale al relanzar."""
        ahora = time.monotonic()
        if not self.medir_giro or ahora - self.t_eval_giro < 20.0:
            return
        self.t_eval_giro = ahora
        movimiento = self.cg.excitacion()
        self.giro_info = {"pares": self.cg.n, "movimiento": [round(float(v), 2) for v in movimiento]}
        medida = self.cg.estimar()
        if medida is None:
            return
        R, error_medida, _ = medida
        en_uso = self.calib["rot_imu"]
        A = np.array([p[0] for p in self.cg.res])
        B = np.array([p[1] for p in self.cg.res])
        error_en_uso = float(np.sqrt(((B - A @ en_uso.T) ** 2).mean()))
        diferencia = CG.angulo_entre(R, en_uso)
        self.giro_info.update({"dif_grados": round(diferencia, 1), "residuo": round(error_medida, 3),
                               "residuo_en_uso": round(error_en_uso, 3)})
        if diferencia > 4.0 and error_medida < 0.85 * error_en_uso:
            if self.R_guardada is None or CG.angulo_entre(R, self.R_guardada) > 2.0:
                try:
                    CG.guardar(self.ruta_rot, R, {"pares": self.cg.n, "residuo": round(error_medida, 3)})
                    self.R_guardada = R
                    self.get_logger().warn("la IMU del L1 esta girada %.0f grados respecto de lo que se usa (giro: error "
                                           "%.2f -> %.2f rad/s). Guarde la rotacion medida en %s: RELANZA la v2 para "
                                           "usarla (go2v2 detener; go2v2 lanzar)"
                                           % (diferencia, error_en_uso, error_medida, self.ruta_rot))
                except OSError as ex:
                    self.get_logger().error("no pude guardar %s: %s" % (self.ruta_rot, ex))

    # ---- estado

    def estado(self):
        """Cada segundo publica como va todo (lo muestra 'go2v2 estado')."""
        info = dict(self.est)
        info["ms"] = round(info["ms"], 2)
        info["demora_ms"] = round(info["demora_ms"], 1)
        ahora = time.monotonic()
        info["nube_hace_s"] = None if self.t_ult_nube is None else round(ahora - self.t_ult_nube, 2)
        info["imu_hace_s"] = None if self.t_ult_imu is None else round(ahora - self.t_ult_imu, 2)
        info["nivel"] = self.revisar_nivel()
        info["calib_lidar"] = self.calib_lidar
        if self.reflejos is not None:
            info["reflejos"] = self.reflejos.estado()
        info["autocalib"] = self._estado_autocalib()
        if self.sesgo_acel is not None:
            info["acel_l1"] = self.sesgo_acel.estado()
        self.revisar_giro()
        info["giro"] = self.giro_info
        self.pub_est.publish(String(data=json.dumps(info)))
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
    nodo = Sensores()
    try:
        rclpy.spin(nodo)
    except KeyboardInterrupt:
        pass
    finally:
        nodo.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
