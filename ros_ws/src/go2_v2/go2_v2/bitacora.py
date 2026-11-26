#!/usr/bin/env python3
"""go2_bitacora (09/11): el LOG de la navegacion, a un archivo que se puede leer despues (o mandarselo a Claude).

  Escribe en  ~/go2v2/ros_ws/src/go2_v2/bitacora/nav_AAAAMMDD_HHMMSS.log   (dentro del Docker: /ws/src/go2_v2/bitacora)
  y deja      ~/go2v2/ros_ws/src/go2_v2/bitacora/ultimo.log  = copia del de esta sesion (se reescribe al cerrar y cada 10 s)

Que anota:
  * META        cada meta nueva (/goal_point) y cada waypoint de la ruta (/way_point)
  * GUARDIAN    cada vez que cambia por que esta parado / frena / pausa / bloqueo (de /go2/guardian_estado)
  * PLANLOCAL   cada vez que cambia el motivo del planificador local (sin camino, sin terreno, ...) y la holgura
  * METAS       cada vez que cambia el estado de go2_metas (ruta, sin ruta, ...)
  * ROS         todos los WARN / ERROR de todos los nodos (/rosout) + los INFO de cuerpo / medidas / ruta / freno
  * CADA 2 s    con una meta activa: donde esta, cuanto se movio, que pide CMU (/cmd_vel), que manda el guardian
  * TRABADO     si hay meta y en TRABADO_S segundos no avanza TRABADO_M: un bloque con TODO lo ultimo de cada nodo
                (eso es lo que hay que mirar cuando "no se mueve")

Corre como script desde el launch (bitacora:=false lo apaga): no hace falta 'go2v2 instalar'.
"""
import datetime
import json
import math
import os
import shutil
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from geometry_msgs.msg import PointStamped, TwistStamped
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import Log
from std_msgs.msg import String

TRABADO_S = 6.0      # s sin avanzar (con meta) para escribir el bloque TRABADO
TRABADO_M = 0.10     # m que tiene que avanzar en ese tiempo
CADA_S = 2.0         # s entre lineas de estado con meta activa
NIVEL = {10: "DEBUG", 20: "INFO", 30: "WARN", 40: "ERROR", 50: "FATAL"}
INFO_UTIL = ("escalera", "ESCALERA", "BAJADA", "SUBIDA", "medidas_robot", "cuerpo", "freno de cercania", "ruta (A*)", "fantasmas", "huella", "listo")
# campos de /go2/guardian_estado que dicen POR QUE no se mueve (cambian -> se anota al instante)
GUARDIAN_CLAVE = ("parado_por", "freno", "bloqueado", "pausa", "acostado", "sentado", "manual", "slam_dudoso",
                  "slam_corrido", "salto", "vueltas", "incoherente", "deriva", "no_gira", "quieto_patas", "en_meta",
                  "escalera", "docking", "marcha", "omni")


def carpeta():
    for base in (os.path.realpath(__file__), os.path.abspath(__file__)):
        raiz = os.path.dirname(os.path.dirname(base))
        if os.path.isdir(raiz) and os.access(raiz, os.W_OK):
            return os.path.join(raiz, "bitacora")
    return "/ws/src/go2_v2/bitacora"


def r(v, n=2):
    return None if v is None else round(float(v), n)


class Bitacora(Node):
    def __init__(self):
        super().__init__("go2_bitacora")
        self.dir = carpeta()
        os.makedirs(self.dir, exist_ok=True)
        self.ruta = os.path.join(self.dir, datetime.datetime.now().strftime("nav_%Y%m%d_%H%M%S.log"))
        self.f = open(self.ruta, "a", buffering=1)
        self.t0 = time.monotonic()
        self.pose = None            # (x, y, yaw, t)
        self.meta = None            # (x, y, t)
        self.wp = None
        self.cmd = None             # (vx, vy, wz, t)  lo que pide CMU / planlocal
        self.est = {"guardian": None, "planlocal": None, "metas": None}
        self.t_est = {"guardian": 0.0, "planlocal": 0.0, "metas": 0.0}
        self.clave = {"guardian": None, "planlocal": None, "metas": None}
        self.ultimos_warn = []
        self.ref = None             # (x, y, t) para saber si avanza
        self.trabado_avisado = False
        self.t_linea = 0.0

        self.create_subscription(PointStamped, "/goal_point", self.cb_meta, 5)
        self.create_subscription(PointStamped, "/way_point", self.cb_wp, 5)
        self.create_subscription(TwistStamped, "/cmd_vel", self.cb_cmd, 10)
        self.create_subscription(Odometry, "/state_estimation", self.cb_odom, qos_profile_sensor_data)
        self.create_subscription(String, "/go2/guardian_estado", lambda m: self.cb_est("guardian", m), 5)
        self.create_subscription(String, "/go2/planlocal_estado", lambda m: self.cb_est("planlocal", m), 5)
        self.create_subscription(String, "/go2/metas_estado", lambda m: self.cb_est("metas", m), 5)
        self.create_subscription(String, "/go2/llegada", self.cb_llegada, 5)
        self.create_subscription(Log, "/rosout", self.cb_rosout, 100)
        # 09/11: escaleras. Lo que ve go2_terreno (/go2/escalera) y lo que hace go2_escaleras (/go2/escalera_estado)
        self.create_subscription(String, "/go2/escalera", self.cb_escalera, 5)
        self.create_subscription(String, "/go2/escalera_estado", lambda m: self.cb_cambio("ESC-ESTADO", m), 5)
        self.create_subscription(String, "/go2/terreno_estado", lambda m: self.cb_cambio("TERRENO", m), 5)
        self.esc_vista = None
        self.t_esc = 0.0
        self.cambio_prev = {}
        self.create_timer(0.5, self.revisar)
        self.create_timer(10.0, self.copiar_ultimo)
        self.escribir("INICIO", "bitacora en %s (trabado = %.0f s sin avanzar %.0f cm con meta)"
                      % (self.ruta, TRABADO_S, 100 * TRABADO_M))
        self.medidas_actuales()
        self.get_logger().info("go2_bitacora: escribiendo en %s" % self.ruta)

    # ------------------------------------------------------------------ escribir
    def escribir(self, tipo, texto):
        t = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-4]
        try:
            self.f.write("%s %-9s %s\n" % (t, tipo, texto))
        except (OSError, ValueError):
            pass

    def copiar_ultimo(self):
        try:
            self.f.flush()
            shutil.copyfile(self.ruta, os.path.join(self.dir, "ultimo.log"))
        except OSError:
            pass

    def medidas_actuales(self):
        try:
            sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
            import huella as HU                      # noqa: E402
            m, av = HU.leer_medidas()
            self.escribir("MEDIDAS", HU.texto_medidas(m) if m is not None else "; ".join(av))
            for a in av or []:
                self.escribir("MEDIDAS", a)
        except Exception as e:                       # noqa: BLE001
            self.escribir("MEDIDAS", "no pude leer medidas_robot.py: %s" % e)

    # ------------------------------------------------------------------ entradas
    def cb_meta(self, m):
        self.meta = (m.point.x, m.point.y, time.monotonic())
        self.trabado_avisado = False
        self.ref = None if self.pose is None else (self.pose[0], self.pose[1], time.monotonic())
        d = "" if self.pose is None else " (a %.2f m)" % math.hypot(m.point.x - self.pose[0], m.point.y - self.pose[1])
        self.escribir("META", "nueva meta x=%.2f y=%.2f%s" % (m.point.x, m.point.y, d))

    def cb_wp(self, m):
        nuevo = (round(m.point.x, 1), round(m.point.y, 1))
        if nuevo != self.wp:
            self.wp = nuevo
            self.escribir("WAYPOINT", "x=%.2f y=%.2f" % (m.point.x, m.point.y))

    def cb_cmd(self, m):
        self.cmd = (m.twist.linear.x, m.twist.linear.y, m.twist.angular.z, time.monotonic())

    def cb_odom(self, m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (m.pose.pose.position.x, m.pose.pose.position.y, yaw, time.monotonic())

    def cb_llegada(self, m):
        # 09/11: go2_metas lo publica a 5 Hz ({"llego": false} casi siempre): solo cuenta cuando llega, una vez por meta
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        if d.get("llego") and self.meta is not None:
            t = time.monotonic() - self.meta[2]
            self.escribir("LLEGADA", "llego en %.0f s (%s)" % (t, m.data))
            self.meta = None

    def cb_est(self, quien, m):
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        self.est[quien], self.t_est[quien] = d, time.monotonic()
        if quien == "guardian":
            clave = {k: d.get(k) for k in GUARDIAN_CLAVE}
        else:   # lo que no es numero (motivo, estado, modo...) + si hay holgura o no
            clave = {k: v for k, v in d.items() if not isinstance(v, (int, float)) or isinstance(v, bool)}
            if "holgura" in d and isinstance(d["holgura"], (int, float)):
                clave["holgura_cero"] = d["holgura"] <= 0.0
        if clave != self.clave[quien]:
            antes = self.clave[quien] or {}
            cambios = {k: v for k, v in clave.items() if antes.get(k, "__") != v and (antes or v not in (None, False))}
            self.clave[quien] = clave
            if quien == "guardian":
                self.escribir("GUARDIAN", json.dumps(cambios, ensure_ascii=False) if cambios else "todo normal (nada lo para)")
            else:
                self.escribir(quien.upper(), json.dumps(d, ensure_ascii=False))

    def cb_escalera(self, m):
        """Lo que ve el terreno: cada vez que cambia el tipo (nada / subida / bajada) y cada 1 s mientras ve algo."""
        try:
            d = json.loads(m.data)
        except ValueError:
            d = {"raw": m.data}
        tipo = d.get("tipo") if isinstance(d, dict) else None
        t = time.monotonic()
        if tipo != self.esc_vista or (tipo and t - self.t_esc >= 1.0):
            self.esc_vista, self.t_esc = tipo, t
            self.escribir("ESCALERA", "ve: %s" % json.dumps(d, ensure_ascii=False)[:400])

    def cb_cambio(self, tipo, m):
        """Anota un JSON solo cuando cambia lo que no es numero (estado, motivo...)."""
        try:
            d = json.loads(m.data)
        except ValueError:
            d = {"raw": m.data}
        clave = {k: v for k, v in d.items() if not isinstance(v, (int, float)) or isinstance(v, bool)} \
            if isinstance(d, dict) else d
        if clave != self.cambio_prev.get(tipo):
            self.cambio_prev[tipo] = clave
            self.escribir(tipo, json.dumps(d, ensure_ascii=False)[:500])

    def cb_rosout(self, m):
        if m.name == "go2_bitacora":
            return
        txt = m.msg if len(m.msg) < 400 else m.msg[:400] + "..."
        if m.level >= 30:
            self.escribir("ROS-" + NIVEL.get(m.level, str(m.level)), "[%s] %s" % (m.name, txt))
            self.ultimos_warn = (self.ultimos_warn + ["[%s] %s" % (m.name, txt)])[-8:]
        elif m.level == 20 and any(k in m.msg for k in INFO_UTIL):
            self.escribir("ROS-INFO", "[%s] %s" % (m.name, txt))

    # ------------------------------------------------------------------ cada 0.5 s
    def resumen(self):
        t = time.monotonic()
        p = self.pose
        partes = []
        if p is not None:
            partes.append("pos (%.2f, %.2f) rumbo %.0f°%s" % (p[0], p[1], math.degrees(p[2]),
                                                              "" if t - p[3] < 1.0 else " [odom VIEJA %.1f s]" % (t - p[3])))
        else:
            partes.append("SIN /state_estimation")
        if self.meta is not None and p is not None:
            partes.append("meta a %.2f m" % math.hypot(self.meta[0] - p[0], self.meta[1] - p[1]))
        if self.cmd is not None:
            c = self.cmd
            partes.append("cmd_vel vx %.2f vy %.2f wz %.2f%s" % (c[0], c[1], c[2], "" if t - c[3] < 0.5 else " [VIEJO %.1f s]" % (t - c[3])))
        else:
            partes.append("SIN /cmd_vel")
        g = self.est["guardian"]
        if g:
            partes.append("guardian: orden %s parado_por=%s freno=%s" % (g.get("orden"), g.get("parado_por"), g.get("freno")))
        pl = self.est["planlocal"]
        if pl:
            partes.append("planlocal: %s holgura %s" % (pl.get("motivo"), pl.get("holgura")))
        return " | ".join(partes)

    def revisar(self):
        t = time.monotonic()
        if self.meta is None:
            return
        if t - self.t_linea >= CADA_S:
            self.t_linea = t
            self.escribir("ESTADO", self.resumen())
        if self.pose is None:
            return
        if self.ref is None:
            self.ref = (self.pose[0], self.pose[1], t)
            return
        if math.hypot(self.pose[0] - self.ref[0], self.pose[1] - self.ref[1]) >= TRABADO_M:
            if self.trabado_avisado:
                self.escribir("SIGUE", "volvio a avanzar")
            self.ref, self.trabado_avisado = (self.pose[0], self.pose[1], t), False
        elif t - self.ref[2] >= TRABADO_S and not self.trabado_avisado:
            self.trabado_avisado = True
            self.escribir("TRABADO", "=" * 60)
            self.escribir("TRABADO", "%.0f s sin avanzar %.0f cm con la meta puesta" % (t - self.ref[2], 100 * TRABADO_M))
            self.escribir("TRABADO", self.resumen())
            for quien in ("guardian", "planlocal", "metas"):
                d = self.est[quien]
                self.escribir("TRABADO", "%s (hace %.1f s): %s" % (quien, t - self.t_est[quien],
                                                                  json.dumps(d, ensure_ascii=False) if d else "NADA (el nodo no publica?)"))
            for w in self.ultimos_warn:
                self.escribir("TRABADO", "ultimo aviso: " + w)
            self.escribir("TRABADO", "=" * 60)
            self.copiar_ultimo()

    def cerrar(self):
        self.escribir("FIN", "cierre")
        self.copiar_ultimo()
        try:
            self.f.close()
        except OSError:
            pass


def main():
    rclpy.init()
    n = Bitacora()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, Exception):          # noqa: BLE001
        pass
    finally:
        n.cerrar()
        try:
            n.destroy_node()
            rclpy.try_shutdown()
        except Exception:                            # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
