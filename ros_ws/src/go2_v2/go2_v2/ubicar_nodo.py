"""go2_ubicar: el perro se UBICA en el mapa guardado mirando las paredes (logica en localizar.py, probada sin ROS:
pruebas/prueba_localizar.py). Corre con 'go2v2 lanzar mapa:=ultimo'.

Al arrancar, FAST-LIO carga el mapa guardado (congelado) y ESPERA la pose (no publica nada, nada camina). Este nodo:
  1) junta ~1.5 s del L1 con el perro quieto, lo nivela con la gravedad de la IMU del cuerpo y saca la franja de
     paredes;
  2) busca primero cerca de la ULTIMA pose guardada (el perro apagado no se mueve) y del origen del mapa (donde se
     empezo a mapear); si no encaja, en TODO el mapa;
  3) si encaja sin dudas (coincide >= coincide_min y sin otro lugar parecido) le pasa la pose a FAST-LIO
     (/go2/pose_inicial). Si no: 'dudoso' -> marcala en RViz con '2D Pose Estimate' (busca cerca de donde la marcas);
  4) despues VIGILA: con la nube registrada mide cuanto 'coincide' con las paredes del mapa. Si queda abajo de
     'perdido_bajo' mas de 'perdido_s' s, con el perro quieto la busca de nuevo cerca y corrige; si no la encuentra:
     'perdido' -> el guardian no lo deja caminar solo.
  'go2v2 ubicar' = buscar de nuevo en todo el mapa (lo levantaron y lo dejaron en otro lado).

Entradas:  /utlidar/transformed_cloud (el L1 en 'body'), /go2/imu_cuerpo (la vertical), /go2/quieto, /go2/fastlio_estado,
           /state_estimation, /registered_scan, /initialpose (RViz)
Salidas:   /go2/pose_inicial (a FAST-LIO), /go2/ubicar_estado (JSON 1 Hz), servicio /go2/ubicar
"""
import collections
import json
import math
import os
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, PointCloud2
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger

from .filtros import xyz_de_nube
from .localizar import BANDA, MapaParedes, barrido_paredes, leer_pcd


def _xyz(m, max_puntos=6000):
    n = m.width * m.height
    campos = {f.name: f.offset for f in m.fields}
    if n == 0 or not all(c in campos for c in "xyz"):
        return None
    xyz, _ = xyz_de_nube(m.data, n, m.point_step, [campos[c] for c in "xyz"])
    xyz = xyz[np.all(np.isfinite(xyz), axis=1)]
    if len(xyz) > max_puntos:
        xyz = xyz[np.linspace(0, len(xyz) - 1, max_puntos).astype(np.int64)]
    return xyz.astype(np.float64)


class Ubicar(Node):
    def __init__(self):
        super().__init__("go2_ubicar")
        P = self.declare_parameter
        self.ruta = os.path.expanduser(str(P("mapa", "").value))
        self.ruta_pose = os.path.expanduser(str(P("pose_guardada", "~/.go2_v2/mapas/ultima_pose.json").value))
        self.juntar_s = float(P("juntar_s", 1.5).value)
        self.coincide_min = float(P("coincide_min", 0.55).value)
        self.perdido_bajo = float(P("perdido_bajo", 0.30).value)
        self.perdido_s = float(P("perdido_s", 2.0).value)
        self.corregir = bool(P("corregir", True).value)
        self.M = None
        self.firma = None
        self.error = None
        try:
            t0 = time.perf_counter()
            self.M = MapaParedes(leer_pcd(self.ruta))
            st = os.stat(self.ruta)
            self.firma = "%s|%d|%d" % (os.path.basename(self.ruta), st.st_size, int(st.st_mtime))
            self.get_logger().info("mapa %s: piso %.2f m, %d puntos de pared, %.1f x %.1f m (%.1f s)"
                                   % (self.ruta, self.M.piso, len(self.M.paredes), self.M.ancho, self.M.alto,
                                      time.perf_counter() - t0))
        except (OSError, ValueError, KeyError) as e:
            self.error = "no pude leer el mapa %s: %s" % (self.ruta, e)
            self.get_logger().error(self.error)
        self.nubes = collections.deque()          # (t, xyz en 'body')
        self.accs = collections.deque()           # (t, acel)
        self.quieto = None
        self.t_quieto = -1e9
        self.fl = {}
        self.t_fl = -1e9
        self.pose = None                          # (t, x, y, z, yaw) de /state_estimation
        self.reg = None                           # ultima /registered_scan (cruda)
        self.modo = "esperando"
        self.motivo = ""
        self.ultimo = None                        # resultado de la ultima busqueda
        self.coincide = None
        self.t_bajo = None
        self.hilo = None
        self.pedido_global = False
        self.pista_rviz = None
        self.t_reintento = 0.0
        self.t_guardar = 0.0
        self.n_puestas = 0
        self.t_puesta = -1e9
        self.lock = threading.Lock()
        self.pub_pose = self.create_publisher(PoseWithCovarianceStamped, "/go2/pose_inicial", 5)
        self.pub_est = self.create_publisher(String, "/go2/ubicar_estado", 5)
        self.create_subscription(PointCloud2, "/utlidar/transformed_cloud", self.cb_nube, qos_profile_sensor_data)
        self.create_subscription(Imu, "/go2/imu_cuerpo", self.cb_imu, qos_profile_sensor_data)
        self.create_subscription(Bool, "/go2/quieto", self.cb_quieto, 10)
        self.create_subscription(String, "/go2/fastlio_estado", self.cb_fl, 5)
        self.create_subscription(Odometry, "/state_estimation", self.cb_odom, qos_profile_sensor_data)
        self.create_subscription(PointCloud2, "/registered_scan", self.cb_reg, qos_profile_sensor_data, raw=True)
        self.create_subscription(PoseWithCovarianceStamped, "/initialpose", self.cb_rviz, 5)
        self.create_service(Trigger, "/go2/ubicar", self.srv_ubicar)
        self.create_timer(0.5, self.ciclo)
        self.create_timer(1.0, self.publicar_estado)

    # ------------------------------------------------------------------------------------------------ entradas
    def ahora(self):
        return time.monotonic()

    def cb_nube(self, m):
        xyz = _xyz(m)
        if xyz is None:
            return
        t = self.ahora()
        with self.lock:
            self.nubes.append((t, xyz))
            while self.nubes and t - self.nubes[0][0] > 3.0:
                self.nubes.popleft()

    def cb_imu(self, m):
        t = self.ahora()
        a = m.linear_acceleration
        self.accs.append((t, (a.x, a.y, a.z)))
        while self.accs and t - self.accs[0][0] > 1.0:
            self.accs.popleft()

    def cb_quieto(self, m):
        self.quieto, self.t_quieto = bool(m.data), self.ahora()

    def cb_fl(self, m):
        try:
            self.fl, self.t_fl = json.loads(m.data), self.ahora()
        except ValueError:
            pass

    def cb_odom(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (self.ahora(), p.x, p.y, p.z, yaw)

    def cb_reg(self, m):
        self.reg = m

    def cb_rviz(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pista_rviz = (p.x, p.y, yaw)
        self.get_logger().info("RViz: el perro esta cerca de (%.2f, %.2f) mirando %.0f grados: busco ahi"
                               % (p.x, p.y, math.degrees(yaw)))

    def srv_ubicar(self, _req, res):
        if self.M is None:
            res.success, res.message = False, self.error or "sin mapa"
            return res
        self.pedido_global = True
        res.success, res.message = True, "busco al perro en TODO el mapa (tenelo quieto ~2 s)"
        return res

    # ------------------------------------------------------------------------------------------------ utilidades
    def quieto_ahora(self):
        return self.quieto is None or (self.quieto and self.ahora() - self.t_quieto < 1.0)

    def esperando_pose(self):
        return self.ahora() - self.t_fl < 3.0 and bool(self.fl.get("esperando_pose"))

    def barrido(self, segundos):
        """Las nubes de los ultimos 'segundos' juntas, niveladas: (xy de paredes, piso del barrido) o (None, None)."""
        t = self.ahora()
        with self.lock:
            nubes = [x for tt, x in self.nubes if t - tt <= segundos]
        if len(nubes) < 3:
            return None, None
        arriba = None
        if len(self.accs) > 20:
            arriba = np.mean([a for _, a in self.accs], axis=0)
        return barrido_paredes(np.vstack(nubes), arriba=arriba)

    def leer_guardada(self):
        try:
            with open(self.ruta_pose) as f:
                d = json.load(f)
            if d.get("mapa") == self.firma:
                return (float(d["x"]), float(d["y"]), float(d["yaw"]))
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None

    def guardar_pose(self):
        if self.pose is None:
            return
        _, x, y, z, yaw = self.pose
        try:
            os.makedirs(os.path.dirname(self.ruta_pose), exist_ok=True)
            tmp = self.ruta_pose + ".tmp"
            with open(tmp, "w") as f:
                json.dump({"mapa": self.firma, "x": x, "y": y, "z": z, "yaw": yaw, "fecha": time.time()}, f)
            os.replace(tmp, self.ruta_pose)
        except OSError:
            pass

    def poner(self, x, y, yaw, piso_barrido, texto):
        z = self.M.piso - piso_barrido if piso_barrido is not None else self.M.piso + 0.32
        m = PoseWithCovarianceStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = "map"
        m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z = float(x), float(y), float(z)
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.pub_pose.publish(m)
        self.n_puestas += 1
        self.t_puesta = self.ahora()
        self.get_logger().warn("UBICADO (%s): (%.2f, %.2f) mirando %.0f grados" % (texto, x, y, math.degrees(yaw)))

    # ------------------------------------------------------------------------------------------------ busquedas
    def lanzar(self, fn, *args):
        self.hilo = threading.Thread(target=fn, args=args, daemon=True)
        self.hilo.start()

    def buscar_inicio(self, pistas, solo_global=False):
        """Al arrancar / 'go2v2 ubicar': las pistas primero, despues todo el mapa."""
        xy, piso = self.barrido(self.juntar_s)
        if xy is None or len(xy) < 30:
            self.modo, self.motivo = "esperando", "pocos puntos de pared en el lidar (llega /utlidar/transformed_cloud?)"
            return
        self.modo = "buscando"
        r = None
        if not solo_global:
            for nombre, p in pistas:
                if p is None:
                    continue
                r = self.M.buscar(xy, pista=p)
                if r is not None and r["coincide"] >= self.coincide_min:
                    r["como"] = nombre
                    break
                r = None
        if r is None:
            r = self.M.buscar(xy)
            if r is not None:
                r["como"] = "todo el mapa"
        self.ultimo = r
        if r is None:
            self.modo, self.motivo = "dudoso", "no pude buscar"
            return
        if r["coincide"] >= self.coincide_min and not (r["como"] == "todo el mapa" and r["ambiguo"]):
            self.poner(r["x"], r["y"], r["yaw"], piso, "%s, coincide %.0f%%" % (r["como"], 100 * r["coincide"]))
            self.modo, self.motivo = "ubicado", r["como"]
            self.coincide = r["coincide"]
            self.t_bajo = None
            return
        self.modo = "dudoso"
        self.motivo = ("hay dos lugares parecidos (%.0f%% y %.0f%%)" % (100 * r["coincide"], 100 * r["segundo"])
                       if r["ambiguo"] else "lo mejor coincide %.0f%% (quiero %.0f%%)"
                       % (100 * r["coincide"], 100 * self.coincide_min))
        self.get_logger().warn("NO SE DONDE ESTA EL PERRO: %s. Marcalo en RViz con '2D Pose Estimate' (la flecha donde "
                               "esta y hacia donde mira) o movelo un poco y 'go2v2 ubicar'" % self.motivo)

    def buscar_rviz(self, pista):
        xy, piso = self.barrido(self.juntar_s)
        if xy is None or len(xy) < 30:
            self.poner(pista[0], pista[1], pista[2], None, "RViz tal cual: sin lidar para afinar")
            self.modo, self.motivo = "ubicado", "RViz"
            return
        r = self.M.buscar(xy, pista=pista, radio=1.0, grados=45.0)
        self.ultimo = r
        if r is not None and r["coincide"] >= 0.45:
            self.poner(r["x"], r["y"], r["yaw"], piso, "RViz afinado, coincide %.0f%%" % (100 * r["coincide"]))
            self.coincide = r["coincide"]
        else:
            self.poner(pista[0], pista[1], pista[2], piso, "RViz tal cual: cerca no encaja (%.0f%%)"
                       % (100 * (r["coincide"] if r else 0)))
        self.modo, self.motivo = "ubicado", "RViz"
        self.t_bajo = None

    def buscar_cerca(self, pose, coincide_ahora):
        """Perdido con el perro quieto: buscar cerca de donde cree que esta y corregir si encaja mucho mejor."""
        xy, piso = self.barrido(1.0)
        if xy is None or len(xy) < 30:
            return
        r = self.M.buscar(xy, pista=(pose[1], pose[2], pose[4]), radio=1.0, grados=35.0)
        self.ultimo = r
        if r is not None and r["coincide"] >= self.coincide_min and r["coincide"] >= (coincide_ahora or 0) + 0.2:
            self.poner(r["x"], r["y"], r["yaw"], piso, "CORREGIDO: se habia corrido %.2f m, coincide %.0f%% -> %.0f%%"
                       % (math.hypot(r["x"] - pose[1], r["y"] - pose[2]), 100 * (coincide_ahora or 0),
                          100 * r["coincide"]))
            self.modo, self.motivo = "ubicado", "corregido"
            self.t_bajo = None
        else:
            self.modo = "perdido"
            self.motivo = ("no encaja con el mapa (%.0f%%) y cerca no lo encuentro: 'go2v2 ubicar' o RViz"
                           % (100 * (coincide_ahora or 0)))
            self.get_logger().error("PERDIDO: " + self.motivo, throttle_duration_sec=10.0)

    # ------------------------------------------------------------------------------------------------ lazo
    def coincide_ahora(self):
        """Fraccion de los puntos de pared de la nube registrada (marco del mapa) sobre las paredes del mapa."""
        m = self.reg
        if m is None or isinstance(m, (bytes, bytearray)) and len(m) == 0:
            return None, 0
        if isinstance(m, (bytes, bytearray)):
            from rclpy.serialization import deserialize_message
            m = deserialize_message(m, PointCloud2)
        xyz = _xyz(m, 8000)
        if xyz is None:
            return None, 0
        z = xyz[:, 2] - self.M.piso
        xy = xyz[(z > BANDA[0]) & (z < BANDA[1]), :2]
        if self.pose is not None:
            r = np.hypot(xy[:, 0] - self.pose[1], xy[:, 1] - self.pose[2])
            xy = xy[(r > 0.4) & (r < 10.0)]
        return self.M.coincide(xy), len(xy)

    def ciclo(self):
        if self.M is None:
            self.modo, self.motivo = "sin_mapa", self.error or ""
            return
        if self.hilo is not None and self.hilo.is_alive():
            return
        t = self.ahora()
        if self.pista_rviz is not None:
            p, self.pista_rviz = self.pista_rviz, None
            self.lanzar(self.buscar_rviz, p)
            return
        if self.pedido_global:
            self.pedido_global = False
            self.lanzar(self.buscar_inicio, [], True)
            return
        if self.esperando_pose() or (self.modo in ("esperando", "dudoso", "buscando") and self.pose is None):
            # FAST-LIO esperando la pose: buscar (con el perro quieto; si no hay /go2/quieto, igual)
            if self.modo == "dudoso" and t < self.t_reintento:
                return
            if t - self.t_puesta < 3.0:
                return                              # FAST-LIO todavia no la tomo (su estado llega cada ~1 s)
            if not self.quieto_ahora():
                self.modo, self.motivo = "esperando", "esperando que el perro este quieto"
                return
            with self.lock:
                juntado = (t - self.nubes[0][0]) if self.nubes else 0.0
            if juntado < self.juntar_s:
                self.modo, self.motivo = "esperando", "juntando el lidar"
                return
            self.t_reintento = t + 15.0
            self.lanzar(self.buscar_inicio, [("la ultima pose guardada", self.leer_guardada()),
                                             ("el origen del mapa", (0.0, 0.0, 0.0))])
            return
        if self.pose is None or t - self.pose[0] > 2.0:
            return
        # ubicado: vigilar
        c, n = self.coincide_ahora()
        if c is None or n < 60:
            return                                  # casi sin paredes a la vista: no se puede juzgar
        self.coincide = c
        if self.modo != "perdido":
            self.modo = "ubicado"
        if c < self.perdido_bajo:
            if self.t_bajo is None:
                self.t_bajo = t
            if t - self.t_bajo > self.perdido_s:
                if self.modo != "perdido":
                    self.modo = "perdido"
                    self.motivo = "lo que ve no encaja con el mapa (%.0f%%): quieto hasta ubicarlo" % (100 * c)
                    self.get_logger().error("PERDIDO: " + self.motivo)
                if self.corregir and self.quieto_ahora() and t >= self.t_reintento:
                    self.t_reintento = t + 5.0
                    self.lanzar(self.buscar_cerca, self.pose, c)
        else:
            self.t_bajo = None
            if self.modo == "perdido" and c >= self.coincide_min:
                self.modo, self.motivo = "ubicado", "volvio a encajar"
        if c >= 0.5 and t - self.t_guardar > 2.0 and self.quieto_ahora():
            self.t_guardar = t
            self.guardar_pose()

    def publicar_estado(self):
        d = {"modo": self.modo, "motivo": self.motivo, "coincide": None if self.coincide is None
             else round(self.coincide, 3), "mapa": self.ruta, "puestas": self.n_puestas,
             "esperando_pose": self.esperando_pose()}
        if self.ultimo is not None:
            d["ultima_busqueda"] = {k: self.ultimo.get(k) for k in ("x", "y", "yaw", "coincide", "segundo", "ambiguo",
                                                                    "ms", "como", "candidatos")}
        self.pub_est.publish(String(data=json.dumps(d)))


def main():
    rclpy.init()
    n = Ubicar()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
