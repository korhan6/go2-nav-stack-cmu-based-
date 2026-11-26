#!/usr/bin/env python3
"""go2_mapa_denso (10/11, traido de go2v3): el mapa "lindo", como lo arma UNITREE (el pcd_save de point_lio_unilidar):
TODAS las nubes registradas por el SLAM (aca FAST-LIO, con las patas y la odometria de Unitree), una encima de otra, sin
filtrar. Es lo que RViz muestra como 'Mapa denso' (/go2/mapa_denso: un punto cada 3 cm, color por altura). La navegacion NO lo usa.
10/11 noche: antes RViz acumulaba /registered_scan crudo (Decay 1000 s) y ahi entraba TODO, tambien las nubes de los giros
en el sitio y de los golpes: el mapa se veia deformado. Ahora RViz muestra solo lo que paso la compuerta.
Compuerta como go2_mapa: con un golpe (/go2/mapa_ok) o el SLAM dudoso (guardian: salto, deriva...) la nube no entra.

  escucha  /registered_scan, /go2/mapa_ok, /go2/guardian_estado
           /go2/guardar_denso (std_msgs/String) -> guarda ya. Tambien guarda solo cuando 'go2v2 mapa' guarda el suyo
  guarda   ~/.go2_v2/mapas/denso_FECHA.pcd (x y z intensity: CloudCompare o 'go2v3 ver')
           ~/.go2_v2/mapas/denso_ultimo.pcd, y cada 'auto_s' s denso_en_curso.pcd
  Al cerrar (Ctrl+C) guarda. Si el SLAM se reinicia (slam-reset: deja de llegar la nube > 'corte_s' s), el de antes se
  guarda aparte y empieza otro. Corre como script (no hace falta 'go2v2 instalar'). mapa_denso:=false lo apaga.
"""
import array
import datetime
import json
import os
import shutil
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Bool, String

CARPETA = os.path.expanduser("~/.go2_v2/mapas")


def nube_a_numpy(m):
    """PointCloud2 -> (n, 4) float32 x y z intensity (la intensidad 0 si no viene)."""
    n = m.width * m.height
    if n == 0:
        return np.zeros((0, 4), np.float32)
    campos = {f.name: f.offset for f in m.fields}
    if not all(c in campos for c in "xyz"):
        return None
    crudo = np.frombuffer(bytes(m.data), np.uint8)[:n * m.point_step].reshape(n, m.point_step)
    out = np.zeros((n, 4), np.float32)
    for i, c in enumerate(("x", "y", "z", "intensity")):
        if c in campos:
            o = campos[c]
            out[:, i] = crudo[:, o:o + 4].copy().view(np.float32).ravel()
    ok = np.isfinite(out[:, :3]).all(1)
    return out[ok]


def escribir_pcd(ruta, P):
    """x y z intensity, binario (como pcl::PCDWriter::writeBinary de Unitree). Entero o nada (.tmp + rename)."""
    P = np.ascontiguousarray(P, np.float32)
    n = len(P)
    cab = ("# .PCD v0.7 - go2v2 mapa denso (estilo Unitree: todas las nubes del SLAM)\nVERSION 0.7\n"
           "FIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH %d\nHEIGHT 1\n"
           "VIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\nDATA binary\n" % (n, n))
    tmp = ruta + ".tmp"
    with open(tmp, "wb") as f:
        f.write(cab.encode("ascii"))
        f.write(P.tobytes())
    os.replace(tmp, ruta)
    return n


def leer_pcd(ruta):
    """Los .pcd binarios de este nodo (x y z intensity, F 4) o de Unitree / FAST-LIO con campos F 4 -> (n, 4) float32."""
    with open(ruta, "rb") as f:
        cab = {}
        while True:
            lin = f.readline()
            if not lin:
                raise ValueError("cabecera incompleta")
            p = lin.decode("ascii", "replace").strip().split()
            if not p or p[0].startswith("#"):
                continue
            cab[p[0].upper()] = p[1:]
            if p[0].upper() == "DATA":
                break
        if cab["DATA"][0].lower() != "binary":
            raise ValueError("solo PCD binario (DATA %s)" % cab["DATA"][0])
        campos, tam, tipo = cab["FIELDS"], [int(x) for x in cab["SIZE"]], cab["TYPE"]
        if any(t != "F" or z != 4 for t, z in zip(tipo, tam)):
            raise ValueError("campos que no son float32: %s %s" % (tipo, tam))
        n = int(cab["POINTS"][0])
        a = np.frombuffer(f.read(n * 4 * len(campos)), np.float32).reshape(n, len(campos))
    out = np.zeros((n, 4), np.float32)
    for j, c in enumerate("xyz"):
        out[:, j] = a[:, campos.index(c)]
    if "intensity" in campos:
        out[:, 3] = a[:, campos.index("intensity")]
    return out


def voxel(P, lado):
    """Un punto por voxel (el primero): solo si la memoria se llena."""
    k = np.floor(P[:, :3] / lado).astype(np.int64)
    k -= k.min(0)
    clave = (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]
    _, i = np.unique(clave, return_index=True)
    return P[np.sort(i)]


class MapaUnitree(Node):
    def __init__(self):
        super().__init__("go2_mapa_denso")
        P = self.declare_parameter
        self.auto_s = float(P("auto_s", 120.0).value)
        self.corte_s = float(P("corte_s", 3.0).value)
        self.max_puntos = int(P("max_puntos", 40_000_000).value)   # ~640 MB; arriba de esto: 1 punto cada 1 cm
        os.makedirs(CARPETA, exist_ok=True)
        self.partes = []
        self.n = 0
        self.t_ult = None
        # 19/11: girando en el sitio FAST-LIO (go2.girar_quieto) NO publica la nube a proposito (hasta varios s): eso
        # no es un reinicio del SLAM. Antes, un giro de 4 s cortaba el mapa y en RViz 'se borraba'
        self.t_girando = -1e9
        self.girando = False
        self.corte_giro_s = float(P("corte_giro_s", 15.0).value)
        self.t_ini = time.time()
        self.t_auto = time.time()
        self.n_auto = 0
        self.nubes = 0
        self.tramo = 1
        self.nombre = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        q = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(PointCloud2, "/registered_scan", self.cb_nube, q)
        self.create_subscription(String, "/go2/guardar_denso", self.cb_guardar, 5)
        self.create_subscription(Bool, "/go2/mapa_ok", self.cb_ok, 10)
        self.create_subscription(String, "/go2/guardian_estado", self.cb_guardian, 5)
        self.create_subscription(Bool, "/go2/girando", self.cb_girando, 10)
        self.mapa_ok, self.t_mapa_ok = True, None
        self.guardian, self.t_guardian = {}, None
        self.salteadas = 0
        self.ult_mtime = self._mtime_ultimo()     # 'go2v2 mapa' -> mapa_ultimo.pcd cambia -> se guarda tambien este
        self.pub = self.create_publisher(String, "/go2/mapa_denso_estado", 5)
        # para RViz: un punto por voxel de 'voxel_rviz' m (lo que paso la compuerta), cada 'cada_rviz' s
        self.voxel_rviz = float(P("voxel_rviz", 0.03).value)
        self.pub_nube = self.create_publisher(PointCloud2, "/go2/mapa_denso", 1)
        self.vistas = set()
        self.vis_pts = []
        self.vis_n_pub = -1
        # 19/11: con un mapa guardado (lanzar mapa:=NOMBRE / ultimo) RViz no mostraba NADA del mapa cargado ("iniciandolo con
        # mapa aparece sin mapa"): se muestran los .pcd densos de ese mapa (los copia 'go2v2 lanzar' a 'cargar_dir'). Solo
        # para ver: no entran en lo que se guarda (eso sigue siendo lo de esta sesion)
        self.cargado = None
        d = os.path.expanduser(str(P("cargar_dir", "").value))
        if d and os.path.isdir(d):
            partes = []
            for f in sorted(os.listdir(d)):
                if f.endswith(".pcd"):
                    try:
                        partes.append(leer_pcd(os.path.join(d, f)))
                    except (OSError, ValueError) as e:
                        self.get_logger().warn("no pude leer %s: %s" % (f, e))
            if partes:
                self.cargado = np.concatenate(partes)
                self.agregar_rviz(self.cargado)
                self.get_logger().info("muestro el mapa guardado: %d puntos de %d archivo(s) de %s"
                                       % (len(self.cargado), len(partes), d))
        self.marco = "camera_init"
        self.create_timer(float(P("cada_rviz", 3.0).value), self.publicar_rviz)
        self.create_timer(1.0, self.revisar)
        self.get_logger().info("go2_mapa_denso: junta TODAS las nubes del SLAM (como el pcd_save de Unitree) -> "
                               "%s/denso_*.pcd. Se guarda con 'go2v2 mapa' y al cerrar" % CARPETA)

    def _mtime_ultimo(self):
        try:
            return os.path.getmtime(os.path.join(CARPETA, "mapa_ultimo.pcd"))
        except OSError:
            return None

    def cb_girando(self, m):
        self.girando = bool(m.data)
        if self.girando:
            self.t_girando = time.time()

    def cb_ok(self, m):
        self.mapa_ok, self.t_mapa_ok = bool(m.data), time.time()

    def cb_guardian(self, m):
        try:
            self.guardian, self.t_guardian = json.loads(m.data), time.time()
        except ValueError:
            pass

    def sano(self):
        t = time.time()
        if self.t_mapa_ok is not None and t - self.t_mapa_ok < 1.0 and not self.mapa_ok:
            return False
        g = self.guardian
        return not (self.t_guardian is not None and t - self.t_guardian < 2.0 and
                    any(g.get(k) for k in ("salto", "deriva", "slam_corrido", "slam_dudoso", "incoherente")))

    def cb_nube(self, m):
        p = nube_a_numpy(m)
        if p is None or len(p) == 0:
            return
        ahora = time.time()
        hueco = None if self.t_ult is None else ahora - self.t_ult
        giro = self.girando or (hueco is not None and ahora - self.t_girando < hueco + 1.0)
        if hueco is not None and hueco > self.corte_s and giro and hueco <= self.corte_giro_s:
            self.get_logger().info("la nube se corto %.1f s por un giro en el sitio: sigo con el mismo mapa" % hueco)
        elif hueco is not None and hueco > self.corte_s and self.n > 0:
            self.get_logger().warn("la nube de Point-LIO se corto %.0f s (se reinicio?): guardo el mapa de antes aparte y "
                                   "empiezo otro (el SLAM nuevo tiene otro origen)" % (ahora - self.t_ult))
            self.guardar("tramo%d" % self.tramo)
            self.partes, self.n, self.nubes = [], 0, 0
            self.vistas, self.vis_pts = set(), []
            if self.cargado is not None:
                self.agregar_rviz(self.cargado)
            self.tramo += 1
        self.t_ult = ahora
        if not self.sano():
            self.salteadas += 1
            return
        self.partes.append(p)
        self.n += len(p)
        self.marco = m.header.frame_id or self.marco
        self.agregar_rviz(p)
        self.nubes += 1
        if self.n > self.max_puntos:
            todo = voxel(np.concatenate(self.partes), 0.01)
            self.get_logger().warn("mapa de %d puntos: lo dejo en 1 punto por cm (%d) para no llenar la memoria"
                                   % (self.n, len(todo)))
            self.partes, self.n = [todo], len(todo)

    def agregar_rviz(self, p):
        k = np.floor(p[:, :3] / self.voxel_rviz).astype(np.int64) + (1 << 20)
        clave = (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]
        _, i = np.unique(clave, return_index=True)
        nuevos = [j for j, c in zip(i.tolist(), clave[i].tolist()) if c not in self.vistas]
        if nuevos:
            self.vistas.update(clave[nuevos].tolist())
            self.vis_pts.append(p[nuevos])

    def publicar_rviz(self):
        if len(self.vis_pts) > 1:
            self.vis_pts = [np.concatenate(self.vis_pts)]
        if not self.vis_pts or len(self.vis_pts[0]) == self.vis_n_pub:
            return
        P = np.ascontiguousarray(self.vis_pts[0], np.float32)
        self.vis_n_pub = len(P)
        m = PointCloud2()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = self.marco
        m.height, m.width = 1, len(P)
        m.fields = [PointField(name=c, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                    for i, c in enumerate(("x", "y", "z", "intensity"))]
        m.is_bigendian, m.point_step, m.row_step, m.is_dense = False, 16, 16 * len(P), True
        buf = array.array("B")
        buf.frombytes(P.tobytes())
        m.data = buf
        self.pub_nube.publish(m)

    def juntar(self):
        if len(self.partes) > 1:
            self.partes = [np.concatenate(self.partes)]
        return self.partes[0] if self.partes else np.zeros((0, 4), np.float32)

    def guardar(self, motivo=""):
        P = self.juntar()
        if len(P) == 0:
            self.get_logger().warn("no hay mapa todavia (llega /registered_scan? el perro quieto ~2 s al arrancar)")
            return None
        sufijo = ("_" + motivo) if motivo else ""
        ruta = os.path.join(CARPETA, "denso_%s%s.pcd" % (self.nombre, sufijo))
        t0 = time.time()
        n = escribir_pcd(ruta, P)
        shutil.copy(ruta, os.path.join(CARPETA, "denso_ultimo.pcd"))
        lo, hi = P[:, :3].min(0), P[:, :3].max(0)
        info = {"puntos": int(n), "nubes": self.nubes, "segundos": round(time.time() - self.t_ini),
                "tamano_m": [round(float(v), 1) for v in hi - lo], "archivo": ruta}
        with open(ruta[:-4] + ".json", "w") as f:
            json.dump(info, f, indent=1)
        self.get_logger().warn("MAPA DENSO GUARDADO: %s (%d puntos, %.1f x %.1f x %.1f m, %.1f s). Verlo: go2v3 ver" % (
            ruta, n, info["tamano_m"][0], info["tamano_m"][1], info["tamano_m"][2], time.time() - t0))
        return ruta

    def cb_guardar(self, _m):
        self.guardar()

    def revisar(self):
        ahora = time.time()
        if self.n > 0 and ahora - self.t_auto > self.auto_s and self.n > 1.1 * self.n_auto:
            self.t_auto = ahora
            self.n_auto = self.n
            try:
                escribir_pcd(os.path.join(CARPETA, "denso_en_curso.pcd"), self.juntar())
            except OSError as e:
                self.get_logger().error("no pude guardar en_curso.pcd: %s" % e)
        mt = self._mtime_ultimo()
        if mt is not None and mt != self.ult_mtime:
            self.ult_mtime = mt
            self.guardar()                         # 'go2v2 mapa' acaba de guardar el suyo
        self.pub.publish(String(data=json.dumps({"puntos": self.n, "nubes": self.nubes, "tramo": self.tramo,
                                                 "salteadas": self.salteadas,
                                                 "edad_nube_s": None if self.t_ult is None else round(ahora - self.t_ult, 1)})))


def main():
    rclpy.init()
    n = MapaUnitree()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, Exception):  # noqa: BLE001 (ExternalShutdownException al Ctrl+C)
        pass
    finally:
        try:
            n.guardar()
        except Exception as e:  # noqa: BLE001
            print("go2_mapa_denso: no pude guardar al cerrar: %s" % e, flush=True)
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
