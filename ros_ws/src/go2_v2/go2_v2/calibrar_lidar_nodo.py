"""'go2v2 calibrar-lidar': mide el L1 contra el cuerpo del Go2 y lo deja corregido (logica en calib_lidar.py, probada
sin ROS: pruebas/prueba_calib_lidar.py). Corre con la v2 lanzada ('go2v2 lanzar'), en la terminal (pregunta cosas).

  1) perro DE PIE y QUIETO en piso plano, con paredes a la vista (una pieza, no el medio de un salon enorme);
  2) mide 3 s; despues le pide que lo gires ~90 grados con el control y mide otra vez (3-4 rumbos: asi separa la
     pendiente del piso del error de montaje del L1);
  3) muestra a que distancia ve cada pared: medi UNA con la cinta (o el ancho entre dos paralelas) y escribila;
  4) dice que esta bien y que no (montaje, distancias, ruido del domo, reflejos del piso, IMU) y guarda la correccion
     en ~/.go2_v2/calib_lidar.yaml (go2_sensores la aplica al lanzar: hay que relanzar).

Parametros: ancho (m, cinta entre dos paredes paralelas), pared (m, de la pared de ADELANTE al centro del domo del L1),
vistas (4), segundos (3), interactivo (true), guardar (preguntar / si / no).
"""
import json
import math
import os
import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, PointCloud2
from std_msgs.msg import Bool, String

from . import calib_lidar as CL
from .filtros import xyz_de_nube

RUTA = "~/.go2_v2/calib_lidar.yaml"


def verde(t):
    return "\033[1;32m%s\033[0m" % t


def rojo(t):
    return "\033[1;31m%s\033[0m" % t


def amarillo(t):
    return "\033[1;33m%s\033[0m" % t


class Calibrar(Node):
    def __init__(self):
        super().__init__("go2_calibrar_lidar")
        P = self.declare_parameter
        self.ancho = float(P("ancho", 0.0).value)
        self.pared = float(P("pared", 0.0).value)
        self.n_vistas = int(P("vistas", 4).value)
        self.segundos = float(P("segundos", 3.0).value)
        self.interactivo = bool(P("interactivo", True).value)
        self.guardar = str(P("guardar", "preguntar").value)
        self.ruta = os.path.expanduser(str(P("archivo", RUTA).value))
        self.lock = threading.Lock()
        self.juntando = False
        self.nubes = []
        self.accs, self.giros = [], []
        self.quietos = []
        self.n_nubes = 0
        self.n_imu = 0
        self.quieto = None
        self.patas = {}
        self.sensores = {}
        self.rumbo = 0.0              # giro z integrado (rad) desde que arranco
        self.sesgo_z = 0.0
        self.t_imu = None
        self.create_subscription(PointCloud2, "/utlidar/transformed_cloud", self.cb_nube, qos_profile_sensor_data)
        self.create_subscription(Imu, "/go2/imu_cuerpo", self.cb_imu, qos_profile_sensor_data)
        self.create_subscription(Bool, "/go2/quieto", self.cb_quieto, 10)
        self.create_subscription(String, "/go2/patas_estado", lambda m: self._json(m, "patas"), 5)
        self.create_subscription(String, "/go2/sensores_estado", lambda m: self._json(m, "sensores"), 5)

    def _json(self, m, campo):
        try:
            setattr(self, campo, json.loads(m.data))
        except ValueError:
            pass

    def cb_nube(self, m):
        self.n_nubes += 1
        if not self.juntando:
            return
        n = m.width * m.height
        campos = {f.name: f.offset for f in m.fields}
        if n == 0 or not all(c in campos for c in "xyz"):
            return
        xyz, _ = xyz_de_nube(m.data, n, m.point_step, [campos[c] for c in "xyz"])
        with self.lock:
            self.nubes.append(xyz.astype(np.float64))

    def cb_imu(self, m):
        self.n_imu += 1
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        g = (m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z)
        if self.t_imu is not None and 0 < t - self.t_imu < 0.1:
            self.rumbo += (g[2] - self.sesgo_z) * (t - self.t_imu)
        self.t_imu = t
        if self.juntando:
            with self.lock:
                self.accs.append((m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z))
                self.giros.append(g)

    def cb_quieto(self, m):
        self.quieto = bool(m.data)
        if self.juntando:
            self.quietos.append(self.quieto)

    # --------------------------------------------------------------------------------------------------------
    def juntar(self):
        with self.lock:
            self.nubes, self.accs, self.giros, self.quietos = [], [], [], []
        self.juntando = True
        time.sleep(self.segundos)
        self.juntando = False
        with self.lock:
            return list(self.nubes), np.array(self.accs), np.array(self.giros), list(self.quietos)


def preguntar(texto, interactivo, defecto=""):
    if not interactivo:
        return defecto
    try:
        return input(texto).strip()
    except EOFError:
        return defecto


def numero(t):
    try:
        v = float(t.replace(",", "."))
        return v if v > 0 else None
    except (ValueError, AttributeError):
        return None


def correr(n):
    rng = np.random.default_rng(1)
    viejo = CL.leer(n.ruta)
    print(verde("CALIBRACION DEL L1 contra el cuerpo del Go2"))
    if viejo:
        print("ya hay una calibracion (%s): rolido %.2f, cabeceo %.2f grados, sesgo %.1f cm. La nube que llega YA la trae: "
              "esto mide lo que FALTA" % (n.ruta, viejo["roll"], viejo["pitch"], 100 * viejo["sesgo"]))
    t0 = time.time()
    while time.time() - t0 < 6.0 and (n.n_nubes < 5 or n.n_imu < 50):
        time.sleep(0.2)
    if n.n_nubes < 5:
        print(rojo("no llega /utlidar/transformed_cloud: esta lanzada la v2 ('go2v2 lanzar')?"))
        return 1
    if n.n_imu < 50:
        print(rojo("no llega /go2/imu_cuerpo (go2_patas): sin la IMU del cuerpo no puedo medir el montaje"))
        return 1
    vistas, primera, ruidos, giros_quieto, accs_todas = [], None, [], [], []
    for k in range(n.n_vistas):
        if k == 0:
            msg = ("\nVISTA 1: el perro DE PIE, QUIETO, en piso plano y con paredes alrededor. Enter para medir: ")
        else:
            msg = ("\nVISTA %d: gira el perro ~90 grados con el control (en el sitio) y dejalo QUIETO. Enter para medir "
                   "('listo' para terminar): " % (k + 1))
        r = preguntar(msg, n.interactivo)
        if r.lower().startswith("l") and k > 0:
            break
        for intento in range(3):
            nubes, accs, giros, quietos = n.juntar()
            if len(accs) < 50 or len(nubes) < 3:
                print(rojo("  llegaron %d nubes y %d IMU en %.0f s: reviso otra vez" % (len(nubes), len(accs), n.segundos)))
                continue
            mov = float(np.linalg.norm(giros.std(0))) + float(np.linalg.norm(accs.std(0))) / 10
            q = np.mean(quietos) if quietos else 1.0
            if q < 0.8 or mov > 0.15:
                print(amarillo("  se esta moviendo (quieto %.0f%% del tiempo): dejalo quieto, mido otra vez" % (100 * q)))
                time.sleep(1.0)
                continue
            break
        else:
            print(rojo("  no pude medir quieto: sigo con lo que hay"))
            if len(accs) < 50 or len(nubes) < 3:
                continue
        p = np.vstack(nubes)
        arriba = accs.mean(0)
        giros_quieto.append(giros.mean(0))
        accs_todas.append(accs)
        n.sesgo_z = float(np.mean([g[2] for g in giros_quieto]))
        pl = CL.piso(p, rng)
        if pl is None:
            print(rojo("  no encuentro el piso (esta parado? hay piso libre a 0.5-2.5 m?)"))
            continue
        e = CL.error_vista(pl["n"], arriba)
        vistas.append((e[0], e[1], n.rumbo))
        ru = CL.ruido(p, pl["n"], pl["d"])
        ru = {k2: v / len(nubes) for k2, v in ru.items()}
        ruidos.append(ru)
        print("  rumbo %4.0f grados | L1 a %.1f cm del piso | piso: espesor %.1f cm | piso vs gravedad: %.2f grados"
              % (math.degrees(n.rumbo), 100 * pl["alto"], 100 * pl["rms"], math.degrees(float(np.linalg.norm(e)))))
        if primera is None:
            primera = (p, pl)
    if not vistas:
        print(rojo("no pude medir nada"))
        return 1

    # ------------------------------------------------------------------------------------ resultados
    print(verde("\n=== RESULTADO ==="))
    m = CL.montaje(vistas)
    dr, dp = math.degrees(m["roll"]), math.degrees(m["pitch"])
    tot = math.hypot(dr, dp)
    print("MONTAJE del L1 (lo que falta corregir): rolido %+.2f, cabeceo %+.2f grados (%.2f en total)" % (dr, dp, tot))
    if m["separados"]:
        print("  separado de la pendiente del piso (%.2f grados) con %d rumbos; residuo %.2f grados"
              % (m["pendiente_grados"], m["vistas"], m["residuo_grados"]))
    else:
        print(amarillo("  con un solo rumbo (o rumbos muy parecidos) la pendiente del piso queda mezclada: para separarla "
                       "medi girando el perro 3-4 veces ~90 grados"))
    corregir_montaje = tot >= 0.3 and (m["separados"] or tot >= 1.0) and m["residuo_grados"] < 0.5
    if tot < 0.3:
        print(verde("  bien montado (menos de 0.3 grados): no hace falta corregir"))
    elif not corregir_montaje:
        print(amarillo("  no lo corrijo: mediciones poco parejas (residuo %.2f) o un solo rumbo" % m["residuo_grados"]))
    else:
        print(amarillo("  HAY QUE CORREGIRLO: con el L1 torcido, girando en un pasillo la pose se corre (simulado: 3 grados"
                       " = 3 m)"))

    # distancias
    p, pl = primera
    ps = CL.paredes(p, pl["n"], pl["d"], rng)
    sesgo_res = None
    if ps:
        print("DISTANCIAS (vista 1, del centro del L1 a cada pared):")
        for w in ps:
            print("  %-9s %.3f m   (espesor %.1f cm, %d puntos)" % (CL.nombre_direccion(w["direccion"]), w["dist"],
                                                                   100 * w["rms"], w["puntos"]))
        a = CL.ancho_entre(ps)
        cinta_ancho = n.ancho or None
        cinta_pared = n.pared or None
        if a is not None and cinta_ancho is None and cinta_pared is None:
            nombres = (CL.nombre_direccion(ps[a[1]]["direccion"]), CL.nombre_direccion(ps[a[2]]["direccion"]))
            cinta_ancho = numero(preguntar("  ancho entre las paredes %s y %s medido con CINTA (m, Enter = saltar): "
                                           % nombres, n.interactivo))
        if a is not None and cinta_ancho:
            sesgo_res = (a[0] - cinta_ancho) / max(a[3], 0.5)
            print("  ancho: L1 %.3f m, cinta %.3f m -> el L1 mide %+.1f cm de mas en cada distancia" % (a[0], cinta_ancho,
                                                                                                   100 * sesgo_res))
        else:
            adel = [w for w in ps if CL.nombre_direccion(w["direccion"]) == "ADELANTE"]
            if adel and cinta_pared is None:
                cinta_pared = numero(preguntar("  distancia con CINTA de la pared de ADELANTE al CENTRO del domo del L1 "
                                               "(m, Enter = saltar): ", n.interactivo))
            if adel and cinta_pared:
                sesgo_res = (adel[0]["dist"] - cinta_pared) / max(adel[0]["cos"], 0.5)
                print("  pared de adelante: L1 %.3f m, cinta %.3f m -> %+.1f cm (con la cinta al centro del domo +-1 cm)"
                      % (adel[0]["dist"], cinta_pared, 100 * sesgo_res))
        if sesgo_res is not None and abs(sesgo_res) < 0.01:
            print(verde("  las distancias del L1 estan bien (menos de 1 cm): no se corrigen"))
            sesgo_res = None
        elif sesgo_res is not None and abs(sesgo_res) > 0.10:
            print(rojo("  %+.0f cm es demasiado para el L1 (+-2 cm): revisa la medida con la cinta. No lo corrijo"
                       % (100 * sesgo_res)))
            sesgo_res = None
        if any(w["rms"] > 0.03 for w in ps):
            print(amarillo("  paredes 'gruesas' (mas de 3 cm): ruido alto o el SLAM movido mientras media"))
    else:
        print(amarillo("DISTANCIAS: no veo paredes claras (planos verticales) desde aca"))

    # ruido
    ru = {k: float(np.mean([r[k] for r in ruidos])) for k in ruidos[0]}
    print("RUIDO por nube: %.1f puntos sueltos cerca del perro (domo), %.1f puntos bajo el piso (reflejos)"
          % (ru["sueltos_cerca"], ru["bajo_piso"]))
    if ru["sueltos_cerca"] > 8:
        print(amarillo("  muchos puntos sueltos pegados al perro: DOMO SUCIO o rayado (limpialo con microfibra y alcohol "
                       "isopropilico). Esos puntos son los 'obstaculos fantasma' que frenan al perro"))
    else:
        print(verde("  domo limpio"))
    if ru["bajo_piso"] > 15:
        print(amarillo("  muchos puntos BAJO el piso: piso brillante (porcelanato, encerado) o vidrio: reflejos. go2_terreno "
                       "los descarta si quedan solos, pero un reflejo grande puede verse como un pozo"))
    # IMU
    g = np.mean(giros_quieto, axis=0)
    acc_n = float(np.mean([np.linalg.norm(a, axis=1).mean() for a in accs_todas]))
    print("IMU DEL CUERPO quieta: giro %.2f %.2f %.2f grados/s (sesgo; FAST-LIO lo estima solo), |acel| %.2f m/s2"
          % (*(math.degrees(v) for v in g), acc_n))
    if abs(acc_n - 9.81) > 0.25:
        print(amarillo("  la aceleracion quieta deberia dar ~9.81: %.2f (IMU descalibrada?)" % acc_n))
    cruce = (n.patas or {}).get("imu_l1_vs_cuerpo")
    if cruce:
        print("IMU DEL L1 vs la del cuerpo (go2_patas, caminando): atraso %s ms, rotacion %s grados"
              % (cruce.get("atraso_ms"), cruce.get("rot_grados")))

    # guardar
    if not corregir_montaje and sesgo_res is None:
        print(verde("\nNada que corregir. Listo."))
        return 0
    R_old = CL.matriz_correccion(viejo)
    R_res = CL.rot_vec([m["roll"], m["pitch"], 0.0]) if corregir_montaje else np.eye(3)
    roll, pitch, yaw = (math.degrees(v) for v in CL.rpy_de(R_res @ R_old))
    sesgo = (viejo["sesgo"] if viejo else 0.0) + (sesgo_res or 0.0)
    print("\nCORRECCION TOTAL: rolido %.2f, cabeceo %.2f, rumbo %.2f grados; sesgo del rango %.1f cm"
          % (roll, pitch, yaw, 100 * sesgo))
    if n.guardar == "no":
        return 0
    if n.guardar != "si":
        r = preguntar("Guardo en %s? [S/n] " % n.ruta, n.interactivo, "s")
        if r.lower().startswith("n"):
            print("no guardado")
            return 0
    CL.escribir(n.ruta, roll, pitch, yaw, sesgo,
                {"vistas": m["vistas"], "pendiente_piso_grados": round(m["pendiente_grados"], 2),
                 "residuo_grados": round(m["residuo_grados"], 3), "alto_L1_m": round(pl["alto"], 3),
                 "ruido_sueltos_por_nube": round(ru["sueltos_cerca"], 1), "bajo_piso_por_nube": round(ru["bajo_piso"], 1)})
    print(verde("guardado. RELANZA la v2 para que se aplique (go2v2 detener; go2v2 lanzar) y corre esto otra vez: "
                "tiene que dar ~0"))
    return 0


def main():
    rclpy.init()
    n = Calibrar()
    ex = MultiThreadedExecutor(num_threads=2)
    ex.add_node(n)
    hilo = threading.Thread(target=ex.spin, daemon=True)
    hilo.start()
    try:
        r = correr(n)
    except KeyboardInterrupt:
        r = 1
    finally:
        ex.shutdown()
        n.destroy_node()
        rclpy.try_shutdown()
    sys.exit(r)


if __name__ == "__main__":
    main()
