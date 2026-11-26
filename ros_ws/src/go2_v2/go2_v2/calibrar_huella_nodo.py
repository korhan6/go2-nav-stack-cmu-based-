#!/usr/bin/env python3
"""'go2v2 calibrar-ancho' (con la v2 lanzada): POR DONDE CABE EL PERRO, con una CINTA METRICA (ver huella.py).

31/10 20:53 (Korhan, despues de probar 'tocar la pared'): "yo lo pongo a cierta medida de la pared, el lidar me dice a cuanto
cree, yo tomo la medida manual y meto el input". Tocando no servia: el L1 no ve a menos de 0.3 m y empujando la pared el SLAM
se corre (las patas siguen 'caminando'). Ahora, para cada lado (1 adelante, 2 izquierda, 3 derecha, 4 atras):
  1) pones el perro QUIETO con ese lado a 20-50 cm de una pared (derecho, mirandola de frente o paralelo a ella);
  2) aprietas el numero: el lidar mide 1.5 s a cuanto esta la pared del BORDE del perro (nariz, costado, cola: el que el
     perro cree tener; 20:57, pedido de Korhan) (con /registered_scan, lo mismo
     que usan los planificadores: su error queda adentro);
  3) mides con la cinta del perro a la pared (la nariz, la pata MAS AFUERA de ese costado, la cola) y lo escribes en cm.
  Cuanto ocupa el perro hacia ese lado = (centro a la pared segun el lidar) - (lo de la cinta).
W S Z C lo mueven despacio (X frena; se frena solo si no avanza), A / D lo giran un poquito. P = modo PUERTA (opcional).
G guarda en ~/.go2_v2/huella.yaml: la ruta, el planificador local y el freno lo toman solos en ~3 s (sin relanzar).
"""
import math
import os
import select
import sys
import termios
import time
import tty

import numpy as np

try:
    from . import huella as HU
    from .filtros import xyz_de_nube
except ImportError:                      # corrido por ruta (python3 .../calibrar_huella_nodo.py)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import huella as HU                  # noqa: E402
    from filtros import xyz_de_nube      # noqa: E402

AYUDA = """
  go2v2 calibrar-ancho - por donde cabe el perro, con CINTA METRICA
  ----------------------------------------------------------------------------------------------------------
   1  ADELANTE   nariz mirando una pared, a 30-60 cm          2  IZQUIERDA  costado izquierdo a 20-50 cm de una pared
   3  DERECHA    costado derecho a 20-50 cm de una pared      4  ATRAS      cola a 30-60 cm de una pared (opcional)
      -> el lidar dice a cuanto ve la pared de la nariz / del costado; TU mides con la cinta y escribes los cm
         (adelante: desde la punta de la nariz; costados: desde la pata MAS AFUERA; atras: desde la cola)
   W S Z C  moverlo despacio (adelante, atras, izq., der.)   X frenar   A / D girarlo un poquito   (+ / - velocidad %(v).2f)
   L  RANGO DEL LIDAR (primero!): bola del lidar a 50, 60, 75 y 100 cm de una pared, L cada vez, y mides de la pared al
      CENTRO de la bola. Despues RELANZA 'go2v2 lanzar' (la correccion se carga al lanzar)
   MIENTRAS MIDE (2 s despues de apretar el numero o L) ALEJATE del perro: tus piernas tambien son 'pared' 
   P  puerta (opcional)      G  GUARDAR y salir      Q  salir sin guardar
  ----------------------------------------------------------------------------------------------------------
"""

SUELTO, APRETADO = 1.0, -1.0
TECLA_LADO = {"w": "adelante", "z": "izquierda", "c": "derecha", "s": "atras"}
NUM_LADO = {"1": "adelante", "2": "izquierda", "3": "derecha", "4": "atras"}


def joy_mover(lado, v):
    """Ejes del /joy (mapeo PS4 de CMU) para ir hacia 'lado' a v (fraccion de maxSpeed, 1 m/s), en MANUAL (R2)."""
    a = [0.0, 0.0, SUELTO, 0.0, 0.0, APRETADO, 0.0, 0.0]
    if lado == "adelante":
        a[4] = v
    elif lado == "atras":
        a[4] = -v
    elif lado == "izquierda":
        a[3] = v
    elif lado == "derecha":
        a[3] = -v
    return a


def joy_girar(signo, f=0.35):
    return [signo * f, 0.0, SUELTO, 0.0, 0.0, APRETADO, 0.0, 0.0]


def joy_quieto():
    return [0.0, 0.0, SUELTO, 0.0, 0.0, SUELTO, 0.0, 0.0]


def quat_a_R(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Avance(object):
    """El arrastre lento hacia 'lado'. paso() devuelve None (sigue) o por que se paro: recorrio max_m, paso max_s, o
    NO AVANZA (en los ultimos 'trabado_s' s hizo menos de 'trabado_frac' de lo pedido: esta empujando algo)."""

    DIR = {"adelante": (1.0, 0.0), "atras": (-1.0, 0.0), "izquierda": (0.0, 1.0), "derecha": (0.0, -1.0)}

    def __init__(self, lado, v, t0, c0, yaw0, max_m=1.2, max_s=20.0, arranque_s=2.0, trabado_s=1.2, trabado_frac=0.2):
        self.lado, self.v, self.t0 = lado, float(v), float(t0)
        dx, dy = self.DIR[lado]
        self.u = np.array([math.cos(yaw0) * dx - math.sin(yaw0) * dy, math.sin(yaw0) * dx + math.cos(yaw0) * dy])
        self.c0 = np.asarray(c0[:2], np.float64)
        self.max_m, self.max_s = max_m, max_s
        self.arranque_s, self.trabado_s, self.trabado_frac = arranque_s, trabado_s, trabado_frac
        self.hist = []
        self.hist_dir = []
        self.recorrido = 0.0

    def paso(self, t, c, d_dir=None):
        """c: centro del cuerpo segun el SLAM. d_dir: distancia DIRECTA (nube del L1 de ahora) a lo que tiene hacia
        'lado', si la hay. 31/10 20:44: empujando una pared el SLAM se corre (las patas siguen 'caminando') y parecia que
        avanzaba: con la distancia directa que no baja, se ve que no avanza."""
        d = float(np.dot(np.asarray(c[:2]) - self.c0, self.u))
        self.recorrido = d
        self.hist.append((t, d))
        self.hist = [(tt, dd) for tt, dd in self.hist if t - tt <= self.trabado_s + 0.2]
        if d_dir is not None:
            self.hist_dir.append((t, float(d_dir)))
        self.hist_dir = [(tt, dd) for tt, dd in self.hist_dir if t - tt <= self.trabado_s + 0.4]
        if t - self.t0 >= self.arranque_s and len(self.hist_dir) >= 3:
            viejo = [dd for tt, dd in self.hist_dir if t - tt >= self.trabado_s]
            if viejo and t - self.hist_dir[-1][0] < 0.5 and \
                    viejo[-1] - self.hist_dir[-1][1] < self.trabado_frac * self.v * self.trabado_s:
                return "NO AVANZA"
        if d >= self.max_m:
            return "recorrio %.1f m" % d
        if t - self.t0 >= self.max_s:
            return "%.0f s andando" % self.max_s
        if t - self.t0 >= self.arranque_s:
            viejo = [dd for tt, dd in self.hist if t - tt >= self.trabado_s]
            if viejo and d - viejo[-1] < self.trabado_frac * self.v * self.trabado_s:
                return "NO AVANZA"
        return None


def leer_cm(texto, maximo=150.0):
    """'29', '29.5', '29,5' -> 0.29.. m; None si no se entiende o esta fuera de 3-maximo cm."""
    try:
        v = float(texto.strip().replace(",", ".").replace("cm", ""))
    except ValueError:
        return None
    return v / 100.0 if 3.0 <= v <= maximo else None


NOMBRE_BORDE = {"adelante": "la nariz", "izquierda": "el costado izquierdo", "derecha": "el costado derecho",
                "atras": "la cola"}
DESDE = {"adelante": "la PUNTA DE LA NARIZ", "izquierda": "la pata MAS AFUERA del costado IZQUIERDO",
         "derecha": "la pata MAS AFUERA del costado DERECHO", "atras": "la COLA (lo de mas atras)"}


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Joy, PointCloud2

    if not sys.stdin.isatty():
        print("go2v2 calibrar-ancho necesita una terminal")
        return 1
    # 31/10 20:44: con Ctrl+C rclpy cerraba su contexto ANTES del 'finally' y el ultimo 'quieto' no salia. Sin su manejador
    # de senales, Ctrl+C llega como KeyboardInterrupt y el perro siempre queda quieto
    try:
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    except (ImportError, TypeError):
        rclpy.init()
    nodo = Node("go2_calibrar_huella")
    P = nodo.declare_parameter
    sensor_x = float(P("sensorOffsetX", 0.3).value)
    alto_l1 = float(P("alto_cuerpo", 0.32).value)
    ruta = os.path.expanduser(str(P("archivo", HU.RUTA).value))
    # a 0.15 m/s el Go2 pisa en el sitio (por debajo de ~0.2 no camina): 0.25 por defecto
    v = float(os.environ.get("GO2V2_VEL_HUELLA", "0.25"))
    previa = HU.leer(ruta)
    hu = HU.Huella(previa)
    buf = HU.BufferPuntos()
    est = {"pose": None, "t_pose": -1e9, "t_nube": -1e9}
    pub = nodo.create_publisher(Joy, "/joy", 5)

    def cb_odom(m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        R = quat_a_R(q.x, q.y, q.z, q.w)
        yaw = math.atan2(R[1, 0], R[0, 0])
        pos = np.array([p.x, p.y, p.z])
        centro = pos - sensor_x * np.array([math.cos(yaw), math.sin(yaw), 0.0])
        est["pose"] = (pos, R, yaw, centro)
        est["t_pose"] = time.monotonic()

    def cb_nube(m):
        n = m.width * m.height
        campos = {f.name: f.offset for f in m.fields}
        if n == 0 or not all(k in campos for k in "xyz") or est["pose"] is None:
            return
        xyz, _ = xyz_de_nube(m.data, n, m.point_step, [campos[c] for c in "xyz"])
        buf.agregar(time.monotonic(), xyz, est["pose"][3])
        est["t_nube"] = time.monotonic()

    nodo.create_subscription(Odometry, "/state_estimation", cb_odom, qos_profile_sensor_data)
    nodo.create_subscription(PointCloud2, "/registered_scan", cb_nube, qos_profile_sensor_data)

    def publicar(a):
        j = Joy()
        j.header.stamp = nodo.get_clock().now().to_msg()
        j.header.frame_id = "teclado"            # el guardian lo toma como 'go2v2 manejar' (manual con R2)
        j.axes = [float(x) for x in a]
        j.buttons = [0] * 11
        pub.publish(j)

    def esperar(s):
        t1 = time.monotonic() + s
        while time.monotonic() < t1:
            rclpy.spin_once(nodo, timeout_sec=0.02)

    def frenar():
        for _ in range(4):
            publicar(joy_quieto())
            time.sleep(0.03)

    def cuerpo(desde_s=None):
        if est["pose"] is None:
            return np.zeros((0, 3))
        pos, R, _, _ = est["pose"]
        return HU.al_cuerpo(buf.puntos(time.monotonic(), desde_s), pos, R, sensor_x, alto_l1)

    def borde(lado):
        """Del centro al borde del perro hacia 'lado' (m): lo medido en esta calibracion, si no la huella anterior o la de
        fabrica (0.35 / 0.165)."""
        r = hu.resultado()
        return {"adelante": r["frente"], "atras": r["atras"]}.get(lado, r["medio_ancho"])

    viejo = termios.tcgetattr(sys.stdin)

    def preguntar(texto):
        """Una linea escrita (con el eco normal de la terminal); despues vuelve a las teclas sueltas."""
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, viejo)
        try:
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
            sys.stdout.write("\n" + texto)
            sys.stdout.flush()
            return sys.stdin.readline()
        finally:
            tty.setcbreak(sys.stdin.fileno())

    ruta_cl = os.path.expanduser(str(P("calib_lidar", "~/.go2_v2/calib_lidar.yaml").value))

    def medir_rango():
        """L: el RANGO del L1 contra la cinta (nariz mirando una pared a 30-60 cm). Lo guarda en calib_lidar.yaml (lo aplica
        go2_sensores al LANZAR: hay que relanzar)."""
        try:
            from . import calib_lidar as CL
        except ImportError:
            import calib_lidar as CL
        frenar()
        esperar(0.6)
        t0 = time.monotonic()
        esperar(1.5)
        d = HU.distancia(cuerpo(desde_s=time.monotonic() - t0), "adelante")
        if d is None:
            return "NO: el lidar no ve la pared de adelante (ponla a 40-60 cm de la nariz)"
        d_l1 = d - sensor_x
        if d_l1 < 0.25:
            return "NO: la pared esta muy cerca del lidar (%.0f cm): alejalo a 50 cm o mas" % (100 * d_l1)
        r = preguntar("  RANGO DEL LIDAR: el lidar ve la pared a %.1f cm del CENTRO DEL LIDAR (la bola de la cabeza).\n"
                      "  Mide con la cinta desde el CENTRO de esa bola hasta la pared (derecho, horizontal) y escribe los cm: "
                      % (100 * d_l1))
        cinta = leer_cm(r, 300.0)
        if cinta is None:
            return "cancelado" if not r.strip() else "NO: '%s' no es una medida (cm, entre 3 y 300)" % r.strip()
        c = CL.leer(ruta_cl) or {"roll": 0.0, "pitch": 0.0, "yaw": 0.0, "sesgo": 0.0, "tabla": []}
        # 21:20: el error del L1 depende de la distancia (12 cm de menos a 0.4 m, ~0 a 0.73 m): una TABLA por distancia.
        # 22:45: el rango crudo se saca con lo que go2_sensores APLICA (lo que leyo al lanzar), no con el archivo: cada L lo
        # reescribe y sin relanzar el archivo ya no es lo aplicado (la tabla de las 22:30 salio mal por eso)
        u = CL.leer_en_uso(ruta_cl) or {"sesgo": 0.0, "tabla": []}
        r_crudo = HU.rango_crudo(d_l1, u["sesgo"], u["tabla"])
        corr = cinta - r_crudo
        if abs(corr) > 0.30:
            return "NO: lidar %.1f y cinta %.1f difieren mas de 30 cm: medido mal? (repite con L)" % (100 * d_l1, 100 * cinta)
        if not CL.tabla_creible([(r_crudo, corr)])[0]:
            # 01/11: '118 cm -18.1' entro asi y deformo toda la nube (calib_lidar.tabla_creible)
            return ("NO: a %.0f cm el L1 no se equivoca %.0f cm: la cinta midio otra cosa (tus piernas? otro punto de la "
                    "pared?). Repite con la pared despejada y tu lejos del perro" % (100 * r_crudo, 100 * abs(corr)))
        tabla = HU.tabla_con(HU.tabla_pura(c["sesgo"], c.get("tabla")), r_crudo, corr)
        if os.path.exists(ruta_cl):
            import shutil
            shutil.copy(ruta_cl, ruta_cl + ".antes")
        CL.escribir(ruta_cl, c["roll"], c["pitch"], c["yaw"], 0.0,
                    {"rango": "calibrar-ancho L: ultimo lidar %.1f cm, cinta %.1f cm" % (100 * d_l1, 100 * cinta)},
                    tabla=tabla)
        return ("OK RANGO a %.0f cm: el lidar mide %.1f cm de %s. Tabla: %s. Despues de las L, RELANZA 'go2v2 lanzar'"
                % (100 * cinta, abs(100 * (cinta - d_l1)), "menos" if cinta > d_l1 else "mas",
                   ", ".join("%.0f cm %+.0f" % (100 * k, 100 * v) for k, v in tabla)))

    def medir_con_cinta(lado):
        frenar()
        esperar(0.6)                              # que se quede quieto
        t0 = time.monotonic()
        esperar(1.5)                              # ~22 barridos con el perro quieto
        if time.monotonic() - est["t_pose"] > 1.0 or time.monotonic() - est["t_nube"] > 1.0:
            return "NO: sin pose o sin nube del SLAM (esta corriendo 'go2v2 lanzar'?)"
        d = HU.distancia(cuerpo(desde_s=time.monotonic() - t0), lado)
        nota = ""
        if d is None:                             # el L1 no ve a menos de 0.3 m: lo visto al acercarse (sin empujar nada)
            d = HU.distancia(cuerpo(), lado)
            nota = " (con lo que vio al acercarse: el L1 no ve a menos de 30 cm)"
        if d is None:
            return "NO %s: el lidar no ve una pared hacia ese lado (ponla a 20-60 cm del perro)" % lado
        if d > 1.3:
            return "NO %s: la pared esta a %.0f cm del centro: acercalo (20-50 cm del perro)" % (lado, 100 * d)
        # 31/10 20:57 (Korhan): la medida desde el BORDE del perro (nariz / costado / cola), no desde el centro: lo que
        # se compara con la cinta. El borde = lo que el perro cree que mide hasta ahora (huella anterior o la de fabrica)
        b = borde(lado)
        r = preguntar("  %s: el lidar ve la pared a %.1f cm de %s%s.\n"
                      "  Mide con la cinta desde %s hasta la pared y escribe los cm (Enter solo = cancelar): "
                      % (lado.upper(), 100 * (d - b), NOMBRE_BORDE[lado], nota, DESDE[lado]))
        gap = leer_cm(r)
        if gap is None:
            return "cancelado" if not r.strip() else "NO: '%s' no es una medida (cm, entre 3 y 150)" % r.strip()
        ok, txt = hu.contacto(lado, d - gap)
        dif = 100 * ((d - b) - gap)
        return ("OK " if ok else "NO ") + "lidar %.1f, cinta %.1f: %s" % (
            100 * (d - b), 100 * gap, ("%s %.1f cm mas %s de lo que creia" % (
                NOMBRE_BORDE[lado], abs(dif), "afuera" if dif > 0 else "adentro") if ok and abs(dif) >= 0.5
                else txt if not ok else "coincide"))

    msg = "esperando el lidar y la pose..."
    av = None
    giro = (0, 0.0)               # (signo, hasta)
    puerta = None
    linea_ant = None
    t_cerca, cerca = 0.0, ""
    ds = {}                       # distancia a la pared por lado (cm del centro), cada 0.3 s
    guardar = False
    try:
        tty.setcbreak(sys.stdin.fileno())
        print(AYUDA % {"v": v})
        if previa:
            print("  huella anterior: " + HU.texto(previa))
        while rclpy.ok():
            t = time.monotonic()
            listo, _, _ = select.select([sys.stdin], [], [], 0.05)
            if listo:
                k = sys.stdin.read(1).lower()
                if k in ("q", "\x1b"):
                    break
                if k == "g":
                    guardar = True
                    break
                if k in ("+", "="):
                    v = min(0.50, v + 0.05)
                    msg = "velocidad %.2f m/s" % v
                elif k in ("-", "_"):
                    v = max(0.15, v - 0.05)
                    msg = "velocidad %.2f m/s" % v
                elif k in TECLA_LADO:
                    if est["pose"] is None:
                        msg = "todavia sin pose del SLAM"
                    else:
                        av = Avance(TECLA_LADO[k], v, t, est["pose"][3], est["pose"][2])
                        msg = "moviendo hacia %s: X para frenar" % av.lado
                elif k in ("a", "d"):
                    av = None
                    giro = (1 if k == "a" else -1, t + 0.4)
                elif k in ("x", " "):
                    av = None
                    frenar()
                    msg = "frenado"
                elif k in NUM_LADO:
                    av = None
                    msg = medir_con_cinta(NUM_LADO[k])
                    linea_ant = None
                elif k == "l":
                    av = None
                    msg = medir_rango()
                    linea_ant = None
                elif k == "p":
                    if puerta is None:
                        puerta = HU.MedidorPuerta()
                        msg = "PUERTA: pasalo por la puerta (W o el control) y P al salir"
                    else:
                        av = None
                        frenar()
                        ok, txt = hu.puerta(puerta.resultado())
                        msg = ("OK " if ok else "NO ") + txt
                        puerta = None
            # movimiento
            if av is not None:
                av_lado = av.lado
                motivo = av.paso(t, est["pose"][3]) if est["pose"] is not None else "sin pose"
                # se para solo con la pared a ~15 cm del cuerpo (sin calibrar: la huella de antes): justo para medir
                tope = {"adelante": HU.POR_DEFECTO["frente"] + 0.35, "atras": HU.POR_DEFECTO["atras"] + 0.35}.get(
                    av.lado, HU.POR_DEFECTO["medio_ancho"] + 0.20)
                if not motivo and ds.get(av.lado) is not None and ds[av.lado] < tope:
                    motivo = "PARED"
                if motivo:
                    av = None
                    frenar()
                    msg = {"NO AVANZA": "frenado: no avanza (algo delante?)",
                           "PARED": "frenado cerca de la pared: aprieta %s para medir" % {
                               "adelante": "1", "izquierda": "2", "derecha": "3", "atras": "4"}[av_lado]}.get(
                        motivo, "frenado: " + motivo)
                else:
                    publicar(joy_mover(av.lado, v))
            elif t < giro[1]:
                publicar(joy_girar(giro[0]))
            elif giro[1] > 0:
                giro = (0, 0.0)
                frenar()
            # puerta: el paso mas angosto con el cuerpo adentro
            if puerta is not None and est["pose"] is not None:
                a = puerta.agregar(cuerpo(desde_s=2.0))
                r = puerta.resultado()
                msg = "PUERTA: ahora %s, mas angosto %s  (P al salir)" % (
                    "-" if a is None else "%.0f cm" % (100 * a), "-" if r is None else "%.0f cm" % (100 * r[0]))
            # a cuanto ve las paredes (del centro del perro), para ponerlo a 20-50 cm (cada 0.3 s)
            if t - t_cerca > 0.3 and est["pose"] is not None:
                t_cerca = t
                pc = cuerpo(desde_s=3.0)          # 3 s: lo que entra en la zona ciega del L1 (0.3 m) se vio antes
                ds = {l: HU.distancia(pc, l) for l in HU.LADOS}
                cerca = " ".join("%s %s" % (l[:3], "--" if ds[l] is None else "%3.0f" % (100 * (ds[l] - borde(l))))
                                 for l in HU.LADOS)
            if est["pose"] is not None and msg.startswith("esperando"):
                msg = "listo: pon un lado a 20-50 cm de una pared y aprieta su numero"
            sin = "" if t - est["t_nube"] < 1.0 else " SIN LIDAR"
            estado = ("%s %.2f m" % (av.lado.upper(), av.recorrido)) if av is not None else ("PUERTA" if puerta else "quieto")
            linea = "\r  %-16s| pared a (cm del perro) %s%s | %-62s" % (estado, cerca, sin, msg[:62])
            if linea != linea_ant:
                sys.stdout.write(linea)
                sys.stdout.flush()
                linea_ant = linea
            for _ in range(10):                   # pose + nube llegan ~30 por segundo: atender todo lo pendiente
                rclpy.spin_once(nodo, timeout_sec=0.0)
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, viejo)
        try:
            frenar()
        except Exception as e:      # noqa: BLE001
            print("\n  OJO: no pude mandar 'quieto' (%s): si el perro sigue caminando, frenalo con el control" % e)
    print("")
    for lado in HU.LADOS:
        if hu.med[lado]:
            print("  %-9s %s cm" % (lado, ", ".join("%.1f" % (100 * x) for x in hu.med[lado])))
    if guardar and hu.hay_algo():
        r = hu.resultado()
        HU.guardar(r, ruta)
        print("  GUARDADO en %s:" % ruta)
        print("    " + HU.texto(r))
        print("  la ruta, el planificador local y el freno lo toman solos en ~3 s (no hace falta relanzar)")
    elif guardar:
        print("  no hay medidas: no guarde nada")
    else:
        print("  salir sin guardar" + (" (%d medidas descartadas)" % sum(len(x) for x in hu.med.values())
                                       if hu.hay_algo() else ""))
    nodo.destroy_node()
    rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
