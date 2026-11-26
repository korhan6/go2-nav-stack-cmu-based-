"""19/11 DOCKING EN CAJA en lazo cerrado, sin el perro y sin ROS: el nodo go2_aruco DE VERDAD (aruco_nodo.py, con un ROS
de mentira) contra un Go2 simulado con sus manias, un SLAM que se corre, FOTOS SINTETICAS del codigo (se dibuja el ArUco
con la camara del Go2 y lo detecta OpenCV de verdad, con 0.1 s de atraso) y la nube del lidar de la caja.

Mide en cada corrida: cuanto queda corrido el cuerpo del eje REAL de la caja (nariz y cola), torcido, a cuanto del fondo,
si toco una pared, y que sale despues bien para atras.

    python3 pruebas/prueba_docking_caja.py          (20 corridas al azar)
    python3 pruebas/prueba_docking_caja.py 5 -v     (5, con el log del nodo)
"""
import faulthandler
import math
import os
import sys
import time
import types

import numpy as np

faulthandler.dump_traceback_later(1500, exit=True)
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import prueba_nodos_sin_ros as NR                     # noqa: E402  (instala el ROS de mentira)

for _mod, _ts in (("sensor_msgs.msg", ("Image", "CompressedImage", "Joy", "PointCloud2")),
                  ("std_msgs.msg", ("Empty", "String")), ("geometry_msgs.msg", ("PointStamped", "TwistStamped")),
                  ("nav_msgs.msg", ("Odometry",)), ("std_srvs.srv", ("Trigger",)),
                  ("unitree_api.msg", ("Request", "Response"))):
    _m = sys.modules.setdefault(_mod, types.ModuleType(_mod))
    for _t in _ts:
        if not hasattr(_m, _t):
            setattr(_m, _t, NR.tipo(_t))
if not hasattr(sys.modules["std_srvs.srv"].Trigger, "Request"):
    sys.modules["std_srvs.srv"].Trigger.Request = NR.tipo("TriggerRequest")
sys.modules.setdefault("rclpy.serialization", types.ModuleType("rclpy.serialization")).deserialize_message = \
    lambda b, t: b
import cv2                                            # noqa: E402
from go2_v2 import aruco as AR                        # noqa: E402
from go2_v2 import aruco_nodo as AN                   # noqa: E402

VERBOSO = "-v" in sys.argv
DURO = "duro" in sys.argv               # perro que se va mas de lado y de rumbo, SLAM que se corre el doble
SIN_COSTADOS = "sin_costados" in sys.argv   # el lidar no ve las paredes de los costados (caja baja / de tela)
CODIGO_15 = "codigo15" in sys.argv      # imprimieron el de 15 cm: tiene que NO entrar
MARCO = "marco" in sys.argv             # 19/11 noche: la caja de Korhan: MARCO de madera abierto (dos listones por costado,
#                                         un travesano atras a la altura del codigo, tablas en el piso y una tabla baja en la boca)
N_CORRIDAS = next((int(a) for a in sys.argv[1:] if a.isdigit()), 20)

# ---------------------------------------------------------------- el perro (medidas de huella.py por defecto)
MEDIO, FRENTE, ATRAS = 0.155, 0.35, 0.35             # el cuerpo real (la huella dice 0.165 de medio ancho: margen)
SENSOR_X, ALTO_L1, CAM_DX, CAM_DZ = 0.30, 0.32, 0.038, 0.090
W, H = 1280, 720
K, D = AR.intrinsecas(W, H)


class Reloj(object):
    t = 1000.0


def textura():
    A = cv2.aruco
    dic = A.getPredefinedDictionary(A.DICT_4X4_50)
    m = A.generateImageMarker(dic, 0, 240) if hasattr(A, "generateImageMarker") else A.drawMarker(dic, 0, 240)
    tex = np.full((400, 400), 255, np.uint8)
    tex[80:320, 80:320] = m
    return tex, np.array([[80, 80], [320, 80], [320, 320], [80, 320]], np.float32)


TEX, TEX_ESQ = textura()


class Mundo(object):
    """La caja (fondo, dos costados) en algun lugar del cuarto, el codigo pegado en el fondo."""

    def __init__(self, rng):
        self.rng = rng
        ang = rng.uniform(-math.pi, math.pi)
        self.n = np.array([math.cos(ang), math.sin(ang)])            # del fondo hacia afuera
        self.tg = np.array([-self.n[1], self.n[0]])
        self.B = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1)])  # medio del fondo (adentro)
        self.ancho = rng.uniform(0.41, 0.43)                         # 5-6 cm por lado con el perro de 31 cm
        self.fondo = rng.uniform(0.85, 0.95)
        self.alto_caja = rng.uniform(0.35, 0.6)
        self.off_codigo = rng.uniform(-0.025, 0.025)                 # el codigo pegado un poco corrido del medio
        self.alto_codigo = ALTO_L1 + CAM_DZ + rng.uniform(-0.04, 0.04)
        self.M = self.B + self.off_codigo * self.tg

    def paredes(self):
        h = self.ancho / 2
        B, n, tg, F = self.B, self.n, self.tg, self.fondo
        return [(B + h * tg, B - h * tg), (B + h * tg, B + h * tg + F * n), (B - h * tg, B - h * tg + F * n)]

    def nube(self, n_pts=1200):
        """Lo que ve el L1 de la caja (puntos en las paredes, 1 cm de ruido) + piso + una pared del cuarto atras."""
        if MARCO:
            return self.nube_marco(n_pts)
        out = []
        for i, (p0, p1) in enumerate(self.paredes()):
            if SIN_COSTADOS and i > 0:
                continue
            k = n_pts // 3
            t = self.rng.random(k)
            p = np.outer(1 - t, p0) + np.outer(t, p1)
            z = self.rng.uniform(0.0, self.alto_caja, k)
            out.append(np.c_[p + self.rng.normal(0, 0.007, (k, 2)), z])
        k = 800
        p = self.B[None, :] + np.outer(self.rng.uniform(-2, 2, k), self.tg) + np.outer(self.rng.uniform(0.1, 2.5, k), self.n)
        out.append(np.c_[p, self.rng.normal(0, 0.01, k)])             # piso
        p0 = self.B - 0.6 * self.n
        p = p0[None, :] + np.outer(self.rng.uniform(-2, 2, 400), self.tg)
        out.append(np.c_[p, self.rng.uniform(0, 2.2, 400)])           # la pared del cuarto detras de la caja
        return np.vstack(out)

    def nube_marco(self, n_pts):
        h, B, n, tg, F, r = self.ancho / 2, self.B, self.n, self.tg, self.fondo, self.rng
        out = []

        def tabla(p0, p1, z0, z1, k):
            t = r.random(k)
            p = np.outer(1 - t, p0) + np.outer(t, p1)
            return np.c_[p + r.normal(0, 0.007, (k, 2)), r.uniform(z0, z1, k)]
        for lado in (1, -1):                                        # dos listones por costado
            p0, p1 = B + lado * h * tg, B + lado * h * tg + F * n
            out += [tabla(p0, p1, 0.15, 0.24, 150), tabla(p0, p1, 0.36, 0.45, 150)]
            out.append(tabla(p1, p1 + 0.01 * n, 0.0, 0.47, 40))     # el parante de la boca
            out.append(tabla(p0, p0 + 0.01 * n, 0.0, 0.47, 40))     # el parante del fondo
        zc = self.alto_codigo
        out.append(tabla(B + h * tg, B - h * tg, zc - 0.05, zc + 0.05, 160))          # travesano atras (con el papel)
        out.append(tabla(B + h * tg + F * n, B - h * tg + F * n, 0.0, 0.10, 200))     # la tabla baja de la boca
        k = 300                                                                         # tablas del piso de la caja
        out.append(np.c_[B + np.outer(r.uniform(-h, h, k), tg) + np.outer(r.uniform(0, F, k), n), r.uniform(0.01, 0.04, k)])
        k = 800
        p = B[None, :] + np.outer(r.uniform(-2, 2, k), tg) + np.outer(r.uniform(0.1, 2.5, k), n)
        out.append(np.c_[p, r.normal(0, 0.01, k)])                                      # piso
        p0 = B - 0.6 * n                                                                # la columna / pared detras
        p = p0[None, :] + np.outer(r.uniform(-2, 2, 400), tg)
        out.append(np.c_[p, r.uniform(0, 2.2, 400)])
        return np.vstack(out)

    def holgura(self, c, yaw):
        """Lo minimo del cuerpo (rectangulo) a las paredes de la caja (< 0 = toca)."""
        h = np.array([math.cos(yaw), math.sin(yaw)])
        l = np.array([-h[1], h[0]])
        esq = [c + FRENTE * h + MEDIO * l, c + FRENTE * h - MEDIO * l, c - ATRAS * h + MEDIO * l, c - ATRAS * h - MEDIO * l]
        best = 9.0
        for p in esq:
            u, v = float((p - self.B) @ self.n), float((p - self.B) @ self.tg)
            if u < self.fondo:                                      # dentro del largo de la caja
                best = min(best, self.ancho / 2 - abs(v), u)
        return best


class Perro(object):
    """El Go2: camina ~70 % de lo pedido (despacio, nada), con atraso; se va un poco de lado y de rumbo; frena con inercia."""

    def __init__(self, rng, c, yaw):
        self.rng = rng
        self.c, self.yaw = np.array(c, float), float(yaw)
        self.v = np.zeros(3)
        self.g_lin = rng.uniform(0.6, 0.85)
        self.g_ang = rng.uniform(0.55, 0.8)
        self.deriva_vy = rng.normal(0, 0.03 if DURO else 0.012)        # se va de lado caminando (m/s)
        self.deriva_w = rng.normal(0, math.radians(2.0 if DURO else 0.8))
        if DURO:
            self.g_lin, self.g_ang = rng.uniform(0.45, 0.9), rng.uniform(0.4, 0.9)
        self.acostado = False

    def paso(self, dt, cmd, mundo):
        vx, vy, wz = cmd
        if self.acostado:
            vx = vy = wz = 0.0
        # despacio pisa en el sitio: la zona muerta es de la velocidad TOTAL (caminando sigue correcciones chicas de
        # costado y de giro); quieto, gira solo con >= 0.25 rad/s
        camina = math.hypot(vx, vy) >= 0.2
        objetivo = np.array([vx * self.g_lin if camina else 0.0,
                             vy * self.g_lin * 0.8 if camina else 0.0,
                             wz * self.g_ang if (camina or abs(wz) >= 0.25) else 0.0])
        if camina:
            objetivo[1] += self.deriva_vy
            objetivo[2] += self.deriva_w
        self.v += (objetivo - self.v) * min(1.0, dt / 0.25)
        h = np.array([math.cos(self.yaw), math.sin(self.yaw)])
        l = np.array([-h[1], h[0]])
        c2 = self.c + dt * (self.v[0] * h + self.v[1] * l)
        y2 = self.yaw + dt * self.v[2]
        if mundo.holgura(c2, y2) < -0.005:           # la pared no deja: roza (sigue derecho a lo largo, sin ir de costado)
            c3 = self.c + dt * self.v[0] * h
            if mundo.holgura(c3, self.yaw) >= -0.005:
                self.c, self.v[1], self.v[2] = c3, 0.0, 0.0
            else:
                self.v[:] = 0.0
            return False
        self.c, self.yaw = c2, y2
        return True


class Slam(object):
    """El error del SLAM: una transformacion rigida (dx, dy, dyaw) que crece con lo que camina, + escala 2 %."""

    def __init__(self, rng):
        self.rng = rng
        self.e = np.zeros(3)
        self.escala = rng.uniform(-0.03, 0.03)

    def paso(self, dl, dyaw):
        self.e[:2] += self.rng.normal(0, 0.008 if DURO else 0.004, 2) * math.sqrt(max(dl, 0.0) / 0.1) if dl > 1e-4 else 0.0
        self.e[2] += self.rng.normal(0, math.radians(0.15)) * math.sqrt(max(abs(dyaw), 1e-4) / 0.1)

    def T(self, p):
        c, s = math.cos(self.e[2]), math.sin(self.e[2])
        p = np.asarray(p, float)
        return np.array([c * p[0] - s * p[1], s * p[0] + c * p[1]]) + self.e[:2]


def foto(mundo, c, yaw):
    """Lo que ve la camara de la cara: el codigo dibujado en perspectiva (o nada si no entra entero)."""
    h = np.array([math.cos(yaw), math.sin(yaw)])
    cam = np.r_[c + (SENSOR_X + CAM_DX) * h, ALTO_L1 + CAM_DZ]
    L = (0.15 if CODIGO_15 else AR.LADO_DOCKING_CAJA) / 2
    up = np.array([0, 0, 1.0])
    tg3 = np.r_[mundo.tg, 0.0]
    M3 = np.r_[mundo.M + 0.003 * mundo.n, mundo.alto_codigo]
    esq = [M3 - L * tg3 + L * up, M3 + L * tg3 + L * up, M3 + L * tg3 - L * up, M3 - L * tg3 - L * up]
    der = np.array([h[1], -h[0]])
    opt = []
    for p in esq:
        r = p - cam
        opt.append([float(r[:2] @ der), -float(r[2]), float(r[:2] @ h)])
    opt = np.array(opt)
    img = np.full((H, W), 150, np.uint8)
    img = cv2.add(img, np.random.default_rng(int(Reloj.t * 10) % 1000).integers(0, 12, (H, W), dtype=np.uint8))
    if (opt[:, 2] < 0.05).any():
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    uv, _ = cv2.projectPoints(opt.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)
    uv = uv.reshape(4, 2).astype(np.float32)
    if (uv < 2).any() or (uv[:, 0] > W - 2).any() or (uv[:, 1] > H - 2).any():
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    Hm = cv2.getPerspectiveTransform(TEX_ESQ, uv)
    tex = cv2.warpPerspective(TEX, Hm, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    mask = cv2.warpPerspective(np.full_like(TEX, 255), Hm, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
    img[mask > 0] = tex[mask > 0]
    img = cv2.GaussianBlur(img, (3, 3), 0.8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def nube_msg(xyz):
    m = NR.Msg()
    xyz = np.asarray(xyz, np.float32)
    m.width, m.height, m.point_step = len(xyz), 1, 12
    m.fields = [NR.Msg(name=c, offset=4 * i) for i, c in enumerate("xyz")]
    m.data = xyz.tobytes()
    return m


def odom_msg(p_l1, yaw, z):
    m = NR.Msg()
    m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z = float(p_l1[0]), float(p_l1[1]), z
    m.pose.pose.orientation.x = m.pose.pose.orientation.y = 0.0
    m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return m


def corrida(semilla, Nodo):
    rng = np.random.default_rng(semilla)
    np.random.seed(semilla)
    mundo = Mundo(rng)
    # arranca a 1.6-2.4 m de la boca, corrido y torcido (como despues de que el planificador lo dejo cerca)
    d0 = mundo.fondo + rng.uniform(0.8, 1.2)
    c0 = mundo.B + d0 * mundo.n + rng.uniform(-0.35, 0.35) * mundo.tg
    yaw0 = math.atan2(-mundo.n[1], -mundo.n[0]) + math.radians(rng.uniform(-15, 15))
    perro = Perro(rng, c0, yaw0)
    slam = Slam(rng)
    Reloj.t = 1000.0
    AN.time.monotonic = lambda: Reloj.t
    n = Nodo()
    n.guardian, n.t_guardian = {"docking": True, "acostado": False}, Reloj.t
    fotos = []                     # (t_llega, imagen)
    t_foto = 0.0
    dt = 0.05
    toco = 0
    hmin = 9.0
    estado = "docking"
    h0 = np.array([math.cos(yaw0), math.sin(yaw0)])
    n.cb_odom(odom_msg(c0 + SENSOR_X * h0, yaw0, 0.0))
    for _ in range(3):                         # que vea el codigo antes de arrancar (como cuando lo deja el planificador)
        n.foto(foto(mundo, c0, yaw0))
    n.empezar("docking")
    t_lev = None
    while Reloj.t < 1000.0 + 240.0:
        Reloj.t += dt
        # el SLAM
        R0 = slam.T(perro.c)
        h = np.array([math.cos(perro.yaw), math.sin(perro.yaw)])
        yaw_s = perro.yaw + slam.e[2]
        c_s = slam.T(perro.c)
        l1_s = c_s + SENSOR_X * np.array([math.cos(yaw_s), math.sin(yaw_s)])
        n.cb_odom(odom_msg(l1_s, yaw_s, 0.0))
        n.guardian["acostado"] = perro.acostado
        n.t_guardian = Reloj.t
        # la camara: una foto cada 1/8 s, llega 0.1 s despues
        if Reloj.t - t_foto >= 0.125:
            t_foto = Reloj.t
            fotos.append((Reloj.t + 0.1, foto(mundo, perro.c, perro.yaw)))
        while fotos and fotos[0][0] <= Reloj.t:
            n.foto(fotos.pop(0)[1])
        # el lidar (registered_scan, en el marco del SLAM)
        if n.aco is not None and n.aco.get("fase") == "medir" and int(Reloj.t / dt) % 2 == 0:
            P = mundo.nube(400)
            Ps = np.array([slam.T(p) for p in P[:, :2]])
            n.cb_nube(nube_msg(np.c_[Ps, P[:, 2] - ALTO_L1]))
        n.lazo()
        cmd = n.ult_cmd
        c_antes, y_antes = perro.c.copy(), perro.yaw
        if not perro.paso(dt, cmd, mundo):
            toco += 1
            if VERBOSO and toco in (1, 10, 50):
                print("    TOCA (%s, fase %s): orden %s, u %.2f v %+.3f, %.1f grados" % (
                    estado, None if n.aco is None else n.aco.get("fase"), np.round(cmd, 2),
                    float((perro.c - mundo.B) @ mundo.n), float((perro.c - mundo.B) @ mundo.tg),
                    math.degrees(AR.envolver(perro.yaw - math.atan2(-mundo.n[1], -mundo.n[0])))))
        slam.paso(float(np.hypot(*(perro.c - c_antes))), perro.yaw - y_antes)
        hmin = min(hmin, mundo.holgura(perro.c, perro.yaw))
        llamadas = {k: len(v.llamadas) for k, v in n.cli.items()}
        if estado == "docking" and llamadas["acostar"] > 0:
            perro.acostado = True
            u = float((perro.c - mundo.B) @ mundo.n)
            v = float((perro.c - mundo.B) @ mundo.tg)
            dy = math.degrees(AR.envolver(perro.yaw - math.atan2(-mundo.n[1], -mundo.n[0])))
            hh = np.array([math.cos(perro.yaw), math.sin(perro.yaw)])
            nariz_v = float((perro.c + FRENTE * hh - mundo.B) @ mundo.tg)
            cola_v = float((perro.c - ATRAS * hh - mundo.B) @ mundo.tg)
            res = dict(semilla=semilla, ok=True, t=Reloj.t - 1000, centro=v, nariz=nariz_v, cola=cola_v, grados=dy,
                       al_fondo=u - FRENTE, holgura_min=hmin, toco=toco, lado=mundo.ancho / 2 - MEDIO,
                       sobra=mundo.ancho / 2 - MEDIO - max(abs(nariz_v), abs(cola_v)),
                       off_codigo=mundo.off_codigo, msg=n.aco_msg)
            estado = "adentro"
            t_adentro = Reloj.t
            continue
        if estado == "adentro" and Reloj.t - t_adentro > 3.0:
            ok, _ = n.empezar_salir("prueba")
            estado = "saliendo"
        if estado == "saliendo":
            if llamadas["levantar"] > 0 and t_lev is None:
                t_lev = Reloj.t
            if t_lev is not None and Reloj.t - t_lev > 2.0:
                perro.acostado = False
            if n.aco is None:
                u = float((perro.c - mundo.B) @ mundo.n)
                res.update(salio=u - ATRAS > mundo.fondo + 0.05, u_salida=u - ATRAS - mundo.fondo, toco_saliendo=toco,
                           holgura_min_total=hmin)
                break
        if estado == "docking" and n.aco is None:
            volcar(n)
            return dict(semilla=semilla, ok=False, msg=n.aco_msg, toco=toco, holgura_min=hmin, t=Reloj.t - 1000)
    else:
        if estado != "saliendo":
            volcar(n)
            return dict(semilla=semilla, ok=False, msg="tiempo: " + n.aco_msg, toco=toco, holgura_min=hmin)
        res.update(salio=False)
    volcar(n)
    return res


def volcar(n):
    if VERBOSO:
        for nivel, txt in n.get_logger().lineas:
            if "falta" not in txt or "DOCKING alinear" in txt or "DOCKING entrar" in txt:
                print("   ", nivel, txt[:260])


def main():
    orig = NR.Node.declare_parameter

    def declarar(self, k, v, *d):
        over = {"imagen_topico": "/sim/camara"}
        r = orig(self, k, v, *d)
        return types.SimpleNamespace(value=over[k]) if k in over else r
    NR.Node.declare_parameter = declarar
    AN.leer_puntos = lambda ruta=None: {}
    AN.leer_cal = lambda ruta=None: None
    Nodo = AN._clase()
    filas = []
    t0 = time.time()
    solo = [int(a[2:]) for a in sys.argv[1:] if a.startswith("s=")]
    for s in (solo or range(N_CORRIDAS)):
        r = corrida(100 + s, Nodo)
        filas.append(r)
        if r["ok"]:
            print("%2d ok  centro %+5.1f cm  nariz %+5.1f  cola %+5.1f  %+4.1f grados  fondo %4.1f cm  sobra al lado justo "
                  "%4.1f de %4.1f cm  toco %d  salio %s (%+.0f cm)  %3.0f s" % (
                      s, 100 * r["centro"], 100 * r["nariz"], 100 * r["cola"], r["grados"], 100 * r["al_fondo"],
                      100 * r["sobra"], 100 * r["lado"], r["toco"], r.get("salio"), 100 * r.get("u_salida", 0), r["t"]))
        else:
            print("%2d MAL %s (toco %d)" % (s, r["msg"][:200], r["toco"]))
    ok = [r for r in filas if r["ok"]]
    print("\n%d/%d entraron, %.0f s de simulacion en total (%.0f s reales)" % (
        len(ok), len(filas), sum(r.get("t", 0) for r in filas), time.time() - t0))
    if ok:
        peor = max(max(abs(r["nariz"]), abs(r["cola"])) for r in ok)
        print("corrido (el punto peor del cuerpo): mediana %.1f cm, peor %.1f cm | rumbo peor %.1f grados | "
              "fondo %.1f-%.1f cm | tocaron: %d | salieron: %d/%d" % (
                  100 * np.median([max(abs(r["nariz"]), abs(r["cola"])) for r in ok]), 100 * peor,
                  max(abs(r["grados"]) for r in ok), 100 * min(r["al_fondo"] for r in ok),
                  100 * max(r["al_fondo"] for r in ok), sum(1 for r in ok if r["toco"] > 0),
                  sum(1 for r in ok if r.get("salio")), len(ok)))
    falla = len(ok) < len(filas) or any(r["toco"] > 0 for r in ok) or not all(r.get("salio") for r in ok)
    print("OK docking caja" if not falla else "HAY FALLAS")
    os._exit(1 if falla else 0)


if __name__ == "__main__":
    main()
