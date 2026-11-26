"""01/11 noche: GIRA EL PERRO EN EL SITIO SOLO, para grabar_giro.sh (la prueba del "se corre en el mapa al girar").
Plan por defecto: quieto 10 s, 2 vueltas para la izquierda, quieto 5 s, 1 vuelta para la derecha, quieto 6 s.

Manda Move directo a /api/sport/request (como el guardian) y cuenta las vueltas con el rumbo de la IMU del CUERPO de
Unitree (/sportmodestate): no depende del SLAM, que es lo que se esta probando.
Seguridad: Ctrl+C o cualquier error -> StopMove. Para solo si las patas dicen que se traslada mas de 'max_m' (no esta
girando en el sitio: empuja algo, resbala) o si se le manda girar y no gira.

    python3 girar_solo.py [--w 0.5] [--plan quieto:10,giro:720,quieto:5,giro:-360,quieto:6]   (dentro del contenedor)
"""
import json
import math
import sys
import time

API_STOPMOVE = 1003
API_MOVE = 1008


def leer_plan(txt):
    plan = []
    for paso in txt.split(","):
        k, _, v = paso.strip().partition(":")
        if k not in ("quieto", "giro"):
            raise ValueError("paso desconocido: %s" % paso)
        plan.append((k, float(v)))
    return plan


class Giro(object):
    """Un giro en el sitio de 'grados' (+ izquierda) a 'w' rad/s, cerrado con el rumbo de la IMU del cuerpo.
    paso(t, rumbo, x, y) -> (wz a mandar, terminado, motivo de corte o None)."""

    def __init__(self, grados, w=0.5, anticipo_s=0.25, max_m=0.4, no_gira_s=3.0, holgura=1.8):
        self.obj = math.radians(abs(grados))
        self.signo = 1.0 if grados >= 0 else -1.0
        self.w = abs(w)
        self.anticipo = self.w * anticipo_s          # lo que sigue girando despues de StopMove
        self.max_m, self.no_gira_s = max_m, no_gira_s
        self.t_max = self.obj / self.w * holgura + 3.0
        self.t0 = None
        self.rumbo_prev = None
        self.girado = 0.0
        self.xy0 = None

    def paso(self, t, rumbo, x, y):
        if self.t0 is None:
            self.t0, self.rumbo_prev, self.xy0 = t, rumbo, (x, y)
        d = math.atan2(math.sin(rumbo - self.rumbo_prev), math.cos(rumbo - self.rumbo_prev))
        self.rumbo_prev = rumbo
        self.girado += d * self.signo
        dt = t - self.t0
        if math.hypot(x - self.xy0[0], y - self.xy0[1]) > self.max_m:
            return 0.0, True, "las patas dicen que se traslado %.2f m (no gira en el sitio: empuja algo?)" % math.hypot(
                x - self.xy0[0], y - self.xy0[1])
        if dt > self.no_gira_s and abs(self.girado) < math.radians(10.0):
            return 0.0, True, "le mando girar y no gira (%.0f grados en %.0f s): esta parado? el control lo tiene?" % (
                math.degrees(self.girado), dt)
        if self.girado >= self.obj - self.anticipo:
            return 0.0, True, None
        if dt > self.t_max:
            return 0.0, True, "tardo demasiado (%.0f de %.0f grados en %.0f s)" % (
                math.degrees(self.girado), math.degrees(self.obj), dt)
        # arranque suave (0.5 s) y freno en los ultimos 25 grados (a no menos de 0.3 rad/s: mas lento no gira)
        resto = self.obj - self.anticipo - self.girado
        w = self.w * min(1.0, 0.4 + dt / 0.5)
        if resto < math.radians(25.0):
            w = max(0.3, min(w, self.w * resto / math.radians(25.0)))
        return self.signo * w, False, None


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from unitree_api.msg import Request
    from unitree_go.msg import SportModeState

    w = 0.5
    plan = "quieto:10,giro:720,quieto:5,giro:-360,quieto:6"
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a == "--w":
            w = float(args[i + 1])
        if a == "--plan":
            plan = args[i + 1]
    plan = leer_plan(plan)

    rclpy.init()
    n = Node("go2_girar_solo")
    pub = n.create_publisher(Request, "/api/sport/request", 10)
    ult = {}

    def cb(m):
        ult["t"] = time.monotonic()
        ult["rumbo"] = float(m.imu_state.rpy[2])
        ult["xy"] = (float(m.position[0]), float(m.position[1]))
    n.create_subscription(SportModeState, "/sportmodestate", cb, qos_profile_sensor_data)
    n.create_subscription(SportModeState, "/lf/sportmodestate", cb, qos_profile_sensor_data)
    ids = [0]

    def pedir(api, par=None):
        r = Request()
        ids[0] += 1
        r.header.identity.id = int(time.time() * 1000) % 2000000000 + ids[0]
        r.header.identity.api_id = api
        r.header.policy.noreply = True
        r.parameter = json.dumps(par) if par is not None else ""
        pub.publish(r)

    def parar():
        for _ in range(3):
            pedir(API_STOPMOVE)
            t1 = time.monotonic() + 0.1
            while time.monotonic() < t1:
                rclpy.spin_once(n, timeout_sec=0.02)

    ok = True
    try:
        t_lim = time.monotonic() + 5.0
        while "t" not in ult and time.monotonic() < t_lim:
            rclpy.spin_once(n, timeout_sec=0.05)
        if "t" not in ult:
            print("  no llega /sportmodestate: no puedo contar las vueltas (la v2 esta lanzada? el perro prendido?)")
            return 2
        for k, v in plan:
            if k == "quieto":
                t_fin = time.monotonic() + v
                while time.monotonic() < t_fin:
                    rclpy.spin_once(n, timeout_sec=0.05)
                    sys.stdout.write("\r  QUIETO %4.0f s   " % (t_fin - time.monotonic()))
                    sys.stdout.flush()
                print("")
                continue
            g = Giro(v, w)
            lado = "izquierda" if v >= 0 else "derecha"
            t_env = 0.0
            while True:
                rclpy.spin_once(n, timeout_sec=0.02)
                ahora = time.monotonic()
                if ahora - ult["t"] > 0.5:
                    parar()
                    print("\n  se corto /sportmodestate: paro")
                    return 3
                if ahora - t_env < 0.05:
                    continue
                t_env = ahora
                wz, fin, motivo = g.paso(ahora, ult["rumbo"], *ult["xy"])
                if fin:
                    parar()
                    print("\n  giro %s: %.0f grados%s" % (lado, math.degrees(g.girado), "" if motivo is None else
                                                          "  -> CORTADO: " + motivo))
                    if motivo is not None:
                        ok = False
                    break
                pedir(API_MOVE, {"x": 0.0, "y": 0.0, "z": round(wz, 3)})
                sys.stdout.write("\r  GIRANDO a la %s: %4.0f de %.0f grados   " % (lado, math.degrees(g.girado), abs(v)))
                sys.stdout.flush()
            if not ok:
                return 4
        return 0
    except KeyboardInterrupt:
        print("\n  Ctrl+C: paro")
        return 130
    finally:
        try:
            parar()
        except Exception:      # noqa: BLE001 (al cerrar: que pare igual si se puede)
            pass
        n.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:      # noqa: BLE001
            pass


if __name__ == "__main__":
    sys.exit(main())
