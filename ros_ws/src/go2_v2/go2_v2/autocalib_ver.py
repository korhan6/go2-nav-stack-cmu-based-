"""'go2v2 autocalib': la AUTOCALIBRACION EN VIVO en pantalla (31/10). Corre dentro del Docker:
    python3 /ws/src/go2_v2/go2_v2/autocalib_ver.py
Lee lo que publican go2_patas (/go2/autocalib_estado), go2_sensores (/go2/sensores_estado) y FAST-LIO
(/go2/fastlio_estado) y dice, cada segundo, cuanto falta de cada cosa y QUE MOVIMIENTO hacer. No cambia nada: la
calibracion la hacen los nodos solos (go2_v2/autocalib.py). Ctrl+C sale.
(Es un script suelto, sin imports del paquete: se puede correr sin 'go2v2 instalar'.)
"""
import json
import sys
import time

N_CONF = {"x": 25, "y": 15, "w": 15}
VERDE, AMARILLO, ROJO, GRIS, FIN = "\033[1;32m", "\033[1;33m", "\033[1;31m", "\033[0;37m", "\033[0m"


def barra(v, total, ancho=20):
    f = 0.0 if total <= 0 else max(0.0, min(1.0, float(v) / total))
    k = int(round(f * ancho))
    return "[" + "#" * k + "-" * (ancho - k) + "] %3d%%" % int(100 * f)


def color(ok, txt):
    return (VERDE if ok else AMARILLO) + txt + FIN


def pantalla(ac, se, fl, edad):
    L = []
    L.append("AUTOCALIBRACION EN VIVO del Go2   (%s)   Ctrl+C sale" % time.strftime("%H:%M:%S"))
    L.append("=" * 78)
    if ac is None or edad.get("ac", 99) > 3.0:
        L.append(ROJO + "esperando a go2_patas (/go2/autocalib_estado): esta corriendo 'go2v2 lanzar'? "
                 "(o 'go2v2 reprocesar NOMBRE')" + FIN)
        return "\n".join(L), None
    hacer = []
    es = ac.get("escala") or {}
    L.append("1) ESCALA DE LAS PATAS (velocidad de Unitree x escala = la de verdad, medida contra el SLAM)")
    nombres = {"x": ("adelante/atras", "camina RECTO adelante y atras, 3-4 m cada vez (0.3-0.8 m/s)"),
               "y": ("de lado       ", "camina DE LADO (stick izquierdo a los costados), 2-3 m"),
               "w": ("giro          ", "GIRA en el sitio, una vuelta para cada lado")}
    todo_escala = True
    for k in "xyw":
        d = es.get(k) or {}
        ok = bool(d.get("confiable")) or bool(ac.get("cargada"))
        n = d.get("n", 0) or 0
        rms = d.get("rms")
        L.append("   %s %s  escala %.3f  %s%s" % (nombres[k][0], barra(n, N_CONF[k]), d.get("k", 1.0),
                                                 color(ok, "OK" if d.get("confiable") else ("guardada" if ok else "falta")),
                                                 "" if rms is None else "  (error %.3f %s)" % (rms, "rad/s" if k == "w" else "m/s")))
        if not d.get("confiable"):
            todo_escala = False
            hacer.append(nombres[k][1])
    ap = ac.get("aporte_slam")
    L.append("   FAST-LIO usa las patas: %s   (ventanas usadas %s, descartadas %s: resbalones / empujones)"
             % (color(bool(ap), "SI" if ap else "NO"), ac.get("ventanas"), ac.get("descartadas")))
    ef = ac.get("efectivos")
    if ef is not None and ef < 120:
        L.append("   " + AMARILLO + "el SLAM ve pocas cosas (%s puntos que encajan): acercate a paredes y muebles" % ef + FIN)
    imu = ac.get("imu") or {}
    L.append("")
    L.append("2) IMU DEL L1 contra la del cuerpo (rotacion y atraso; se corrige solo)")
    buenas = imu.get("buenas", 0) or 0
    rot = imu.get("rot_grados")
    ok_imu = buenas >= 2 and rot is not None and rot < 1.5
    L.append("   medidas buenas %s  diferencia ahora %s grados  correcciones %s  %s"
             % (barra(buenas, 2, 10), "-" if rot is None else "%.1f" % rot, imu.get("correcciones", 0),
                color(ok_imu, "OK" if ok_imu else "falta")))
    L.append("   atraso de la IMU del cuerpo: %s ms (objetivo %s ms)   %s"
             % (ac.get("atraso_cuerpo_ms"), ac.get("atraso_objetivo_ms"), GRIS + str(imu.get("motivo", "")) + FIN))
    if rot is not None and rot > 8.0 and (imu.get("correlacion") or 0) > 0.9:
        L.append("   " + ROJO + "la IMU del L1 difiere mas de 8 grados de la del cuerpo: avisale a Claude" + FIN)
    if not ok_imu:
        hacer.append("CAMINA y GIRA (el paso balancea el cuerpo: asi se ven los 3 ejes de la IMU); cada medida tarda 10 s")
    sac = (se or {}).get("autocalib") or {}
    mo = sac.get("montaje") or {}
    L.append("")
    L.append("3) MONTAJE DEL L1 (el piso que ve contra la vertical, con el perro QUIETO)")
    ok_mo = (mo.get("correcciones", 0) or 0) >= 1 or (mo.get("n", 0) >= 10 and abs(mo.get("falta_rolido", 9)) < 0.2
                                                       and abs(mo.get("falta_cabeceo", 9)) < 0.2)
    if not sac:
        L.append("   " + GRIS + "(go2_sensores no publica la autocalibracion: autocalib:=false?)" + FIN)
    else:
        L.append("   medidas %s  falta rolido %+.2f  cabeceo %+.2f grados  corregido %s veces (%.2f de calibrar-lidar)  %s"
                 % (barra(mo.get("n", 0), 20, 10), mo.get("falta_rolido", 0.0), mo.get("falta_cabeceo", 0.0),
                    mo.get("correcciones", 0), mo.get("vs_calibrar_lidar_grados", 0.0),
                    color(ok_mo, "OK" if ok_mo else "falta")))
        L.append("   " + GRIS + str(mo.get("motivo", "")) + FIN)
        if not ok_mo:
            hacer.append("deja el perro QUIETO ~10 s en el piso (sin mover el control), en 2-3 lugares distintos")
        L.append("   IMU del L1: %.2f grados de la rotacion medida a mano, %s correcciones"
                 % (sac.get("imu_vs_nominal_grados", 0.0), sac.get("correcciones_imu", 0)))
    rf = (se or {}).get("reflejos") or {}
    L.append("")
    L.append("4) PISO: a %s m del L1, %s reflejos sacados por nube (porcelanato)" % (rf.get("piso"), rf.get("sacados_por_nube")))
    if fl:
        L.append("   FAST-LIO: %s puntos encajan de %s, %.0f ms por nube, %s velocidades de patas usadas"
                 % (fl.get("efectivos"), fl.get("puntos"), fl.get("ms", 0.0), fl.get("vel_patas")))
    L.append("")
    g1 = ac.get("guardado_hace_s")
    g2 = sac.get("guardado_hace_s") if sac else None
    L.append("guardado: patas %s, sensores %s   (%s)" % ("-" if g1 is None else "hace %d s" % g1,
                                                       "-" if g2 is None else "hace %d s" % g2, ac.get("archivo")))
    L.append("=" * 78)
    if hacer:
        L.append(AMARILLO + "QUE HACER AHORA: " + hacer[0] + FIN)
        for h in hacer[1:3]:
            L.append("   despues: " + h)
    else:
        L.append(VERDE + "LISTO: todo calibrado y guardado. Sigue afinando solo mientras camina." + FIN)
    return "\n".join(L), not hacer


def main():
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String

    datos = {"ac": None, "se": None, "fl": None}
    t = {}

    class Ver(Node):
        def __init__(self):
            super().__init__("go2_autocalib_ver")
            for k, top in (("ac", "/go2/autocalib_estado"), ("se", "/go2/sensores_estado"), ("fl", "/go2/fastlio_estado")):
                self.create_subscription(String, top, self._cb(k), 5)
            self.create_timer(1.0, self.mostrar)

        def _cb(self, k):
            def f(m):
                try:
                    datos[k] = json.loads(m.data)
                    t[k] = time.monotonic()
                except ValueError:
                    pass
            return f

        def mostrar(self):
            ahora = time.monotonic()
            edad = {k: ahora - v for k, v in t.items()}
            txt, _ = pantalla(datos["ac"], datos["se"], datos["fl"], edad)
            sys.stdout.write("\033[2J\033[H" + txt + "\n")
            sys.stdout.flush()

    rclpy.init()
    n = Ver()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
