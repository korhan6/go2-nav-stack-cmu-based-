"""La autocalibracion DENTRO de los nodos (go2_patas y go2_sensores) con el ROS de mentira de prueba_nodos_sin_ros.py:
  * go2_patas: la escala de las patas sale de /sportmodestate contra /state_estimation; recien confiable,
    /go2/vel_patas_slam empieza a salir (corregida) y se GUARDA; al relanzar arranca calibrado;
  * go2_patas: una medida de las IMU con 2 grados y 60 ms -> manda la rotacion a go2_sensores y corre sus sellos;
  * go2_sensores: aplica la rotacion (con tope de 6 grados de la nominal), mide el montaje con el perro quieto
    (el piso visto con 1 grado de error) y lo corrige; guarda y al relanzar lo carga.

    python3 pruebas/prueba_autocalib_nodos.py
"""
import json
import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prueba_nodos_sin_ros as F  # noqa: E402  (instala el ROS de mentira)
from go2_v2 import autocalib as AC  # noqa: E402
from go2_v2 import transformacion as T  # noqa: E402

RNG = np.random.default_rng(11)


def con_params(clase, params):
    orig = F.Node.__init__

    def init(self, nombre):
        orig(self, nombre)
        self.params = dict(params)
    F.Node.__init__ = init
    try:
        return clase()
    finally:
        F.Node.__init__ = orig


def sport(vx, wz, yaw):
    m = F.Msg()
    # 04/11: /sportmodestate da la velocidad en los ejes del CUERPO (medido; lo del 30/10 'en odometria' estaba mal)
    m.velocity = [vx, 0.0, 0.0]
    m.yaw_speed = wz
    m.foot_force = [80, 80, 80, 80]
    w, x, y, z = math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)
    m.imu_state.quaternion = [w, x, y, z]
    return m


def odom(t, x, y, yaw):
    m = F.Msg()
    m.header.stamp.sec, m.header.stamp.nanosec = int(t), int(round((t % 1) * 1e9))
    m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z = x, y, 0.0
    m.pose.pose.orientation.x, m.pose.pose.orientation.y = 0.0, 0.0
    m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return m


def timer(n, cb_nombre):
    for _, cb in n.timers:
        if getattr(cb, "__name__", "") == cb_nombre:
            return cb
    raise KeyError(cb_nombre)


def caminar(n, segundos, t0, K=1.84, sx=0.3):
    """Tramos rectos y giros; Unitree dice 1/K de la velocidad; el SLAM la de verdad (pose del L1)."""
    paso_ac = timer(n, "paso_autocalib")
    x = y = yaw = 0.0
    t = t0
    dt = 0.02
    k = 0
    while t < t0 + segundos:
        fase = int((t - t0) / 4.0) % 3
        vx = 0.5 if fase == 0 else (-0.4 if fase == 1 else 0.0)
        wz = 0.7 if fase == 2 else 0.0
        c, s = math.cos(yaw), math.sin(yaw)
        x += c * vx * dt
        y += s * vx * dt
        yaw += wz * dt
        F.Reloj.t = t
        F.Mono.t = t
        n.subs["/sportmodestate"](sport(vx / K + RNG.normal(0, 0.01), wz + RNG.normal(0, 0.02), yaw))
        if k % 3 == 0:
            n.subs["/state_estimation"](odom(t, x + sx * math.cos(yaw), y + sx * math.sin(yaw), yaw))
            n.subs["/go2/fastlio_estado"](F.Msg(data=json.dumps({"efectivos": 300})))
        if k % 10 == 0:
            paso_ac()
        t += dt
        k += 1
    return t


def probar_patas(tmp):
    from go2_v2 import patas_nodo as PN
    PN.time.monotonic = F.mono
    ruta = os.path.join(tmp, "autocalib.yaml")
    n = con_params(PN.NodoPatas, {"autocalib_archivo": ruta})
    assert n.autocalib and "/state_estimation" in n.subs
    t = caminar(n, 30.0, 2000.0)
    slam = n.pubs["/go2/vel_patas_slam"].salida
    e = n.escala
    assert e.confiable("x") and abs(e.k["x"] / 1.84 - 1) < 0.05, e.estado()
    assert slam, "con la escala confiable tiene que salir /go2/vel_patas_slam"
    v_ult = slam[-1].twist.linear.x
    giros = [m for m in slam if abs(m.twist.angular.z) > 0.5]
    assert giros and all(abs(m.twist.linear.y - 0.3 * m.twist.angular.z) < 0.05 for m in giros), \
        "girando, el L1 (0.3 m delante) va de costado 0.3 x giro"
    ok_centro = [m for m in n.pubs["/go2/vel_patas"].salida if abs(m.twist.angular.z) > 0.5]
    assert all(abs(m.twist.linear.y) < 0.05 for m in ok_centro), "el guardian: la del centro"
    t = caminar(n, 40.0, t)
    assert os.path.exists(ruta), "guardo"
    g = AC.leer(ruta)
    assert abs(g["escala_x"] / 1.84 - 1) < 0.05
    # medida de las IMU: 2 grados y el cuerpo 60 ms atrasado
    R = AC.exp_so3(np.array([0.0, math.radians(2.0), 0.0]))
    r = {"atraso_ms": -60.0, "correlacion": 0.97, "residuo": 0.05, "excitacion": 0.5, "R": list(R.ravel()),
         "rot_grados": 2.0}
    n.autocalib_imu(r)
    sal = n.pubs["/go2/autocalib_imu"].salida
    assert sal and abs(AC.angulo_grados(np.array(json.loads(sal[-1].data)["R"]).reshape(3, 3)) - 1.0) < 0.05
    assert abs(n.obj_atraso + 0.03) < 1e-9, n.obj_atraso        # paso de a 30 ms como mucho
    paso_ac = timer(n, "paso_autocalib")
    for i in range(80):                                          # 16 s: el atraso llega despacio (5 ms/s)
        F.Reloj.t = t + 0.2 * i
        F.Mono.t = t + 0.2 * i
        paso_ac()
    assert abs(n.corr_atraso - n.obj_atraso) < 1e-6
    timer(n, "estado")()
    est = json.loads(n.pubs["/go2/autocalib_estado"].salida[-1].data)
    assert est["escala"]["x"]["confiable"] and est["imu"]["correcciones"] == 1
    # 01/11 tarde (5): un giro en el sitio de 270 grados deja su linea en el log (el SLAM gira alrededor de un punto 20 cm
    # adelante: el centro "se mueve" 0.2 m/s y antes eso cortaba las patas)
    paso_ac = timer(n, "paso_autocalib")
    t2 = F.Reloj.t + 1.0
    n.mapa_al_girar = False                                      # 01/11 noche: girando en el sitio no se mapea
    pausa = []
    for k in range(int(9.0 / 0.02)):
        tt = t2 + k * 0.02
        F.Reloj.t = F.Mono.t = tt
        tg = tt - t2 - 1.0
        wz = 1.0 if 0.0 <= tg <= 4.7 else 0.0
        yaw = 1.0 * min(max(tg, 0.0), 4.7)
        m = sport(0.0, wz, yaw)
        m.position = [1.0, 1.0, 0.3]
        m.imu_state.rpy = [0.0, 0.0, math.atan2(math.sin(yaw), math.cos(yaw))]
        n.subs["/sportmodestate"](m)
        if k % 3 == 0:
            cx, cy = 0.20 * (1 - math.cos(yaw)), -0.20 * math.sin(yaw)
            n.subs["/state_estimation"](odom(tt, cx + 0.3 * math.cos(yaw), cy + 0.3 * math.sin(yaw), yaw))
            n.subs["/go2/fastlio_estado"](F.Msg(data=json.dumps({"efectivos": 300})))
        if k % 10 == 0:
            paso_ac()
        pausa.append((tg, n.mapa_pausado_por_giro()))
    girando = [p for tg, p in pausa if 0.1 <= tg <= 4.7]
    despues = [p for tg, p in pausa if tg >= 5.4]
    antes = [p for tg, p in pausa if tg < 0.0]
    assert all(girando) and not any(despues) and not any(antes), (sum(girando), len(girando), sum(despues), sum(antes))
    print("ok  mapa_al_girar:=false: el mapa en pausa todo el giro en el sitio (%d/%d) y vuelve 0.6 s despues"
          % (sum(girando), len(girando)))
    n.mapa_al_girar = True
    lin = [txt for _, txt in n.get_logger().lineas if "GIRO EN EL SITIO" in txt]
    assert lin and "brazo de palanca" in lin[-1], lin
    gs = n.giro.ultimo
    corte = [txt for _, txt in n.get_logger().lineas if "no coinciden" in txt]
    assert gs["patas_a_fastlio_pct"] >= 90 and n.n_giro_protegido > 0, (gs, n.n_giro_protegido)
    print("ok  go2_patas: giro en el sitio en el log: %s" % lin[-1][:150])
    print("ok  girando en el sitio con el SLAM corrido las patas NO se cortan (a FAST-LIO el %.0f %% del giro; %d veces "
          "que antes se cortaban)" % (gs["patas_a_fastlio_pct"], n.n_giro_protegido))
    # relanzar: arranca calibrado (y manda al SLAM enseguida)
    n2 = con_params(PN.NodoPatas, {"autocalib_archivo": ruta})
    assert n2.escala.cargada and abs(n2.escala.k["x"] / 1.84 - 1) < 0.05 and n2.escala.confiable("x")
    print("ok  go2_patas: escala %.3f (1.84) -> /go2/vel_patas_slam (%.2f m/s), guardada y cargada al relanzar; "
          "IMU: rotacion a go2_sensores, atraso del cuerpo -%.0f ms" % (e.k["x"], v_ult, -1000 * n.corr_atraso))


def probar_frenada(tmp):
    """04/11: caminando calibrado, la orden baja a cero: /go2/vel_patas_slam se calla ~0.6 s (las patas siguen diciendo
    0.5 m/s un rato: llegan tarde) y despues vuelve. Con frenada:=false sigue saliendo como antes."""
    from go2_v2 import patas_nodo as PN
    PN.time.monotonic = F.mono

    def mover(vx, wz):
        m = F.Msg()
        m.header.identity.api_id = 1008
        m.parameter = json.dumps({"x": vx, "y": 0.0, "z": wz})
        return m

    res = {}
    for activa in (True, False):
        ruta = os.path.join(tmp, "autocalib_%s.yaml" % activa)
        n = con_params(PN.NodoPatas, {"autocalib_archivo": ruta, "frenada": activa})
        t = caminar(n, 30.0, 3000.0)
        assert n.escala.confiable("x")
        paso_ac = timer(n, "paso_autocalib")
        slam = n.pubs["/go2/vel_patas_slam"].salida
        x, k, sellos = 0.0, 0, []
        t0 = t
        while t < t0 + 4.0:
            F.Reloj.t = F.Mono.t = t
            orden = 0.5 if t < t0 + 2.0 else 0.0
            real = orden if t < t0 + 2.0 else 0.0
            patas = 0.5 if t < t0 + 2.0 + 0.35 else 0.0              # Unitree: tarde y filtrada
            if k % 3 == 0:
                n.subs["/api/sport/request"](mover(orden, 0.0))
            n.subs["/sportmodestate"](sport(patas / 1.84, 0.0, 0.0))
            x += real * 0.02
            if k % 3 == 0:
                n.subs["/state_estimation"](odom(t, x + 0.3, 0.0, 0.0))
                n.subs["/go2/fastlio_estado"](F.Msg(data=json.dumps({"efectivos": 300})))
            if k % 10 == 0:
                paso_ac()
            sellos.append((t - t0, len(slam)))
            t += 0.02
            k += 1
        n_en = lambda a, b: sellos[[i for i, s in enumerate(sellos) if s[0] >= b][0]][1] - \
            sellos[[i for i, s in enumerate(sellos) if s[0] >= a][0]][1]
        res[activa] = (n_en(1.0, 1.9), n_en(2.0, 2.55), n_en(2.7, 3.9))
    con, sin = res[True], res[False]
    assert con[0] > 30 and sin[0] > 30, res                       # caminando: salen las dos
    assert con[1] == 0 and sin[1] > 20, res                       # frenando: con frenada, nada de las viejas
    assert con[2] > 30, res                                       # despues vuelven
    print("ok  frenada: caminando %d vel a FAST-LIO; los 0.55 s despues de frenar %d (antes %d, todas diciendo 0.5 m/s); "
          "despues %d otra vez" % (con[0], con[1], sin[1], con[2]))


def probar_patas_siempre(tmp):
    """04/11 noche: sin calibrar y aunque el SLAM no coincida, la velocidad de Unitree va CRUDA a FAST-LIO (+ el brazo)."""
    from go2_v2 import patas_nodo as PN
    PN.time.monotonic = F.mono
    n = con_params(PN.NodoPatas, {"autocalib_archivo": os.path.join(tmp, "nada.yaml")})
    assert not n.escala.confiable("x")
    paso_ac = timer(n, "paso_autocalib")
    for k in range(100):
        F.Reloj.t = F.Mono.t = 5000.0 + 0.02 * k
        n.subs["/sportmodestate"](sport(0.4, 0.5, 1.0))
        if k % 3 == 0:                                            # el SLAM dice quieto: no coincide
            n.subs["/state_estimation"](odom(F.Reloj.t, 0.0, 0.0, 1.0))
        if k % 10 == 0:
            paso_ac()
    s = n.pubs["/go2/vel_patas_slam"].salida
    assert len(s) > 80 and abs(s[-1].twist.linear.x - 0.4) < 1e-6 and abs(s[-1].twist.linear.y - 0.3 * 0.5) < 1e-6
    lin = [txt for _, txt in n.get_logger().lineas if "no coinciden" in txt]
    assert not lin, lin
    print("ok  patas_siempre: sin calibrar y con el SLAM en desacuerdo, %d velocidades crudas a FAST-LIO (0.40 m/s + "
          "brazo 0.15)" % len(s))


def piso_quieto(n, montaje_err, h=0.41):
    """Nube del piso (marco 'body' ya transformado) vista con el montaje mal; el perro derecho."""
    xy = RNG.uniform(-1.6, 1.6, (1500, 2))
    p = np.c_[xy, np.full(len(xy), -h)] + RNG.normal(0, 0.005, (len(xy), 3))
    return p @ montaje_err.T


def probar_sensores(tmp):
    from go2_v2 import sensores as S
    S.time.monotonic = F.mono
    ruta = os.path.join(tmp, "autocalib_sensores.yaml")
    base = T.R_CORR.copy()
    # 01/11 noche: por defecto NO se aplica con el SLAM andando (se guarda y vale al relanzar)
    nd = con_params(S.Sensores, {"autocalib_archivo": os.path.join(tmp, "por_defecto.yaml"),
                                 "calib_lidar": os.path.join(tmp, "no_hay.yaml")})
    M0d, Rc0 = nd.calib["rot_imu"].copy(), T.R_CORR.copy()
    Rd = AC.exp_so3(np.array([math.radians(2.0), 0.0, 0.0]))
    nd.subs["/go2/autocalib_imu"](F.Msg(data=json.dumps({"R": list(Rd.ravel()), "n": 1})))
    nd.subs["/go2/autocalib_imu"](F.Msg(data=json.dumps({"R": list(Rd.ravel()), "n": 2})))
    F.correr_sensores(nd, 3.0)                                   # le llegan IMU y nubes: no se gira nada
    assert nd.rot_obj is None and AC.angulo_grados(nd.calib["rot_imu"] @ M0d.T) < 1e-6, "no se aplica en vivo"
    assert abs(AC.angulo_grados(nd.rot_guardar @ M0d.T) - 2.0) < 0.01, "se guarda la medida (no se acumula)"
    F.Mono.t = 50.0
    for i in range(400):
        F.Mono.t += 0.5
        nd.cb_quieto(F.Msg(data=True))
        nd._medir_montaje(piso_quieto(nd, AC.exp_so3(np.array([math.radians(1.0), 0.0, 0.0]))), (0.0, 0.0, 0.0))
        for _ in range(5):
            F.Mono.t += 0.1
            nd._paso_montaje()
    assert nd.rcorr_obj is None and AC.angulo_grados(T.R_CORR @ Rc0.T) < 1e-9 and nd.rcorr_guardar is not None
    print("ok  go2_sensores: por defecto las rotaciones NO cambian con el SLAM andando (se guardan: IMU %.1f grados, "
          "montaje %.2f grados; valen al relanzar)" % (AC.angulo_grados(nd.rot_guardar @ M0d.T),
                                                       AC.angulo_grados(nd.rcorr_guardar @ Rc0.T)))
    n = con_params(S.Sensores, {"autocalib_archivo": ruta, "calib_lidar": os.path.join(tmp, "no_hay.yaml"),
                                "autocalib_en_vivo": True})
    assert n.autocalib and "/go2/autocalib_imu" in n.subs and "/go2/quieto" in n.subs
    # 31/10 22:45: deja escrito lo que APLICA (sin calibracion: nada) para la tecla L de calibrar-ancho
    from go2_v2 import calib_lidar as CL
    assert CL.leer_en_uso(os.path.join(tmp, "no_hay.yaml")) == {"sesgo": 0.0, "tabla": []}
    con = os.path.join(tmp, "con_tabla", "calib_lidar.yaml")
    os.makedirs(os.path.dirname(con))
    # 01/11 tarde: '118 cm -18.1' (la tabla del perro: medido contra otra cosa) NO se aplica (calib_lidar.tabla_creible)
    CL.escribir(con, 0.0, 0.0, 0.0, 0.0, {}, tabla=[(0.51, 0.096), (0.76, -0.016), (1.18, -0.18)])
    try:
        ns = con_params(S.Sensores, {"autocalib_archivo": ruta, "calib_lidar": con})
        assert T.TABLA_RANGO is not None
        assert CL.leer_en_uso(con) == {"sesgo": 0.0, "tabla": [(0.51, 0.096), (0.76, -0.016)]}, CL.leer_en_uso(con)
        assert any("DESCARTO" in t and "118 cm" in t for _, t in ns.get_logger().lineas), ns.get_logger().lineas[-4:]
        CL.escribir(con, 0.0, 0.0, 0.0, 0.0, {}, tabla=[(0.51, 0.2)])       # el archivo cambia (tecla L) sin relanzar:
        assert CL.leer_en_uso(con)["tabla"] == [(0.51, 0.096), (0.76, -0.016)]  # lo aplicado sigue siendo lo de antes
    finally:
        T.fijar_tabla_rango(None)
        T.fijar_calibracion(base, 0.0)
    M0 = n.calib["rot_imu"].copy()
    R = AC.exp_so3(np.array([0.0, 0.0, math.radians(2.0)]))
    n.subs["/go2/autocalib_imu"](F.Msg(data=json.dumps({"R": list(R.ravel()), "n": 1})))
    assert abs(AC.angulo_grados(n.rot_obj @ M0.T) - 2.0) < 0.01
    # la IMU del L1 se va girando DE A POCO (0.1 grados/s) mientras llegan sus muestras
    perro, _ = F.correr_sensores(n, 1.5)
    assert AC.angulo_grados(n.calib["rot_imu"] @ M0.T) < 0.3, "no de golpe"
    F.Mono.t = 0.0
    for k in range(int(25.0 / 0.004)):
        perro += 0.004
        F.Reloj.t = perro + 3.502
        F.Mono.t += 0.004
        n.subs["/utlidar/imu"](F.imu(perro))
    assert n.rot_obj is None and abs(AC.angulo_grados(n.calib["rot_imu"] @ M0.T) - 2.0) < 0.01
    for _ in range(10):                                          # mas y mas: tope de 6 grados de la nominal
        n.subs["/go2/autocalib_imu"](F.Msg(data=json.dumps({"R": list(R.ravel()), "n": 1})))
    assert AC.angulo_grados(n.rot_obj @ T.ROT_IMU_L1.T) <= 6.0 + 1e-6
    # montaje: el piso visto con 1 grado de rolido mal, el perro quieto y derecho
    E = AC.exp_so3(np.array([math.radians(1.0), 0.0, 0.0]))
    F.Mono.t = 100.0
    for i in range(400):
        F.Mono.t += 0.5
        n.cb_quieto(F.Msg(data=True))
        # la nube 'body' sale con T.R_CORR: lo ya corregido se aplica sobre el error de verdad
        p = piso_quieto(n, T.R_CORR @ base.T @ E)
        n._medir_montaje(p, (0.0, 0.0, 0.0))
        for _ in range(5):                                       # nubes a 10 Hz: el montaje se corrige de a poco
            F.Mono.t += 0.1
            n._paso_montaje()
    resto = AC.angulo_grados(T.R_CORR @ base.T @ E)
    assert resto < 0.2 and n.n_montaje_corr >= 2, (resto, n.n_montaje_corr)
    F.Mono.t += 40.0
    timer(n, "estado")()
    est = json.loads(n.pubs["/go2/sensores_estado"].salida[-1].data)["autocalib"]
    assert est["correcciones_imu"] == 11 and est["montaje"]["correcciones"] >= 2
    assert os.path.exists(ruta)
    Rm = T.R_CORR.copy()
    Mi = n.rot_obj.copy() if n.rot_obj is not None else n.calib["rot_imu"].copy()
    T.fijar_calibracion(base, 0.0)                               # como si se relanzara
    n2 = con_params(S.Sensores, {"autocalib_archivo": ruta, "calib_lidar": os.path.join(tmp, "no_hay.yaml")})
    assert AC.angulo_grados(n2.calib["rot_imu"] @ Mi.T) < 0.01 and AC.angulo_grados(T.R_CORR @ Rm.T) < 0.01
    T.fijar_calibracion(base, 0.0)
    print("ok  go2_sensores: rotacion de la IMU aplicada (tope 6 grados); montaje con 1 grado de error -> queda %.2f "
          "(%d correcciones); guardado y cargado al relanzar" % (resto, n.n_montaje_corr))


def probar_visor():
    """'go2v2 autocalib': la pantalla con lo que publican los nodos (vacio, a medias y completo)."""
    from go2_v2 import autocalib_ver as V
    txt, listo = V.pantalla(None, None, None, {})
    assert "esperando" in txt and listo is None
    ac = {"escala": {k: {"k": 1.0, "n": 3, "rms": None, "confiable": False} for k in "xyw"}, "aporte_slam": False,
          "efectivos": 80, "descartadas": 0, "ventanas": 3, "cargada": False,
          "imu": {"motivo": "sin medir", "buenas": 0, "malas": 0, "correcciones": 0, "rot_grados": None},
          "atraso_cuerpo_ms": 0.0, "atraso_objetivo_ms": 0.0, "guardado_hace_s": None, "archivo": "x"}
    se = {"reflejos": {"piso": -0.41, "sacados_por_nube": 80.0},
          "autocalib": {"imu_vs_nominal_grados": 0.0, "correcciones_imu": 0,
                        "montaje": {"falta_rolido": 0.0, "falta_cabeceo": 0.0, "n": 2, "confiable": False,
                                    "motivo": "ok", "vs_calibrar_lidar_grados": 0.0, "correcciones": 0},
                        "guardado_hace_s": None}}
    fl = {"efectivos": 80, "puntos": 400, "ms": 9.0, "vel_patas": 0}
    txt, listo = V.pantalla(ac, se, fl, {"ac": 0.5})
    assert not listo and "RECTO" in txt and "pocas cosas" in txt
    for k in "xyw":
        ac["escala"][k].update({"k": 1.8, "n": 40, "rms": 0.04, "confiable": True})
    ac["imu"].update({"buenas": 3, "rot_grados": 0.4, "correcciones": 2})
    se["autocalib"]["montaje"]["correcciones"] = 1
    txt, listo = V.pantalla(ac, se, fl, {"ac": 0.5})
    assert listo and "LISTO" in txt
    print("ok  pantalla de 'go2v2 autocalib': esperando / que hacer / LISTO")


if __name__ == "__main__":
    probar_visor()
    with tempfile.TemporaryDirectory() as d:
        probar_patas(d)
    with tempfile.TemporaryDirectory() as d:
        probar_frenada(d)
    with tempfile.TemporaryDirectory() as d:
        probar_patas_siempre(d)
    with tempfile.TemporaryDirectory() as d:
        probar_sensores(d)
    print("OK autocalib nodos")
