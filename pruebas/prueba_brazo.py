"""19/11 go2_brazo (myCobot 280 + webcam en la punta), sin ROS ni brazo:
  1. cinematica: igual al URDF oficial (kinematics.py de mycobot_quest_ros2), poses seguras, 'mirar a' converge;
  2. SEGUIR PERSONA en lazo cerrado: brazo simulado (velocidad de los servos), camara a 30 fps, YOLO simulado con
     60 ms de atraso, 10 % de cuadros sin deteccion, otra persona cerca y una tapada de 1 s. La persona camina de
     costado, se acerca, se aleja y da media vuelta alrededor del perro. Mide cuanto tiempo la tiene en la imagen;
  3. ASOMARSE: el perro ve una bajada; el brazo se asoma, saca dos fotos (render con textura) y dice real / falsa;
  4. SEGURIDAD: perro rapido / escalera / acostado -> plegado; vuelve solo; nada debajo del lomo;
  5. botones: R3 prende y apaga 'persona', L3 'vigia'.

    python3 pruebas/prueba_brazo.py
"""
import math
import os
import sys

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "..", "ros_ws", "src", "go2_v2"))
sys.path.insert(0, AQUI)
from go2_v2 import brazo_cine as BC          # noqa: E402
from go2_v2 import brazo_logica as BL        # noqa: E402
from go2_v2 import brazo_vision as BV        # noqa: E402

FALLAS = []


def chequear(ok, texto):
    print("%s %s" % ("ok " if ok else "MAL", texto))
    if not ok:
        FALLAS.append(texto)


class BrazoSim(object):
    """Servos: cada articulacion va al objetivo a ~2 x velocidad grados/s (speed 100 ~ 200 grados/s)."""

    def __init__(self, q):
        self.q = np.array(q, float)
        self.obj = self.q.copy()
        self.vel = 30

    def mandar(self, q, vel):
        self.obj, self.vel = np.array(q, float), vel

    def paso(self, dt):
        vmax = 2.0 * self.vel * dt
        self.q += np.clip(self.obj - self.q, -vmax, vmax)


def det_persona(cam, T_cam, p, rng, ruido=4.0, alto=1.65, ancho=0.45):
    """Recuadro de una persona parada con el pecho en p (marco del brazo): pies a p_z - 1.2, cabeza a p_z + 0.45."""
    pies = p + np.array([0, 0, -1.2])
    cab = p + np.array([0, 0, 0.45])
    u, v, z = cam.proyectar(T_cam, np.vstack([pies, cab]))
    if np.any(z < 0.2):
        return None
    uc = 0.5 * (u[0] + u[1])
    w = cam.fx * ancho / z.mean()
    x1, x2 = uc - w / 2, uc + w / 2
    y1, y2 = min(v), max(v)
    if x2 < 0 or x1 > cam.w or y2 < 0 or y1 > cam.h:
        return None
    x1, x2 = max(0, x1), min(cam.w, x2)
    y1, y2 = max(0, y1), min(cam.h, y2)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    n = rng.normal(0, ruido, 4)
    return BV.Det("persona", 0.8, x1 + n[0], y1 + n[1], x2 + n[2], y2 + n[3])


def recorrido(t):
    """La persona (pecho, marco del brazo; el piso del perro esta en z = -0.36, el pecho a ~1.2 m del piso). Arranca
    enfrente (la que elige al apretar R3), camina de costado a 1 m/s, vuelve acercandose y da una vuelta de 150
    grados alrededor del perro a 1.3 m (0.8 m/s)."""
    z = 0.85
    if t < 4:
        return np.array([2.0, -1.0 * t, z])
    if t < 8:
        f = (t - 4) / 4.0
        return np.array([2.0 - 0.7 * f, -4.0 + 4.0 * f, z])
    a = 0.8 / 1.3 * (t - 8)
    a = min(a, math.radians(150))
    return np.array([1.3 * math.cos(a), 1.3 * math.sin(a), z])


def seguir_persona(T=24.0, seed=0, verbose=False):
    rng = np.random.default_rng(seed)
    cam = BC.Camara()
    br = BL.Brazo(cam, BC.Montaje())
    br.ordenar(0.0, "persona")
    sim = BrazoSim(BC.POSES["plegado"])
    seg = BV.Seguidor3D("persona")
    perro = BL.Perro()
    perro.pose_ok = True
    dt = 1.0 / 30.0
    pendiente = None          # (t_listo, t_foto, dets, T_cam)
    en_imagen = 0
    errores = []
    n = 0
    perdidas = 0
    estado_prev = True
    t_cmd = 0.0
    for k in range(int(T / dt)):
        t = k * dt
        sim.paso(dt)
        p = recorrido(t)
        otra = np.array([2.6, 1.6, 0.85])                     # otra persona quieta (no se tiene que cambiar a ella)
        T_cam = cam.pose(sim.q)
        tapada = 10.0 < t < 11.0                               # alguien pasa por delante 1 s
        # la camara 've' a la persona?
        u, v, z = cam.proyectar(T_cam, p)
        visible = z[0] > 0 and 0 <= u[0] <= cam.w and 0 <= v[0] <= cam.h
        if t > 3.0:
            n += 1
            en_imagen += visible
            d = p - T_cam[:3, 3]
            errores.append(math.degrees(math.acos(float(np.clip(T_cam[:3, 2] @ d / np.linalg.norm(d), -1, 1)))))
            if estado_prev and not visible:
                perdidas += 1
            estado_prev = visible
        # YOLO: una imagen cada 66 ms, la respuesta 60 ms despues
        if pendiente is None and k % 2 == 0:
            dets = []
            if not tapada and rng.random() > 0.1:
                dd = det_persona(cam, T_cam, p, rng)
                if dd is not None:
                    dets.append(dd)
            do = det_persona(cam, T_cam, otra, rng)
            if do is not None:
                dets.append(do)
            pendiente = (t + 0.06, t, dets, T_cam)
        if pendiente is not None and t >= pendiente[0]:
            _, tf, dets, Tc = pendiente
            pendiente = None
            if not seg.activo:
                seg.elegir(tf, [d for d in dets], Tc, cam)
            elif not seg.actualizar(tf, dets, Tc, cam):
                seg.avanzar(tf)
        # el brazo recibe ordenes a 15 Hz
        if t - t_cmd >= 1.0 / 15.0:
            t_cmd = t
            r = br.ciclo(t, sim.q, perro, seg if seg.activo else None)
            if r is not None:
                sim.mandar(*r)
        if verbose and k % 30 == 0:
            print("%.1f %s %s err %.1f" % (t, br.texto, visible, errores[-1] if errores else -1))
    errores = np.array(errores)
    return dict(en_imagen=en_imagen / max(n, 1), err_med=float(np.median(errores)),
                err_p90=float(np.percentile(errores, 90)), perdidas=perdidas, saludo=br.saludado,
                eventos=[e for _, e in br.eventos])


def asomarse(caida, seed=0):
    import sim_bajada as S
    rng = np.random.default_rng(seed)
    cam = BC.Camara()
    mont = BC.Montaje((-0.05, 0.0, 0.0), 0.0)
    br = BL.Brazo(cam, mont, quieto=False)          # asomarse solo: vigia completo (no la etapa 'quieto')
    br.ordenar(0.0, "vigia")
    sim = BrazoSim(BC.POSES["plegado"])
    perro = BL.Perro()
    perro.pose_ok = True
    ang = 0.4
    perro.T_mapa_base = BC.T_de(BC.rot_z(ang), [2.0, 1.0, 0.0])      # el perro en (2, 1) mirando a 23 grados
    z_piso_mapa = -0.36
    # la bajada 0.85 m adelante del brazo, en el mapa
    borde_brazo = np.array([0.80, 0.0, z_piso_mapa])
    borde_mapa = mont.a_mapa(perro.T_mapa_base, borde_brazo)
    d = BL.Duda("caida", borde_mapa, yaw_mapa=ang, ancho=1.0, piso=z_piso_mapa)
    br.poner_dudas(0.0, [d])
    dt = 1.0 / 30.0
    res = None
    for k in range(int(25.0 / dt)):
        t = k * dt
        sim.paso(dt)
        r = br.ciclo(t, sim.q, perro)
        if r is not None:
            sim.mandar(*r)
        cual = br.quiere_foto()
        if cual:
            q_med = sim.q + rng.normal(0, 0.3, 6)                     # los servos leen con error
            img = S.render(cam, cam.pose(sim.q), z_piso_mapa, borde_brazo[0] + 0.05, caida, rng=rng)
            br.dar_foto(cual, img, cam.pose(q_med))
        c = br.para_calcular()
        if c is not None:
            ia, Ta, ib, Tb, borde, yaw, zp, ancho, duda = c
            res = BV.verificar_bajada(ia, Ta, ib, Tb, cam, borde, yaw, zp, ancho)
            br.resultado(t, res)
            return res, t, br
    return res, None, br


def seguridad():
    cam = BC.Camara()
    br = BL.Brazo(cam, BC.Montaje())
    br.ordenar(0.0, "persona")
    perro = BL.Perro()
    sim = BrazoSim(BC.POSES["cuello"])
    out = []
    for t, v, esc, aco in ((0.0, 0.2, False, False), (1.0, 1.2, False, False), (1.5, 1.2, False, False),
                           (2.0, 0.2, False, False), (2.8, 0.2, False, False), (3.8, 0.2, False, False),
                           (4.0, 0.0, True, False), (6.0, 0.0, False, True)):
        perro.v, perro.escalera, perro.acostado = v, esc, aco
        r = br.ciclo(t, sim.q, perro)
        out.append((t, br.modo, br.riesgo))
    return out, br


def botones():
    cam = BC.Camara()
    br = BL.Brazo(cam, BC.Montaje())
    br.ordenar(0.0, "vigia")
    seq = []
    br.alternar(1.0, "persona")
    seq.append(br.modo_pedido)
    br.alternar(2.0, "persona")
    seq.append(br.modo_pedido)
    br.alternar(3.0, "plegado")
    seq.append(br.modo_pedido)
    br.alternar(4.0, "plegado")
    seq.append(br.modo_pedido)
    return seq


if __name__ == "__main__":
    # 1. cinematica
    try:
        sys.path.insert(0, os.path.expanduser("~/mycobot_quest_ros2/src/mycobot_quest"))
        from mycobot_quest.kinematics import SerialChain
        urdf = os.path.expanduser("~/mycobot_quest_ros2/src/mycobot_280_description/urdf/mycobot_280_m5.urdf")
        ch = SerialChain(urdf, "joint6output_to_joint6")
        rng = np.random.default_rng(0)
        e = max(np.abs(ch.fk(np.radians(q)) - BC.fk(q)).max() for q in rng.uniform(BC.Q_MIN, BC.Q_MAX, (200, 6)))
        chequear(e < 1e-9, "cinematica = la del URDF oficial (error %.1e)" % e)
    except Exception as ex:  # noqa: BLE001
        print("(sin ~/mycobot_quest_ros2 para comparar la cinematica: %s)" % ex)
    chequear(all(BC.seguro(q) for q in BC.POSES.values()), "poses plegado / cero / cuello: todo por encima del lomo")
    cam = BC.Camara()
    m = BC.Mirar(cam)
    errs = []
    for p in ([1.5, 0, -0.3], [1.0, 1.0, 0.3], [0.6, 0, -0.35], [-0.5, 1.5, 0.5], [0.3, -0.9, -0.3], [2, -0.8, 1.2]):
        q, err = m.resolver(p, BC.POSES["cuello"], iters=30)
        errs.append(err)
        chequear(BC.seguro(q), "mirar a %s: seguro" % (p,))
    chequear(max(errs) < 1.0, "mirar a un punto: apunta con error max %.2f grados" % max(errs))
    # 2. seguir persona
    for seed in (0, 1, 2):
        r = seguir_persona(seed=seed)
        chequear(r["en_imagen"] > 0.88 and r["err_med"] < 8.0,
                 "seguir persona (seed %d): en la imagen %.0f %% del tiempo, error mediano %.1f grados, p90 %.1f, "
                 "se salio %d veces, saludo %s" % (seed, 100 * r["en_imagen"], r["err_med"], r["err_p90"],
                                                   r["perdidas"], r["saludo"]))
    # 3. asomarse
    for caida, esperado in ((0.17, "real"), (0.0, "falsa"), (0.30, "real")):
        res, t, br = asomarse(caida)
        chequear(res is not None and res["veredicto"] == esperado,
                 "asomarse a una caida de %.0f cm: %s en %.1f s (%s)" % (
                     100 * caida, None if res is None else res["veredicto"], t or -1,
                     None if res is None else res["motivo"]))
    # 4. seguridad
    out, br = seguridad()
    modos = [m for _, m, _ in out]
    chequear(modos == ["persona", "plegado", "plegado", "plegado", "plegado", "persona", "plegado", "plegado"],
             "seguridad: rapido / escalera / acostado -> plegado; vuelve 1.5 s despues (%s)" % modos)
    # 5. botones
    seq = botones()
    chequear(seq == ["persona", "vigia", "plegado", "vigia"], "R3 / L3 prenden y apagan (%s)" % seq)
    # 6. 19/11 etapa temprana: vigia QUIETO y se engancha solo a una persona; si la pierde 3 s, vuelve a quieto
    br = BL.Brazo(BC.Camara(), BC.Montaje())
    br.ordenar(0.0, "vigia")
    perro = BL.Perro()
    q = np.array(BC.POSES["plegado"], float)
    qs = []
    for k in range(200):
        r = br.ciclo(k / 15.0, q, perro, None)
        if r is not None:
            q = q + np.clip(r[0] - q, -6, 6)
        if k > 120:
            qs.append(q.copy())
    mov = float(np.ptp(np.array(qs), axis=0).max())
    chequear(br.modo == "vigia" and mov < 0.5, "vigia quieto: no barre (se movio %.2f grados en 5 s)" % mov)
    br.enganchar(14.0)
    r = br.ciclo(14.1, q, perro, None)
    chequear(br.modo == "persona" and br.auto, "ve una persona -> se engancha solo (%s)" % br.modo)
    for k in range(60):
        br.ciclo(14.2 + k / 15.0, q, perro, None)
    chequear(br.modo_pedido == "vigia" and br.modo == "vigia" and not br.auto,
             "la pierde 3 s -> vuelve a vigia quieto (%s / %s)" % (br.modo_pedido, br.texto))
    br.ordenar(20.0, "persona")
    for k in range(100):
        br.ciclo(20.1 + k / 15.0, q, perro, None)
    chequear(br.modo == "persona", "con R3 / orden NO se suelta al perderla: busca (%s)" % br.texto)
    print("OK brazo" if not FALLAS else "FALLAN %d: %s" % (len(FALLAS), FALLAS))
    sys.exit(1 if FALLAS else 0)
