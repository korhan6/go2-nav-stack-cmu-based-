"""El guardian: ordenes frescas -> Move; orden vencida -> StopMove; acostado/bloqueado/pausa no
caminan; combinaciones del PS4. Sin ROS: python3 v2/pruebas/prueba_guardian.py"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ros_ws", "src", "go2_v2"))
from go2_v2.guardian_logica import (API_FREEWALK, API_MOVE, API_RECOVERYSTAND,  # noqa: E402
                                    API_STANDDOWN, API_STANDUP, API_STOPMOVE, BOTON, Guardian)


def apis(lista):
    return [a for a, _ in lista]


def correr(g, t0, t1, dt=0.02, terreno=True):
    out = []
    t = t0
    while t < t1 - 1e-9:
        if terreno:
            g.terreno(t)               # el mapa de terreno llega normal
        out += g.paso(t)
        t += dt
    return out


def main():
    g = Guardian(vx_max=1.0, vy_max=0.6, wz_max=1.5, vigencia=0.25)
    # 0) sin mapa de terreno todavia: no camina
    g.orden(0.0, 0.5, 0.0, 0.0)
    assert API_MOVE not in apis(g.paso(0.0))
    # 1) orden fresca -> Move a 50 Hz, recortada
    g.terreno(0.0)
    g.orden(0.0, 2.0, -0.3, 0.2)
    o = g.paso(0.0)
    # 2.0 m/s > 1.0: se escala TODO a la mitad (la diagonal mantiene su direccion)
    assert apis(o) == [API_MOVE] and o[0][1] == {"x": 1.0, "y": -0.15, "z": 0.2}, o
    # 2) el planificador se calla: a los 0.25 s StopMove (y uno de respaldo), despues silencio
    o = correr(g, 0.02, 1.0)
    assert apis(o).count(API_MOVE) == 12, apis(o)            # 0.02 .. 0.24
    assert apis(o).count(API_STOPMOVE) == 2, apis(o)
    o = correr(g, 1.0, 3.0)
    assert o == [], o
    # 3) orden cero -> un StopMove (no spam)
    g.orden(3.0, 0.5, 0.0, 0.0)
    g.paso(3.0)
    g.orden(3.02, 0.0, 0.0, 0.0)
    o = g.paso(3.02) + g.paso(3.04) + correr(g, 3.06, 3.5)
    assert apis(o).count(API_STOPMOVE) == 2 and API_MOVE not in apis(o), apis(o)
    # 4) acostado: StopMove, a los 0.5 s StandDown, y despues ignora ordenes
    o = g.acostar(4.0)
    o += correr(g, 4.0, 5.0)
    assert API_STANDDOWN in apis(o) and API_STOPMOVE in apis(o)
    g.orden(5.0, 0.5, 0, 0)
    assert API_MOVE not in apis(correr(g, 5.0, 5.2))
    # levantar: StandUp, BalanceStand, FreeWalk SIN StopMove en el medio, y no camina mientras tanto
    o = g.levantar(6.0)
    g.slam_reiniciado(6.0)                    # (despues de acostarse hace falta slam-reset; ver abajo)
    t = 6.0
    while t < 9.5:
        g.terreno(t)
        g.orden(t, 0.4, 0.0, 0.0)             # el planificador ya tiene una orden lista
        o += g.paso(t)
        t += 0.02
    assert [a for a in apis(o) if a != API_MOVE] == [API_STANDUP, 1002, API_FREEWALK], apis(o)
    primer_move = [i for i, a in enumerate(apis(o)) if a == API_MOVE][0]
    assert apis(o).index(API_FREEWALK) < primer_move          # camina recien despues de pararse
    g.orden(9.0, 0.3, 0, 0)
    assert apis(g.paso(9.0)) == [API_MOVE]
    # 5) PS4: CIRCULO = pausa (corta), otra vez = sigue
    b = [0] * 13
    b[BOTON["circulo"]] = 1
    o = g.joystick(9.1, b)
    assert g.pausa and API_STOPMOVE in apis(o)
    g.orden(9.2, 0.3, 0, 0)
    assert API_MOVE not in apis(g.paso(9.2))
    g.joystick(9.3, [0] * 13)
    g.joystick(9.4, b)
    assert not g.pausa
    # SHARE + CUADRADO = bloquear; otra vez = desbloquear. L1 solo (borra el grafo de FAR) no hace nada aca
    b = [0] * 13
    b[BOTON["l1"]] = 1
    b[BOTON["cuadrado"]] = 1
    g.joystick(9.9, b)
    assert not g.bloqueado
    g.joystick(9.95, [0] * 13)
    b = [0] * 13
    b[BOTON["share"]] = 1
    g.joystick(10.0, b)
    b2 = list(b)
    b2[BOTON["cuadrado"]] = 1
    g.joystick(10.1, b2)
    assert g.bloqueado
    g.joystick(10.2, b)
    g.joystick(10.3, b2)
    assert not g.bloqueado
    # SHARE + CRUZ = acostar (sostener no repite)
    b3 = list(b)
    b3[BOTON["cruz"]] = 1
    g.joystick(11.0, b3)
    assert g.acostado
    n = len(g.agenda)
    g.joystick(11.1, b3)
    assert len(g.agenda) == n
    # SHARE + CIRCULO = recuperar (no es la pausa)
    g.joystick(11.5, b)
    b4 = list(b)
    b4[BOTON["circulo"]] = 1
    o = g.joystick(11.6, b4) + correr(g, 11.6, 16.0)
    assert API_RECOVERYSTAND in apis(o) and not g.pausa and not g.acostado
    assert g.slam_dudoso                         # se cayo / se acosto: pide slam-reset
    g.slam_reiniciado(16.0)
    # 6) odometria vieja (Point-LIO caido): para, avisa UNA vez, y sigue cuando vuelve
    g.joystick(16.0, [0] * 13)
    g.orden(16.0, 0.5, 0, 0, edad_odom=0.1)
    assert apis(g.paso(16.0)) == [API_MOVE]
    g.avisos = []
    o = []
    for k in range(10):
        g.terreno(16.02 + k * 0.02)
        g.orden(16.02 + k * 0.02, 0.5, 0, 0, edad_odom=1.0 + k * 0.02)
        o += g.paso(16.02 + k * 0.02)
    assert API_MOVE not in apis(o) and API_STOPMOVE in apis(o)
    assert sum(a.startswith("PARO") for a in g.avisos) == 1, g.avisos
    g.orden(16.3, 0.5, 0, 0, edad_odom=0.1)
    g.terreno(16.3)
    assert apis(g.paso(16.3)) == [API_MOVE]
    # ...pero en MANUAL (R2) si camina aunque la odometria este vieja (salida de emergencia)
    ejes = [0.0] * 8
    ejes[5] = -1.0
    g.joystick(16.4, [0] * 13, ejes)
    g.orden(16.4, 0.5, 0, 0, edad_odom=5.0)
    assert apis(g.paso(16.4)) == [API_MOVE]
    g.joystick(16.5, [0] * 13, [0.0] * 8)
    # 7) mapa de terreno que deja de llegar: para
    g.orden(16.6, 0.5, 0, 0, edad_odom=0.1)
    o = correr(g, 16.6, 19.0, terreno=False)
    assert API_STOPMOVE in apis(o)
    # 8) velocidad minima (si se activa): 0.1 m/s -> 0.2; 0.03 (casi quieto) no se toca
    g2 = Guardian(v_min_caminar=0.2)
    g2.terreno(0)
    g2.orden(0, 0.1, 0.0, 0.0)
    assert abs(g2.paso(0)[0][1]["x"] - 0.2) < 1e-9
    g2.orden(0.1, 0.03, 0.0, 0.0)
    assert abs(g2.paso(0.1)[0][1]["x"] - 0.03) < 1e-9
    # lidar: con lidar_max, sin nube no camina (Point-LIO solo con IMU); al volver la nube, sigue
    g = Guardian(lidar_max=0.5)
    g.terreno(0.0)
    g.orden(0.0, 0.5, 0.0, 0.0)
    assert API_MOVE not in apis(g.paso(0.0)) and "lidar" in g.motivo_parada
    g.lidar(0.0)
    g.orden(0.02, 0.5, 0.0, 0.0)
    assert apis(g.paso(0.02)) == [API_MOVE]
    g.terreno(0.6)
    g.orden(0.6, 0.5, 0.0, 0.0)
    o = g.paso(0.6)                                  # 0.6 s sin nube: StopMove
    assert API_STOPMOVE in apis(o) and API_MOVE not in apis(o), o
    g.lidar(0.62)
    g.terreno(0.62)
    g.orden(0.62, 0.5, 0.0, 0.0)
    assert API_MOVE in apis(g.paso(0.62))
    # anti-giro: girar en el sitio mas de giro_max (fuera de manual) -> quieto; avanzar lo resetea
    g = Guardian(giro_max=6.0)
    t = 0.0
    while t < 5.9:
        g.terreno(t)
        g.orden(t, 0.0, 0.0, 1.0)
        assert API_MOVE in apis(g.paso(t)), t
        t += 0.1
    seen = []
    while t < 6.6:
        g.terreno(t)
        g.orden(t, 0.0, 0.0, 1.0)
        seen += apis(g.paso(t))
        t += 0.1
    assert API_STOPMOVE in seen and "gira en el sitio" in g.motivo_parada, seen
    g.terreno(t)
    g.orden(t, 0.4, 0.0, 0.2)                        # el planificador encontro camino: sigue
    assert API_MOVE in apis(g.paso(t))
    # en manual (teclado A/D) girar no cuenta
    g = Guardian(giro_max=6.0)
    g.modo_manual([0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0])
    for k in range(100):
        g.orden(k * 0.1, 0.0, 0.0, 1.0)
        assert API_MOVE in apis(g.paso(k * 0.1))
    # salto del SLAM: la pose se "teletransporta" 3 m -> frena y queda frenado (hasta relanzar)
    g = Guardian(salto_vel=2.5, salto_giro=4.0)
    for k in range(20):                                # camina normal a 0.5 m/s
        g.pose(k * 0.1, 0.05 * k, 0.0, 0.0)
        g.terreno(k * 0.1)
        g.orden(k * 0.1, 0.5, 0.0, 0.0)
        assert API_MOVE in apis(g.paso(k * 0.1)), k
    assert g.salto is None
    g.pose(2.0, 0.95, 3.0, 0.0)                         # salto de 3 m en 0.1 s
    g.terreno(2.0)
    g.orden(2.0, 0.5, 0.0, 0.0)
    o = g.paso(2.0)
    assert API_MOVE not in apis(o) and API_STOPMOVE in apis(o) and "SLAM salto" in g.motivo_parada, o
    g.pose(2.1, 0.95, 3.05, 0.0)
    g.terreno(2.1)
    g.orden(2.1, 0.5, 0.0, 0.0)
    assert API_MOVE not in apis(g.paso(2.1))            # sigue frenado
    # giro instantaneo de 120 grados tambien es salto
    g = Guardian(salto_vel=2.5, salto_giro=4.0)
    g.pose(0.0, 0, 0, 0.0)
    g.pose(0.1, 0, 0, 2.1)
    assert g.salto is not None
    # girar rapido de verdad (1 rad/s) no es salto
    g = Guardian(salto_vel=2.5, salto_giro=4.0)
    for k in range(30):
        g.pose(k * 0.1, 0, 0, 0.1 * k)
    assert g.salto is None
    # acostarse deja el SLAM en duda: no camina autonomo hasta slam_reiniciado
    g = Guardian()
    g.acostar(0.0)
    g.levantar(1.0)
    g.terreno(10.0)
    g.orden(10.0, 0.5, 0.0, 0.0)
    assert API_MOVE not in apis(g.paso(10.0)) and "slam-reset" in g.motivo_parada
    g.slam_reiniciado(10.1)
    g.terreno(10.2)
    g.orden(10.2, 0.5, 0.0, 0.0)
    assert API_MOVE in apis(g.paso(10.2))
    g = Guardian(salto_vel=2.5)
    g.pose(0.0, 0, 0, 0)
    g.pose(0.1, 3, 0, 0)
    assert g.salto
    g.slam_reiniciado(0.2)
    assert g.salto is None
    # da vueltas sin avanzar: +-60 grados/s de un lado al otro 8 s sin moverse -> quieto; orden nueva lo suelta
    g = Guardian(vueltas_rad=4.0, vueltas_s=8.0, sensor_x=0.3)
    yaw, t, quieto = 0.0, 0.0, False
    while t < 12.0:
        w = 1.05 if int(t / 2.5) % 2 == 0 else -1.05
        yaw += w * 0.1
        g.pose(t, 0.3 * math.cos(yaw), 0.3 * math.sin(yaw), yaw)    # el lidar va 0.3 m adelante del centro
        g.terreno(t)
        g.orden(t, 0.02, 0.0, w)
        if API_MOVE not in apis(g.paso(t)):
            quieto = True
            break
        t += 0.1
    assert quieto and "da vueltas" in g.motivo_parada and t <= 9.0, (t, g.motivo_parada)
    g.orden_usuario()
    g.terreno(t + 0.1)
    g.orden(t + 0.1, 0.3, 0.0, 0.0)
    assert API_MOVE in apis(g.paso(t + 0.1))
    # caminar en curva (avanza) no cuenta
    g = Guardian(vueltas_rad=4.0, vueltas_s=8.0)
    yaw = 0.0
    x = y = 0.0
    for k in range(120):
        yaw += 0.05
        x += 0.04 * math.cos(yaw)
        y += 0.04 * math.sin(yaw)
        g.pose(k * 0.1, x, y, yaw)
        g.terreno(k * 0.1)
        g.orden(k * 0.1, 0.4, 0.0, 0.5)
        assert API_MOVE in apis(g.paso(k * 0.1)), k
    # coherencia SLAM/perro: girando en el sitio el lidar debe quedar adelante del centro de giro
    for L, debe_parar in ((0.3, False), (-0.25, True)):
        g = Guardian(coherencia_m=0.05)
        yaw, parado = 0.0, False
        for k in range(1500):                      # 30 s girando a 0.8 rad/s
            t = k * 0.02
            yaw += 0.8 * 0.02
            g.terreno(t)
            g.orden(t, 0.0, 0.0, 0.8)
            if API_MOVE not in apis(g.paso(t)):
                parado = True
                break
            if k % 5 == 0:
                g.pose(t, L * math.cos(yaw), L * math.sin(yaw), yaw)
        assert parado == debe_parar, (L, parado, g.centros[-3:])
    assert "slam-reset" in g.motivo_parada
    # SUAVIZADO: arranca en rampa, el giro cambia de sentido pasando por cero sin saltos, frena en rampa
    S = {"acc_lin": 0.8, "dec_lin": 1.5, "acc_lat": 0.6, "dec_lat": 1.2, "acc_giro": 2.0, "dec_giro": 3.0,
         "tau_giro": 0.15}
    g = Guardian(suavizado=S)
    envs = []
    for k in range(150):                                    # 3 s: adelante 0.4 y girar +1, despues -1
        t = k * 0.02
        g.terreno(t)
        g.orden(t, 0.4, 0.0, 1.0 if t < 1.5 else -1.0)
        o = g.paso(t)
        envs += [p for a, p in o if a == API_MOVE]
    xs = [e["x"] for e in envs]
    zs = [e["z"] for e in envs]
    assert xs[0] < 0.05 and abs(xs[-1] - 0.4) < 1e-6                      # rampa, no salto a 0.4
    assert max(abs(b - a) for a, b in zip(xs, xs[1:])) <= 0.8 * 0.02 + 1e-6
    assert max(abs(b - a) for a, b in zip(zs, zs[1:])) <= 3.0 * 0.02 + 1e-6   # sin tirones en el giro
    assert zs[-1] < -0.9 and any(abs(z) < 0.07 for z in zs)                # cambio de sentido pasando por 0
    # el planificador manda parar: frena en rampa (menos de 0.5 s) y despues StopMove
    o = []
    for k in range(40):
        t = 3.0 + k * 0.02
        g.terreno(t)
        g.orden(t, 0.0, 0.0, 0.0)
        o += g.paso(t)
    movs = [p["x"] for a, p in o if a == API_MOVE]
    assert movs and movs[0] < 0.4 and API_STOPMOVE in apis(o) and len(movs) <= 25, (len(movs), movs[:3])
    # parada de SEGURIDAD: instantanea, sin rampa
    g = Guardian(suavizado=S, lidar_max=0.5)
    for k in range(100):
        g.lidar(k * 0.02)
        g.terreno(k * 0.02)
        g.orden(k * 0.02, 0.4, 0.0, 0.0)
        g.paso(k * 0.02)
    g.terreno(3.0)
    g.orden(3.0, 0.4, 0.0, 0.0)
    o = g.paso(3.0)                                         # 1 s sin lidar
    assert API_STOPMOVE in apis(o) and API_MOVE not in apis(o)
    # LLEGADA: el planificador manda 0.5 m/s y giros de +-1 cerca de la meta -> el guardian baja el tope
    LL = {"frenar_desde": 1.5, "d_llegada": 0.4, "v_lejos": 0.5, "v_llegada": 0.25, "giro_llegada": 0.5}
    g = Guardian(llegada=LL)

    def mov(g, t, d, llego=False, vx=0.5, wz=1.0):
        g.terreno(t)
        g.meta(t, d, llego)
        g.orden(t, vx, 0.0, wz)
        return [p for a, p in g.paso(t) if a == API_MOVE], g.paso
    m, _ = mov(g, 0.0, 3.0)
    assert m[0]["x"] == 0.5 and m[0]["z"] == 1.0                           # lejos: no se toca
    m, _ = mov(g, 0.1, 0.95, wz=1.4)
    assert 0.3 < m[0]["x"] < 0.4 and abs(m[0]["z"] - 1.0) < 1e-6, m      # a 1 m: ya frena (giro tope 1.0)
    m, _ = mov(g, 0.2, 0.4, wz=-1.0)
    assert abs(m[0]["x"] - 0.25) < 1e-6 and abs(m[0]["z"] + 0.5) < 1e-6, m  # al final: 0.25 y 30 grados/s
    m, _ = mov(g, 0.3, 0.3, llego=True)                                     # llego: QUIETO
    assert not m and not g.moviendo and any("llego" in a for a in g.avisos)
    m, _ = mov(g, 0.4, 0.3, llego=True)
    assert not m                                                            # y sigue quieto
    g.palanca(0.5)                                                          # PS4/teclado: manda el usuario
    m, _ = mov(g, 0.5, 0.3, llego=True)
    assert m and m[0]["x"] == 0.5
    g.manual = True                                                         # manual (R2): no se mete
    m, _ = mov(g, 2.0, 0.3, llego=True)
    assert m and m[0]["x"] == 0.5
    g.manual = False
    m, _ = mov(g, 3.0, 4.0)                                                 # meta nueva lejos: sigue normal
    assert m and m[0]["x"] == 0.5
    g.terreno(5.0)
    g.orden(5.0, 0.5, 0.0, 0.0)                                             # metas callado > 1 s: no frena
    assert [p for a, p in g.paso(5.0) if a == API_MOVE][0]["x"] == 0.5
    # llegada + suavizado: al llegar frena en rampa (no de golpe) y despues StopMove
    g = Guardian(suavizado=S, llegada=LL)
    for k in range(100):
        t = k * 0.02
        mov(g, t, 0.6)
    o = []
    for k in range(40):
        t = 2.0 + k * 0.02
        g.terreno(t)
        g.meta(t, 0.3, True)
        g.orden(t, 0.3, 0.0, 0.0)
        o += g.paso(t)
    movs = [p["x"] for a, p in o if a == API_MOVE]
    assert movs and movs[0] > 0.2 and API_STOPMOVE in apis(o) and not g.moviendo, movs[:3]
    # BOTONES SOLOS: CRUZ = acostar, TRIANGULO = levantar (sin SHARE)
    g = Guardian()
    b = [0] * 13
    b[BOTON["cruz"]] = 1
    o = g.joystick(0.0, b) + correr(g, 0.0, 1.0)
    assert g.acostado and API_STANDDOWN in apis(o)
    g.joystick(1.0, [0] * 13)
    b = [0] * 13
    b[BOTON["triangulo"]] = 1
    o = g.joystick(1.1, b) + correr(g, 1.1, 4.0)
    assert not g.acostado and API_STANDUP in apis(o)
    # FRENO DE CERCANIA: una persona 15 cm delante de la nariz -> no avanza (aunque el planificador lo pida)
    FR = {"largo": 0.70, "ancho": 0.36, "margen": 0.30, "margen_v": 0.4}
    g = Guardian(freno=FR)

    def mueve(g, t, vx, vy=0.0, wz=0.0):
        g.terreno(t)
        g.orden(t, vx, vy, wz)
        return [p for a, p in g.paso(t) if a == API_MOVE]
    g.obstaculos(0.0, [[0.50, 0.05]])                                     # nariz en 0.35: a 15 cm
    assert not mueve(g, 0.0, 0.4) and g.freno_activo == "adelante"
    assert sum("FRENO" in a for a in g.avisos) == 1
    m = mueve(g, 0.02, 0.4, wz=0.5)                                       # girar si puede
    assert m and m[0]["x"] == 0.0 and m[0]["z"] == 0.5
    m = mueve(g, 0.04, -0.3)                                              # alejarse (atras) si
    assert m and m[0]["x"] == -0.3
    g.obstaculos(0.1, [[1.20, 0.0]])                                      # lejos (85 cm): libre
    m = mueve(g, 0.1, 0.4)
    assert m and m[0]["x"] == 0.4 and g.freno_activo is None
    g.obstaculos(0.2, [[0.50, 0.40]])                                     # adelante pero al costado: libre
    assert mueve(g, 0.2, 0.4)[0]["x"] == 0.4
    g.obstaculos(0.3, [[-0.45, 0.0]])                                     # atras: frena solo hacia atras
    assert mueve(g, 0.3, 0.4)[0]["x"] == 0.4 and not mueve(g, 0.32, -0.3)
    g.obstaculos(0.4, [[0.0, 0.30]])                                      # al costado izquierdo
    m = mueve(g, 0.4, 0.3, vy=0.2)
    assert m and m[0]["y"] == 0.0 and m[0]["x"] == 0.3
    assert mueve(g, 0.42, 0.0, vy=-0.2)[0]["y"] == -0.2                   # hacia la derecha si
    # mas rapido = frena antes: a 1 m/s el margen es 0.70 m
    g.obstaculos(0.5, [[0.95, 0.0]])
    assert not mueve(g, 0.5, 1.0) and mueve(g, 0.52, 0.3)
    g.obstaculos(0.6, [[0.50, 0.0]])
    g.manual = True                                                       # manejando sin evasion: no se mete
    assert mueve(g, 0.6, 0.4)[0]["x"] == 0.4
    g.manual = False
    assert mueve(g, 2.0, 0.4)[0]["x"] == 0.4                              # datos viejos (> 1 s): no frena
    probar_giro_y_deriva()
    probar_ubicacion()
    print("OK guardian")


def girar(g, t0, t1, wz_cmd, gira_de_verdad, yaw=0.0, quieto=None):
    """El planificador pide girar en el sitio a wz_cmd; el perro gira 'gira_de_verdad' x lo que manda el guardian.
    Devuelve (t, yaw, moves)."""
    t, moves = t0, 0
    while t < t1:
        g.terreno(t)
        g.lidar(t)
        g.orden(t, 0.0, 0.0, wz_cmd, edad_odom=0.01)
        for api, par in g.paso(t):
            if api == API_MOVE:
                moves += 1
                yaw += par["z"] * 0.02 * gira_de_verdad
        if quieto is not None:
            g.quieto(t, quieto)
        if int(round(t / 0.02)) % 5 == 0:
            g.pose(t, 0.3 * math.cos(yaw), 0.3 * math.sin(yaw), yaw)
        t += 0.02
    return t, yaw, moves


def probar_giro_y_deriva():
    import yaml
    cfg = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ros_ws", "src",
                                           "go2_v2", "config", "guardian.yaml")))["go2_guardian"]["ros__parameters"]
    kw = dict(giro_max=cfg["giro_max_s"], giro_ventana=cfg["giro_ventana_s"], giro_frac=cfg["giro_frac_min"],
              giro_cmd_min=cfg["giro_cmd_min"], giro_reintento=cfg["giro_reintento_s"], deriva_m=cfg["deriva_m"],
              deriva_grados=cfg["deriva_grados"], deriva_s=cfg["deriva_s"],
              suavizado={k: cfg[k] for k in ("acc_lin", "dec_lin", "acc_lat", "dec_lat", "acc_giro", "dec_giro",
                                              "tau_giro")})
    # 30/10 (lo que paso): giro LENTO y bueno (0.45 rad/s, cerca de la meta) de 12 s: antes a los 6 s "no ve camino
    # libre" y quieto para siempre. Ahora no para: el SLAM ve que gira
    g = Guardian(**kw)
    t, yaw, moves = girar(g, 0.0, 12.0, 0.45, 1.0)
    assert g.motivo_parada is None and moves > 550, (g.motivo_parada, moves)
    assert math.degrees(yaw) > 280
    # el perro NO gira (trabado) aunque se lo manden: quieto a los ~3 s, y prueba otra vez a los 5 s
    g = Guardian(**kw)
    t, yaw, moves = girar(g, 0.0, 4.0, 0.8, 0.05)
    assert g.no_gira is not None and "NO gira" in (g.motivo_parada or ""), g.motivo_parada
    t, yaw, moves2 = girar(g, t, t + 4.0, 0.8, 0.05, yaw)
    assert moves2 == 0                                     # quieto mientras espera
    t, yaw, moves3 = girar(g, t, t + 1.5, 0.8, 0.05, yaw)
    assert moves3 > 0                                      # prueba otra vez (antes: quieto para siempre)
    # el tope grande (giro_max_s) no se suelta solo, pero una META NUEVA si (antes no)
    g = Guardian(**dict(kw, giro_max=6.0, giro_frac=0.0))
    t, yaw, _ = girar(g, 0.0, 7.0, 0.8, 1.0)
    assert "gira en el sitio" in (g.motivo_parada or "")
    g.orden_usuario()
    _, _, moves = girar(g, t, t + 1.0, 0.8, 1.0, yaw)
    assert moves > 0
    # DERIVA con el perro quieto (las patas lo dicen): el SLAM se corre 2 cm/s -> no camina solo
    g = Guardian(**kw)
    x = 0.0
    for k in range(60):                                    # 3 s quieto, pose firme
        t = k * 0.05
        g.quieto(t, True)
        g.pose(t, 0.3, 0.0, 0.0)
    assert g.deriva is None
    for k in range(60, 160):                               # el SLAM se corre 5 cm/s con el perro quieto
        t = k * 0.05
        x += 0.05 * 0.05
        g.quieto(t, True)
        g.pose(t, 0.3 + x, 0.0, 0.0)
    assert g.deriva is not None
    g.terreno(t)
    g.lidar(t)
    g.orden(t, 0.4, 0.0, 0.0, edad_odom=0.01)
    assert API_MOVE not in apis(g.paso(t)) and "QUIETO" in g.motivo_parada
    for k in range(160, 260):                              # la pose queda firme 3 s -> sigue
        t = k * 0.05
        g.quieto(t, True)
        g.pose(t, 0.3 + x, 0.0, 0.0)
    assert g.deriva is None
    # caminando (no quieto) moverse NO es deriva
    g = Guardian(**kw)
    for k in range(100):
        t = k * 0.05
        g.quieto(t, False)
        g.pose(t, 0.3 + 0.02 * k, 0.0, 0.0)
    assert g.deriva is None
    print("giro: uno lento y bueno no para; trabado para y reintenta; meta nueva suelta. deriva quieto: frena y vuelve")


def probar_ubicacion():
    """30/10 noche: con el mapa guardado, sin saber donde esta (go2_ubicar: buscando / dudoso / perdido) no camina solo; la
    pose que pone FAST-LIO contra el mapa (/go2/reubicado) no es un 'salto del SLAM'."""
    g = Guardian(salto_vel=2.5, salto_giro=4.0)
    t = 0.0
    for k in range(20):
        t = k * 0.05
        g.pose(t, 0.3, 0.0, 0.0)
    g.ubicar_estado(t, "perdido", "no encaja con el mapa")
    g.terreno(t)
    g.orden(t, 0.4, 0.0, 0.0, edad_odom=0.01)
    assert API_MOVE not in apis(g.paso(t)) and "no se DONDE" in g.motivo_parada
    # FAST-LIO pone la pose 4 m mas alla: sin el aviso seria un salto; con el aviso, no
    g.reubicado(t + 0.05, "(4 m)")
    g.pose(t + 0.1, 4.3, 1.0, 1.0)
    g.pose(t + 0.2, 4.3, 1.0, 1.0)
    assert g.salto is None
    g.ubicar_estado(t + 0.2, "ubicado")
    g.terreno(t + 0.25)
    g.orden(t + 0.25, 0.4, 0.0, 0.0, edad_odom=0.01)
    assert API_MOVE in apis(g.paso(t + 0.25))
    # go2_ubicar se calla (no se lanzo con mapa, o se cayo): no bloquea
    g.ubicar_estado(t + 0.3, "perdido")
    g.orden(t + 5.0, 0.4, 0.0, 0.0, edad_odom=0.01)
    g.terreno(t + 5.0)
    g.pose(t + 5.0, 4.3, 1.0, 1.0)
    assert API_MOVE in apis(g.paso(t + 5.0))
    # sin el aviso, un salto de 4 m SI es un salto
    g2 = Guardian(salto_vel=2.5, salto_giro=4.0)
    g2.pose(0.0, 0.3, 0.0, 0.0)
    g2.pose(0.1, 4.3, 1.0, 1.0)
    assert g2.salto is not None
    print("ubicacion: perdido no camina; la pose puesta contra el mapa no es salto; sin go2_ubicar no bloquea")


if __name__ == "__main__":
    main()
