"""Prueba en LAZO CERRADO del planificador local (30/10), sin ROS (~3-5 min):
mundo 2.5D -> L1 (zona ciega 0.3 m, ve +13 grados adelante, +4 a los costados, -15 atras) -> mapa de terreno ->
go2_metas simplificado (way_point directo o 1.2 m adelante en la ruta, llega a 0.5 m) -> go2_v2/planlocal.py ->
pathFollower de CMU PORTADO del codigo real (commit 43d5f54, parametros de go2_v2.launch) -> guardian_logica.py
REAL (guardian.yaml) -> perro con retardo de 60 ms y primer orden 0.15 s. Choques contra la huella del Go2 (URDF).

Por que (30/10): el perro se paso de la meta y se fue contra una pared. Con el planificador de ese dia este
simulador muestra el pasillo en L de 65 cm con choque de 9 cm; con el de ahora ningun caso choca.

    python3 pruebas/prueba_planlocal_lazo.py            (todos)
    python3 pruebas/prueba_planlocal_lazo.py 4 10       (algunos)
    python3 pruebas/prueba_planlocal_lazo.py --omni     (01/11: con OMNI: segundo pathFollower + rumbo del guardian)
"""

import math
import sys

import numpy as np

import os
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "..", "ros_ws", "src", "go2_v2"))
from go2_v2 import guardian_logica as GL                       # noqa: E402
from go2_v2 import planlocal as PLm                            # noqa: E402
from go2_v2.planlocal import PlanLocal, obstaculos_de_terreno  # noqa: E402

DT = 0.01
SENSOR_X = 0.3
L1_ALTO = 0.30
LARGO, ANCHO = 0.70, 0.31          # cuerpo real del Go2 (para choques)


# ------------------------------------------------------------------------------------------ mundo
class Mundo(object):
    def __init__(self, paredes, alto=1.0, cajas=()):
        """paredes: [((x1, y1), (x2, y2))]. cajas: [(t_aparece, (x, y, lado))] obstaculos que aparecen."""
        self.paredes = [(np.array(a, float), np.array(b, float)) for a, b in paredes]
        self.alto = alto
        self.cajas = list(cajas)
        self.pts = self._muestrear(self.paredes)

    def _muestrear(self, paredes, dh=0.03, dz=0.04):
        out = []
        zs = np.arange(0.02, self.alto, dz)
        for a, b in paredes:
            L = np.linalg.norm(b - a)
            n = max(2, int(L / dh) + 1)
            t = np.linspace(0, 1, n)
            xy = a[None] + t[:, None] * (b - a)[None]
            X = np.repeat(xy, len(zs), 0)
            Z = np.tile(zs, n)
            out.append(np.c_[X, Z])
        return np.vstack(out) if out else np.zeros((0, 3))

    def segmentos(self, t):
        s = list(self.paredes)
        for t0, (x, y, l) in self.cajas:
            if t >= t0:
                h = l / 2
                c = [(x - h, y - h), (x + h, y - h), (x + h, y + h), (x - h, y + h)]
                s += [(np.array(c[i]), np.array(c[(i + 1) % 4])) for i in range(4)]
        return s

    def puntos(self, t):
        extra = [self._muestrear(self.segmentos(t)[len(self.paredes):])] if any(t >= c[0] for c in self.cajas) else []
        return np.vstack([self.pts] + extra) if extra else self.pts


def elev_max(az):
    """Elevacion maxima que ve el L1 del Go2 segun el azimut (rad, 0 = adelante): +13 grados adelante, +4 a los
    costados, -15 atras (L1 al reves e inclinado 15 grados; medido en crudo_2 el 28/10)."""
    c, s = np.cos(az), np.abs(np.sin(az))
    return np.radians(np.where(c >= 0, 13.0 * c + 4.0 * s, 15.0 * c + 4.0 * s))


def ver(pts, l1x, l1y, yaw, rng, ciego=0.3):
    dx, dy = pts[:, 0] - l1x, pts[:, 1] - l1y
    r = np.hypot(dx, dy)
    az = np.arctan2(dy, dx) - yaw
    el = np.arctan2(pts[:, 2] - L1_ALTO, r)
    k = (r >= ciego) & (r <= 8.0) & (el <= elev_max(az))
    v = pts[k].copy()
    v += rng.normal(0, 0.01, v.shape)
    return v


# huella del Go2 (URDF de Unitree: tronco de 0.38 x 0.09, cabeza hasta x 0.34 de +-0.05, caderas en x +-0.193 y
# patas en el plano |y| 0.142 + pie 0.022, rodillas hacia atras): cajas (x0, x1, medio ancho)
HUELLA = ((-0.25, 0.24, 0.165), (0.24, 0.345, 0.06), (-0.30, -0.25, 0.14))


def dist_cuerpo_pared(x, y, yaw, segs):
    """Distancia minima (m) de la huella del Go2 a las paredes (< 0 = choque)."""
    return min(_dist_caja(x, y, yaw, segs, x0, x1, hw) for x0, x1, hw in HUELLA)


def _dist_caja(x, y, yaw, segs, x0, x1, hw):
    c, s = math.cos(yaw), math.sin(yaw)
    best = 1e9
    xm, hl = 0.5 * (x0 + x1), 0.5 * (x1 - x0)
    x, y = x + c * xm, y + s * xm
    for a, b in segs:
        # muestrear el segmento cada 1 cm en el marco del cuerpo
        L = np.linalg.norm(b - a)
        n = max(2, int(L / 0.01) + 1)
        t = np.linspace(0, 1, n)
        p = a[None] + t[:, None] * (b - a)[None]
        dx, dy = p[:, 0] - x, p[:, 1] - y
        u, v = c * dx + s * dy, -s * dx + c * dy
        ex = np.maximum(np.abs(u) - hl, 0.0)
        ey = np.maximum(np.abs(v) - hw, 0.0)
        dentro = (np.abs(u) <= hl) & (np.abs(v) <= hw)
        d = np.where(dentro, -np.minimum(hl - np.abs(u), hw - np.abs(v)), np.hypot(ex, ey))
        best = min(best, float(d.min()))
    return best


# ------------------------------------------------------------------------------------------ pathFollower (CMU)
class PathFollower(object):
    """Port de src/base_autonomy/local_planner/src/pathFollower.cpp (commit 43d5f54) con los parametros de
    go2_v2.launch. autonomyMode (L2 / meta de RViz): joySpeed = autonomySpeed / maxSpeed."""

    def __init__(self, max_speed=1.0, autonomy_speed=1.0):
        self.lookAheadDis, self.yawRateGain, self.stopYawRateGain = 0.5, 1.5, 1.5
        self.maxYawRate, self.maxSpeed, self.maxAccel = 60.0, max_speed, 2.0
        self.dirDiffThre, self.omniDirDiffThre, self.noRotSpeed = 0.4, 1.5, 10.0
        self.stopDisThre, self.slowDwnDisThre, self.goalCloseDis = 0.3, 0.4, 0.4
        self.noRotAtGoal = True
        self.joySpeed = min(1.0, autonomy_speed / max_speed)
        self.path = None
        self.rec = None
        self.pid = 0
        self.speed = 0.0
        self.yawrate = 0.0

    def nuevo_path(self, path, veh):
        self.path = np.asarray(path, float)[:, :2]
        self.rec = veh
        self.pid = 0

    def paso(self, veh):
        """veh = (x, y, yaw) del CENTRO (odom - sensorOffsetX). Devuelve (vx, vy, wz)."""
        if self.path is None:
            return None
        x, y, yaw = veh
        xr, yr, yawr = self.rec
        relx = math.cos(yawr) * (x - xr) + math.sin(yawr) * (y - yr)
        rely = -math.sin(yawr) * (x - xr) + math.cos(yawr) * (y - yr)
        P = self.path
        n = len(P)
        endDis = math.hypot(P[-1, 0] - relx, P[-1, 1] - rely)
        while self.pid < n - 1:
            if math.hypot(P[self.pid, 0] - relx, P[self.pid, 1] - rely) < self.lookAheadDis:
                self.pid += 1
            else:
                break
        disx, disy = P[self.pid, 0] - relx, P[self.pid, 1] - rely
        dis = math.hypot(disx, disy)
        pathDir = math.atan2(disy, disx)
        dirDiff = yaw - yawr - pathDir
        for _ in range(2):
            if dirDiff > math.pi:
                dirDiff -= 2 * math.pi
            elif dirDiff < -math.pi:
                dirDiff += 2 * math.pi
        js2 = self.maxSpeed * self.joySpeed
        if abs(self.speed) < 2.0 * self.maxAccel / 100.0:
            self.yawrate = -self.stopYawRateGain * dirDiff
        else:
            self.yawrate = -self.yawRateGain * dirDiff
        lim = math.radians(self.maxYawRate)
        self.yawrate = max(-lim, min(lim, self.yawrate))
        if n <= 1 or (dis < self.stopDisThre and self.noRotAtGoal):
            self.yawrate = 0.0
        if n <= 1:
            js2 = 0.0
        elif endDis / self.slowDwnDisThre < self.joySpeed:
            js2 *= endDis / self.slowDwnDisThre
        if (abs(dirDiff) < self.dirDiffThre or (dis < self.goalCloseDis and abs(dirDiff) < self.omniDirDiffThre)) \
                and dis > self.stopDisThre:
            if self.speed < js2:
                self.speed += self.maxAccel / 100.0
            elif self.speed > js2:
                self.speed -= self.maxAccel / 100.0
        else:
            if self.speed > 0:
                self.speed -= self.maxAccel / 100.0
            elif self.speed < 0:
                self.speed += self.maxAccel / 100.0
        if abs(self.speed) > self.noRotSpeed:
            self.yawrate = 0.0
        if abs(self.speed) <= self.maxAccel / 100.0:
            return 0.0, 0.0, self.yawrate
        return math.cos(dirDiff) * self.speed, -math.sin(dirDiff) * self.speed, self.yawrate


# ------------------------------------------------------------------------------------------ escenario
def correr(nombre, mundo, inicio, meta, ruta=None, T=30.0, velocidad=1.0, semilla=0,
           waypoint_fijo=None, decaimiento=3.0, verbose=False, borradas=None, omni=False, perfil=None, codigos=None,
           dir_esquivar=None, giro_max=None, vx_tope=None, piso_visto=5.0, acc_lin=0.8):
    """18/11: perfil = dict para go2_v2.perfil.Perfil (como el launch: pathFollower a vel_max, guardian con vx_max 0.4 de
    guardian.yaml y perfil_vmax). codigos = [(x, y, cod)] puntos del terreno con codigo (1.3 bajada / 1.4 borde).
    dir_esquivar / giro_max (grados/s): como el launch de ahora (1.2 / 35); None = como antes (0.4 / 60)."""
    """borradas: (x0, y0, x1, y1) zona del MAPA de terreno borrada (go2_metas, 'fantasmas pisados' con el SLAM
    corrido): ahi el mapa no tiene nada aunque haya una pared. La nube de AHORA si la ve."""
    rng = np.random.default_rng(semilla)
    X, Y, YAW = inicio
    vel = np.zeros(3)                       # velocidad real (marco cuerpo)
    cola = []                               # retardo de 60 ms de las ordenes
    orden = np.zeros(3)
    PF = None
    if perfil is not None:
        from go2_v2 import perfil as PFm
        PF = PFm.Perfil(**perfil)
        velocidad = PF.vel_max
    viejos = (PLm.PF_DIR, PLm.PF_GIRO_MAX, PLm.RUMBO_GIRO_MAX)
    if dir_esquivar is not None:
        PLm.PF_DIR = dir_esquivar
    if giro_max is not None:
        PLm.PF_GIRO_MAX = math.radians(giro_max)
        PLm.RUMBO_GIRO_MAX = min(PLm.RUMBO_GIRO_MAX, math.radians(giro_max))
    pf = PathFollower(max_speed=velocidad, autonomy_speed=velocidad)
    # 01/11 OMNI: el segundo pathFollower (dirDiffThre 1.4, /go2/cmd_vel_omni) y el rumbo de go2_planlocal en el guardian
    pf_omni = PathFollower(max_speed=velocidad, autonomy_speed=velocidad)
    pf_omni.dirDiffThre = 1.4
    for f in (pf, pf_omni):
        if giro_max is not None:
            f.maxYawRate = giro_max
    if dir_esquivar is not None:
        pf.dirDiffThre = dir_esquivar
    PLm.configurar_omni(omni, 1.4)
    wz = 1.5 if giro_max is None else math.radians(giro_max)
    vxm = (1.0 if vx_tope is None else vx_tope) if PF is None else 0.4
    vym = (0.6 if vx_tope is None else vx_tope) if PF is None else 0.4
    g = GL.Guardian(vx_max=vxm, vy_max=vym, wz_max=wz,
                    perfil_vmax=0.0 if PF is None else PF.vel_max, vigencia=0.25, periodo=0.02, odom_max=0.6,
                    terreno_max=1.5, lidar_max=0.5, giro_max=6.0, salto_vel=2.5, salto_giro=4.0,
                    vueltas_rad=4.0, vueltas_s=8.0, sensor_x=SENSOR_X, coherencia_m=0.0,
                    suavizado=dict(acc_lin=acc_lin, dec_lin=1.5, acc_lat=0.6, dec_lat=1.2, acc_giro=2.0,
                                   dec_giro=3.0, tau_giro=0.15),
                    llegada=dict(frenar_desde=1.5, d_llegada=0.4, v_lejos=0.5, v_llegada=0.25, giro_llegada=0.5),
                    freno=dict(largo=0.70, ancho=0.36, margen=0.12, margen_v=0.6),   # guardian.yaml
                    omni=dict(k=1.5, giro_max=min(1.0, wz), vigencia=0.35) if omni else None)
    pl = PlanLocal(holgura_min=0.05, sensor_x=SENSOR_X)
    escaneos = []                           # [(t, pts)]
    terreno = np.zeros((0, 4))
    llego = False
    way = None
    meta = np.array(meta, float)
    hist = []
    choque = None
    hmin = 1e9
    paso_meta = 0.0
    eventos = []
    topes = []          # 18/11: [(t, tope, motivo)] del perfil
    vmax_real = 0.0
    t_llego = None
    for it in range(int(T / DT)):
        t = it * DT
        l1x, l1y = X + SENSOR_X * math.cos(YAW), Y + SENSOR_X * math.sin(YAW)
        # ---------------- sensores / terreno (10 Hz)
        if it % 10 == 0:
            v = ver(mundo.puntos(t), l1x, l1y, YAW, rng)
            escaneos.append((t, v))
            escaneos = [e for e in escaneos if t - e[0] <= decaimiento]
            allp = np.vstack([e[1] for e in escaneos[::-1]])           # lo mas nuevo primero
            vox = np.floor(allp / 0.05).astype(np.int64) + 2000
            clave = (vox[:, 0] * 4096 + vox[:, 1]) * 4096 + vox[:, 2]
            _, u = np.unique(clave, return_index=True)
            p = allp[u]
            terreno = np.c_[p[:, :3], np.clip(p[:, 2], 0, None)]       # piso plano: altura = z
            if PF is not None and piso_visto > 0:
                # 18/11: el perfil exige que el terreno haya VISTO el piso adelante: piso (altura 0) hasta piso_visto m del L1
                gx, gy = np.meshgrid(np.arange(-piso_visto, piso_visto, 0.15), np.arange(-piso_visto, piso_visto, 0.15))
                gx, gy = gx.ravel() + l1x, gy.ravel() + l1y
                kk = np.hypot(gx - l1x, gy - l1y) <= piso_visto
                terreno = np.vstack([terreno, np.c_[gx[kk], gy[kk], np.zeros(kk.sum()), np.zeros(kk.sum())]])
            if codigos:
                cc = np.array([(cx_, cy_, 0.0, cod) for cx_, cy_, cod in codigos], float)
                rel = np.hypot(cc[:, 0] - l1x, cc[:, 1] - l1y)
                terreno = np.vstack([terreno, cc[rel <= 4.0]])          # el L1 ve el canto a unos metros
            if borradas is not None:
                bx0, by0, bx1, by1 = borradas
                fuera = ~((terreno[:, 0] > bx0) & (terreno[:, 0] < bx1) & (terreno[:, 1] > by0) & (terreno[:, 1] < by1))
                terreno = terreno[fuera]
            g.terreno(t)
            g.lidar(t)
            # freno del guardian: obstaculos > 0.25 a menos de 1.2 m, marco del centro del cuerpo
            vc = ver(mundo.puntos(t), l1x, l1y, YAW, rng, ciego=0.06)    # nube del L1 en el cuerpo: sin zona ciega
            fuente = np.vstack([terreno, np.c_[vc, vc[:, 2]]])          # mapa + la nube de ahora (guardian)
            dx, dy = fuente[:, 0] - X, fuente[:, 1] - Y
            k = (fuente[:, 3] > 0.25) & (fuente[:, 3] < 1.49) & (dx * dx + dy * dy < g.radio_freno() ** 2)
            c, s = math.cos(YAW), math.sin(YAW)
            g.obstaculos(t, np.c_[c * dx[k] + s * dy[k], -s * dx[k] + c * dy[k]])
            g.pose(t, l1x, l1y, YAW)
        # ---------------- metas (5 Hz): way_point directo o 1.2 m adelante en la ruta; llegada 0.5 m de frente
        if it % 20 == 0:
            d = math.hypot(meta[0] - X, meta[1] - Y)
            if not llego:
                ang = math.atan2(meta[1] - Y, meta[0] - X) - YAW
                de_frente = abs(math.atan2(math.sin(ang), math.cos(ang))) <= math.radians(35)
                if d < 0.5 or (d < 0.7 and not de_frente):
                    llego = True
                    way = (X, Y)
                    eventos.append("%.1fs llego (a %.2f m)" % (t, d))
                elif waypoint_fijo is not None:
                    way = tuple(waypoint_fijo)
                elif ruta is not None:
                    way = _adelante(np.asarray(ruta, float), (X, Y), 1.2)
                else:
                    way = tuple(meta)
            g.meta(t, d, llego)
        # ---------------- planificador local (10 Hz)
        if it % 10 == 5 and way is not None:
            obs_t0 = terreno
            obs = obstaculos_de_terreno(obs_t0, X, Y)
            r = pl.calcular(l1x, l1y, YAW, obs, way[0], way[1], None if ruta is None else np.asarray(ruta),
                            v0=float(vel[0]), w0=float(vel[2]), vmax=velocidad)
            g.set_holgura(r["holgura"])
            if PF is not None:
                cpx, cpy = X, Y
                if r["valido"]:
                    vt, vmot = PFm.del_plan(PF, t, r, obs, obs_t0, None if ruta is None else np.asarray(ruta, float),
                                            way, cpx, cpy, YAW, PLm.R_CIRCULO + 0.05, PLm.CIRC_X[0] + PLm.R_CIRCULO,
                                            PLm.LARGO_MAX)
                else:
                    PF.reiniciar()
                    vt, vmot = float("nan"), "sin_camino"
                g.set_v_tope(t, vt)
                topes.append((t, vt, vmot))
            if omni:
                g.rumbo(t, r["rumbo"] if r["valido"] and "rumbo" in r else float("nan"))
            # como el nodo: el camino elegido o un camino de UN punto (= parar)
            pf.nuevo_path(r["camino"] if r["valido"] else np.zeros((1, 3)), (X, Y, YAW))
            pf_omni.nuevo_path(r["camino"] if r["valido"] else np.zeros((1, 3)), (X, Y, YAW))
        # ---------------- pathFollower (100 Hz) -> guardian
        cmd = pf.paso((X, Y, YAW))
        if cmd is not None:
            g.orden(t, cmd[0], cmd[1], cmd[2], edad_odom=0.0)
        if omni:
            co = pf_omni.paso((X, Y, YAW))
            if co is not None:
                g.orden_omni(t, co[0], co[1], co[2])
        if it % 2 == 0:
            for api, par in g.paso(t):
                if api == GL.API_MOVE:
                    orden = np.array([par["x"], par["y"], par["z"]])
                elif api == GL.API_STOPMOVE:
                    orden = np.zeros(3)
            for a in g.avisos:
                eventos.append("%.1fs %s" % (t, a[:110]))
            g.avisos = []
        # ---------------- perro: retardo 60 ms + primer orden 0.15 s
        cola.append(orden.copy())
        o = cola.pop(0) if len(cola) > 6 else np.zeros(3)
        vel += (o - vel) * (DT / 0.15)
        c, s = math.cos(YAW), math.sin(YAW)
        X += (c * vel[0] - s * vel[1]) * DT
        Y += (s * vel[0] + c * vel[1]) * DT
        YAW += vel[2] * DT
        # ---------------- medir
        vmax_real = max(vmax_real, float(np.hypot(vel[0], vel[1])))
        if llego and t_llego is None:
            t_llego = t
        if it % 5 == 0:
            dmin = dist_cuerpo_pared(X, Y, YAW, mundo.segmentos(t))
            hmin = min(hmin, dmin)
            if dmin < 0 and choque is None:
                choque = (round(t, 2), round(dmin, 3))
            hist.append((t, X, Y, YAW))
            # cuanto se paso de la meta en la direccion inicio -> meta
            u = meta - np.array(inicio[:2])
            if np.linalg.norm(u) > 1e-6:
                u = u / np.linalg.norm(u)
                paso_meta = max(paso_meta, float(np.dot(np.array([X, Y]) - meta, u)))
    PLm.configurar_omni(False)
    PLm.PF_DIR, PLm.PF_GIRO_MAX, PLm.RUMBO_GIRO_MAX = viejos
    dfin = math.hypot(meta[0] - X, meta[1] - Y)
    quieto = np.linalg.norm(vel[:2]) < 0.05
    return dict(nombre=nombre, choque=choque, holgura_min=round(hmin, 3),
                dist_final=round(dfin, 2), se_paso=round(paso_meta, 2), quieto=bool(quieto), llego=llego,
                final=(round(X, 2), round(Y, 2), round(math.degrees(YAW))), eventos=eventos, hist=hist,
                topes=topes, vmax_real=round(vmax_real, 3), t_llego=t_llego)


def _adelante(ruta, pos, d):
    """Punto 'd' m adelante sobre la ruta desde el punto mas cercano a pos."""
    p = np.asarray(pos)
    seg = ruta[1:] - ruta[:-1]
    best, bi, bt = 1e9, 0, 0.0
    for i, s in enumerate(seg):
        L2 = float(s @ s) + 1e-12
        t = float(np.clip((p - ruta[i]) @ s / L2, 0, 1))
        q = ruta[i] + t * s
        dd = float(np.linalg.norm(p - q))
        if dd < best:
            best, bi, bt = dd, i, t
    q = ruta[bi] + bt * seg[bi]
    resto = d
    i = bi
    while i < len(seg):
        a = q if i == bi else ruta[i]
        L = float(np.linalg.norm(ruta[i + 1] - a))
        if L >= resto:
            return tuple(a + (ruta[i + 1] - a) * (resto / max(L, 1e-9)))
        resto -= L
        i += 1
    return tuple(ruta[-1])


# ------------------------------------------------------------------------------------------ escenarios
def caja(x0, y0, x1, y1):
    return [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]


def puerta(x, ancho, yc=0.0, y0=-3.0, y1=3.0):
    return [((x, y0), (x, yc - ancho / 2)), ((x, yc + ancho / 2), (x, y1))]


CUARTO = caja(-3, -3, 6, 3)

E = {
    "1 meta en abierto (3 m)": dict(mundo=Mundo(CUARTO), inicio=(0, 0, 0), meta=(3, 0)),
    "2 meta 0.4 m antes de una pared": dict(mundo=Mundo(CUARTO + [((3.0, -3), (3.0, 3))]), inicio=(0, 0, 0),
                                            meta=(2.6, 0)),
    "3 meta DETRAS de una pared (mapa corrido)": dict(mundo=Mundo(CUARTO + [((2.0, -3), (2.0, 3))]),
                                                      inicio=(0, 0, 0), meta=(3.0, 0), waypoint_fijo=(3.0, 0)),
    "4 puerta 60 cm": dict(mundo=Mundo(CUARTO + puerta(2.0, 0.60)), inicio=(0, 0, 0), meta=(4, 0),
                           ruta=[(0, 0), (4, 0)]),
    "5 puerta 50 cm corrida 40 cm (ruta A*)": dict(mundo=Mundo(CUARTO + puerta(2.0, 0.50, yc=0.4)),
                                                   inicio=(0, 0, 0), meta=(4, 0.4),
                                                   ruta=[(0, 0), (1.2, 0.4), (4, 0.4)]),
    "6 pasillo 55 cm x 3 m": dict(mundo=Mundo(CUARTO + [((1, 0.275), (4, 0.275)), ((1, -0.275), (4, -0.275))]),
                                  inicio=(0, 0, 0), meta=(5, 0), ruta=[(0, 0), (5, 0)]),
    "7 meta atras (abierto)": dict(mundo=Mundo(CUARTO), inicio=(0, 0, 0), meta=(-2, 0)),
    "8 meta atras en pasillo 50 cm (no puede girar)": dict(
        mundo=Mundo(CUARTO + [((-2.5, 0.25), (3, 0.25)), ((-2.5, -0.25), (3, -0.25))]),
        inicio=(0, 0, 0), meta=(-2, 0), T=15),
    "9 aparece una caja delante (persona)": dict(mundo=Mundo(CUARTO, cajas=[(1.0, (2.0, 0.0, 0.4))]),
                                                 inicio=(0, 0, 0), meta=(4, 0)),
    "10 pasillo en L 65 cm": dict(
        mundo=Mundo(CUARTO + [((-1, 0.325), (2.675, 0.325)), ((-1, -0.325), (3.325, -0.325)),
                              ((2.675, 0.325), (2.675, 2.5)), ((3.325, -0.325), (3.325, 2.5))]),
        inicio=(0, 0, 0), meta=(3.0, 2.2), ruta=[(0, 0), (3.0, 0), (3.0, 2.2)]),
    "12 pasillo en L 75 cm": dict(
        mundo=Mundo(CUARTO + [((-1, 0.375), (2.625, 0.375)), ((-1, -0.375), (3.375, -0.375)),
                              ((2.625, 0.375), (2.625, 2.5)), ((3.375, -0.375), (3.375, 2.5))]),
        inicio=(0, 0, 0), meta=(3.0, 2.2), ruta=[(0, 0), (3.0, 0), (3.0, 2.2)]),
    "11 pared real BORRADA del mapa (pisadas, SLAM corrido)": dict(
        mundo=Mundo(CUARTO + [((2.0, -3), (2.0, 3))]), inicio=(0, 0, 0), meta=(3.0, 0), borradas=(1.8, -3, 2.2, 3)),
}


# que tiene que pasar en cada uno: 'llega' (a menos de 0.6 m de la meta, quieto) o 'para' (quieto, sin chocar)
ESPERADO = {"1": "llega", "2": "llega", "3": "para", "4": "llega", "5": "llega", "6": "llega", "7": "llega",
            "8": "para", "9": "llega", "10": "para", "11": "para", "12": "llega"}

if __name__ == "__main__":
    solo = [a for a in sys.argv[1:] if not a.startswith("-")] or None
    con_omni = "--omni" in sys.argv
    fallas = 0
    for nombre, kw in E.items():
        num = nombre.split()[0]
        if solo and num not in solo:
            continue
        t0 = time.time()
        kw2 = dict(kw)
        T = kw2.pop("T", 30.0)
        r = correr(nombre, T=T, omni=con_omni, **kw2)
        llega = r["dist_final"] < 0.6 and r["quieto"]
        ok = r["choque"] is None and r["quieto"] and (llega if ESPERADO[num] == "llega" else True)
        fallas += not ok
        print("%s %-52s holgura min %5.3f m  a %4.2f m de la meta  %s  (%.0f s)"
              % ("ok " if ok else "MAL", nombre, r["holgura_min"], r["dist_final"],
                 "CHOCO %s" % (r["choque"],) if r["choque"] else ("llego" if llega else "quieto"), time.time() - t0))
        if not ok:
            for e in r["eventos"][:10]:
                print("       ", e)
    print(("OK planlocal en lazo cerrado" + (" (omni)" if con_omni else "")) if not fallas else "FALLAN %d" % fallas)
    sys.exit(1 if fallas else 0)
