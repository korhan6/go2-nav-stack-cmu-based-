"""SESIONES del mapa HD (31/10): go2_mapa guarda cada nube registrada del SLAM (/registered_scan) en el marco del cuerpo
junto con la pose del SLAM de ESE instante. Con eso, 'go2v2 mapa-hd' rehace el mapa desde lo crudo: cierra lazos, corrige
la deriva, saca reflejos y gente que paso, y lo deja nitido (mapa_hd.py).

  ~/.go2_v2/sesiones/AAAAMMDD_HHMMSS/
      info.json            cuando empezo, marco, motivo (lanzar, borrar_mapa, slam-reset...)
      trozo_00000.npz      ~10 s: t, pos (K,3), quat (K,4 xyzw), sano (K), n (K) y los puntos de las K nubes seguidos:
                           xyz (P,3) int16 en mm en el marco del cuerpo (+-32 m) e inten (P) uint8
      hd/                  lo que deja 'go2v2 mapa-hd' (el .pcd, las imagenes, el visor 3D)

Una nube del L1 (~1000 puntos) son ~7 kB: 15 por segundo ~ 6 MB por minuto sin comprimir (~3-4 MB comprimido). Tope de
disco ('max_gb', 4 GB): se borran los trozos de las sesiones mas viejas (lo hecho en hd/ queda).
Sin ROS: lo usan go2_mapa (grabar) y mapa_hd.py (leer). Probado en pruebas/prueba_mapa_hd.py.
"""
import datetime
import glob
import json
import os
import shutil
import threading

import numpy as np

MM_MAX = 32.0       # m: lo que entra en int16 en mm


def quat_a_R(q):
    """(N, 4) x y z w -> (N, 3, 3)."""
    q = np.asarray(q, np.float64).reshape(-1, 4)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def tam_carpeta(c):
    t = 0
    for r, _, fs in os.walk(c):
        for f in fs:
            try:
                t += os.path.getsize(os.path.join(r, f))
            except OSError:
                pass
    return t


class GrabadorSesion(object):
    """Junta nubes (en el marco del mapa, como llegan de /registered_scan) + la pose del SLAM y las guarda en el marco del
    cuerpo, de a trozos de 'cada_s' segundos (en otro hilo: no frena al nodo)."""

    def __init__(self, raiz, max_gb=4.0, cada_s=10.0, log=None, motivo="lanzar", extra=None):
        self.raiz = os.path.expanduser(raiz)
        self.max_bytes = float(max_gb) * 1e9
        self.cada_s = float(cada_s)
        self.log = log or (lambda s: None)
        self.extra = dict(extra or {})
        self.carpeta = None
        self.hilo = None
        self.lock = threading.Lock()
        self.n_nubes = 0
        self.n_trozos = 0
        self._vaciar()
        self.nueva(motivo)

    def _vaciar(self):
        self.b_t, self.b_pos, self.b_q, self.b_sano, self.b_n, self.b_xyz, self.b_i = [], [], [], [], [], [], []
        self.t_trozo = None

    def nueva(self, motivo):
        """Cierra la sesion actual (si tiene algo) y empieza otra (borrar mapa, SLAM reiniciado...)."""
        self.cerrar()
        if self.carpeta and self.n_nubes < 30:
            shutil.rmtree(self.carpeta, ignore_errors=True)      # sesiones vacias (relanzar enseguida)
        os.makedirs(self.raiz, exist_ok=True)
        base = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        c, k = os.path.join(self.raiz, base), 1
        while os.path.exists(c):
            k += 1
            c = os.path.join(self.raiz, "%s_%d" % (base, k))
        os.makedirs(c)
        self.carpeta = c
        self.n_nubes = 0
        self.n_trozos = 0
        self.marco = None
        info = {"version": 1, "inicio": datetime.datetime.now().isoformat(timespec="seconds"), "motivo": motivo}
        info.update(self.extra)
        with open(os.path.join(c, "info.json"), "w") as f:
            json.dump(info, f, indent=1)
        self.log("sesion para el mapa HD: %s (%s)" % (c, motivo))
        self._tope()
        return c

    def agregar(self, t, pos, quat, xyz_mapa, inten=None, sano=True, marco=None):
        """Una nube de /registered_scan (marco del mapa) con la pose del SLAM del mismo instante."""
        xyz_mapa = np.asarray(xyz_mapa, np.float32).reshape(-1, 3)
        R = quat_a_R(quat)[0]
        cuerpo = (xyz_mapa.astype(np.float64) - np.asarray(pos, np.float64)[None, :]) @ R     # R^T (p - t)
        ok = np.all(np.isfinite(cuerpo), axis=1) & (np.abs(cuerpo).max(axis=1) < MM_MAX)
        mm = np.round(cuerpo[ok] * 1000.0).astype(np.int16)
        if inten is None:
            ii = np.zeros(len(mm), np.uint8)
        else:
            ii = np.clip(np.asarray(inten, np.float32)[ok], 0, 255).astype(np.uint8)
        if isinstance(marco, str) and marco and self.marco is None:
            self.marco = marco
        self.b_t.append(float(t))
        self.b_pos.append(np.asarray(pos, np.float64))
        self.b_q.append(np.asarray(quat, np.float64).reshape(4))
        self.b_sano.append(bool(sano))
        self.b_n.append(len(mm))
        self.b_xyz.append(mm)
        self.b_i.append(ii)
        self.n_nubes += 1
        if self.t_trozo is None:
            self.t_trozo = float(t)
        if float(t) - self.t_trozo >= self.cada_s or float(t) < self.t_trozo:
            self.guardar(esperar=False)

    def guardar(self, esperar=True):
        if not self.b_t:
            return
        d = dict(t=np.array(self.b_t), pos=np.array(self.b_pos), quat=np.array(self.b_q), sano=np.array(self.b_sano),
                 n=np.array(self.b_n, np.int32), xyz=np.concatenate(self.b_xyz) if self.b_xyz else np.zeros((0, 3), np.int16),
                 inten=np.concatenate(self.b_i) if self.b_i else np.zeros(0, np.uint8))
        ruta = os.path.join(self.carpeta, "trozo_%05d.npz" % self.n_trozos)
        self.n_trozos += 1
        primero = self.n_trozos == 1
        self._vaciar()
        marco = self.marco
        if self.hilo is not None:
            self.hilo.join()

        def escribir():
            try:
                tmp = ruta + ".tmp.npz"
                np.savez_compressed(tmp, **d)
                os.replace(tmp, ruta)
                if marco and primero:
                    p = os.path.join(os.path.dirname(ruta), "info.json")
                    with open(p) as f:
                        info = json.load(f)
                    info["marco"] = marco
                    with open(p, "w") as f:
                        json.dump(info, f, indent=1)
            except Exception as e:      # noqa: BLE001  (grabar nunca tiene que tirar abajo el nodo)
                self.log("no pude guardar %s: %s" % (ruta, e))
        if esperar:
            escribir()
            self.hilo = None
        else:
            self.hilo = threading.Thread(target=escribir, daemon=True)
            self.hilo.start()
        if self.n_trozos % 30 == 0:
            self._tope()

    def cerrar(self):
        self.guardar(esperar=True)
        if self.hilo is not None:
            self.hilo.join()
            self.hilo = None

    def _tope(self):
        """Si las sesiones pasan de max_bytes: borra los trozos de las mas viejas (no la actual; hd/ queda)."""
        try:
            ses = sorted(d for d in glob.glob(os.path.join(self.raiz, "*")) if os.path.isdir(d))
            tam = {d: tam_carpeta(d) for d in ses}
            total = sum(tam.values())
            for d in ses:
                if total <= self.max_bytes:
                    break
                if d == self.carpeta:
                    continue
                for f in glob.glob(os.path.join(d, "trozo_*.npz")):
                    try:
                        total -= os.path.getsize(f)
                        os.remove(f)
                    except OSError:
                        pass
                self.log("disco: borre lo crudo de la sesion vieja %s (tope %.1f GB)" % (d, self.max_bytes / 1e9))
        except OSError:
            pass


class Emparejador(object):
    """Junta cada nube con la pose del SLAM de su mismo instante (llegan por topicos distintos, en cualquier orden).
    Misma marca de tiempo (FAST-LIO las publica juntas) o, si no hay, interpola entre las dos poses de alrededor."""

    def __init__(self, max_pend=8, tol=0.002):
        self.poses = []         # (t, pos, quat), en orden
        self.pend = []          # (t, datos)
        self.max_pend = max_pend
        self.tol = tol

    def pose(self, t, pos, quat):
        if self.poses and t < self.poses[-1][0] - 1.0:
            self.poses = []      # el SLAM arranco de nuevo (o el bag volvio a empezar)
        self.poses.append((float(t), np.asarray(pos, np.float64), np.asarray(quat, np.float64)))
        if len(self.poses) > 60:
            self.poses = self.poses[-60:]
        return self.resolver()

    def nube(self, t, datos):
        self.pend.append((float(t), datos))
        if len(self.pend) > self.max_pend:
            self.pend = self.pend[-self.max_pend:]
        return self.resolver()

    def _buscar(self, t):
        P = self.poses
        if not P:
            return None, False
        ts = np.array([p[0] for p in P])
        i = int(np.argmin(np.abs(ts - t)))
        if abs(ts[i] - t) <= self.tol:
            return (P[i][1], P[i][2]), True
        if t > ts[-1]:
            return None, False                  # todavia no llego la pose
        j = int(np.searchsorted(ts, t))
        if j == 0 or ts[j] - ts[j - 1] > 0.25:
            return None, True                   # no hay con que: se descarta
        a = (t - ts[j - 1]) / (ts[j] - ts[j - 1])
        p = (1 - a) * P[j - 1][1] + a * P[j][1]
        q0, q1 = P[j - 1][2], P[j][2]
        if np.dot(q0, q1) < 0:
            q1 = -q1
        q = (1 - a) * q0 + a * q1
        return (p, q / np.linalg.norm(q)), True

    def resolver(self):
        listos, quedan = [], []
        for t, datos in self.pend:
            pq, fin = self._buscar(t)
            if pq is not None:
                listos.append((t, pq[0], pq[1], datos))
            elif not fin and self.poses and self.poses[-1][0] - t < 0.5:
                quedan.append((t, datos))
        self.pend = quedan
        return listos


def listar_trozos(carpeta):
    return sorted(glob.glob(os.path.join(carpeta, "trozo_*.npz")))


def leer_sesion(carpeta, log=None):
    """Toda la sesion: dict con t (S,), pos (S,3), R (S,3,3), quat, sano (S,), ini (S+1,) (los puntos de la nube s son
    xyz[ini[s]:ini[s+1]]), xyz (P,3) int16 en mm en el marco del cuerpo (nube(S, s) -> metros), inten (P,) uint8, info."""
    fs = listar_trozos(carpeta)
    if not fs:
        raise IOError("no hay trozo_*.npz en %s (se grabo la sesion? los trozos viejos se borran por el tope de disco)"
                      % carpeta)
    T, POS, Q, SANO, N, XYZ, INT = [], [], [], [], [], [], []
    for f in fs:
        try:
            d = np.load(f)
            T.append(d["t"])
            POS.append(d["pos"])
            Q.append(d["quat"])
            SANO.append(d["sano"])
            N.append(d["n"])
            XYZ.append(d["xyz"])
            INT.append(d["inten"])
        except (OSError, ValueError, KeyError) as e:
            if log:
                log("trozo roto %s: %s (lo salto)" % (os.path.basename(f), e))
    t = np.concatenate(T)
    n = np.concatenate(N).astype(np.int64)
    ini = np.zeros(len(n) + 1, np.int64)
    ini[1:] = np.cumsum(n)
    info = {}
    try:
        with open(os.path.join(carpeta, "info.json")) as f:
            info = json.load(f)
    except (OSError, ValueError):
        pass
    q = np.concatenate(Q)
    return dict(t=t, pos=np.concatenate(POS), quat=q, R=quat_a_R(q), sano=np.concatenate(SANO).astype(bool), ini=ini,
                xyz=np.concatenate(XYZ), inten=np.concatenate(INT), info=info, carpeta=carpeta)


def nube(S, s):
    """Puntos de la nube s (marco del cuerpo, metros, float64)."""
    return S["xyz"][S["ini"][s]:S["ini"][s + 1]].astype(np.float64) * 0.001
