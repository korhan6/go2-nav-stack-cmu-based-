"""19/11 go2_brazo: vision de la webcam del myCobot (sin ROS).

- Detector: YOLO (proceso aparte en /opt/yolo, ver brazo_yolo.py) o, si no esta, OpenCV (HOG de personas y caras).
- Seguidor3D: sigue UN objetivo en 3D (marco del brazo), no en pixeles: como la camara se mueve con el brazo, en la
  imagen todo salta; en 3D el objetivo se mueve suave. Asocia por angulo + apariencia (histograma de color del
  torso), predice con velocidad constante y aguanta tapadas / cuadros sin deteccion.
- verificar_bajada: paralaje con dos fotos desde posiciones CONOCIDAS (cinematica del brazo) -> puntos 3D del piso
  al otro lado del borde: si estan mas abajo que el piso, la bajada es real; si siguen en el piso, el lidar se
  equivoco (reflejo, piso oscuro); si no hay textura, no se puede saber (y lo dice).
"""
import json
import math
import os
import struct
import subprocess
import threading
import time

import numpy as np

try:
    import cv2
except ImportError:  # las pruebas sin OpenCV no usan nada de esto
    cv2 = None

# COCO -> espanol (lo que muestra y publica). Lo que no esta, va en ingles
NOMBRES = {"person": "persona", "bicycle": "bicicleta", "car": "carro", "motorcycle": "moto", "dog": "perro",
           "cat": "gato", "chair": "silla", "couch": "sofa", "bed": "cama", "dining table": "mesa",
           "potted plant": "planta", "tv": "televisor", "laptop": "portatil", "bottle": "botella", "cup": "taza",
           "backpack": "morral", "handbag": "bolso", "suitcase": "maleta", "sports ball": "pelota",
           "cell phone": "celular", "book": "libro", "clock": "reloj", "vase": "florero", "remote": "control",
           "keyboard": "teclado", "mouse": "mouse", "toilet": "inodoro", "sink": "lavamanos",
           "refrigerator": "nevera", "oven": "horno", "microwave": "microondas", "umbrella": "sombrilla",
           "teddy bear": "peluche", "scissors": "tijeras", "bench": "banca", "cara": "cara"}
# tamano tipico (m) para estimar la distancia con una sola camara: (alto, ancho)
TAMANOS = {"persona": (1.65, 0.45), "cara": (0.22, 0.16), "silla": (0.9, 0.5), "perro": (0.5, 0.6),
           "gato": (0.3, 0.4), "botella": (0.25, 0.08), "taza": (0.1, 0.09), "pelota": (0.22, 0.22),
           "mesa": (0.75, 1.2), "sofa": (0.85, 1.8), "planta": (0.6, 0.4), "morral": (0.45, 0.32),
           "celular": (0.15, 0.08), "libro": (0.24, 0.17), "portatil": (0.24, 0.34), "televisor": (0.6, 1.0)}


def nombre_es(c):
    return NOMBRES.get(c, c)


class Det(object):
    __slots__ = ("clase", "conf", "x1", "y1", "x2", "y2")

    def __init__(self, clase, conf, x1, y1, x2, y2):
        self.clase, self.conf = clase, float(conf)
        self.x1, self.y1, self.x2, self.y2 = float(x1), float(y1), float(x2), float(y2)

    @property
    def centro(self):
        return 0.5 * (self.x1 + self.x2), 0.5 * (self.y1 + self.y2)

    @property
    def w(self):
        return self.x2 - self.x1

    @property
    def h(self):
        return self.y2 - self.y1

    def lista(self):
        return [self.clase, round(self.conf, 2), int(self.x1), int(self.y1), int(self.x2), int(self.y2)]


# ------------------------------------------------------------------------------------------------ detectores
class DetectorYolo(object):
    """YOLO en un proceso aparte (asincrono): detectar(img) manda la imagen si el proceso esta libre y devuelve la
    ULTIMA respuesta (con el tiempo de la imagen que la origino)."""

    def __init__(self, python="/opt/yolo/bin/python", modelo="/opt/yolo/yolo11n.pt", conf=0.35, script=None,
                 log=print):
        self.log = log
        script = script or os.path.join(os.path.dirname(os.path.abspath(__file__)), "brazo_yolo.py")
        self.p = subprocess.Popen([python, script, modelo, str(conf)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        linea = self.p.stdout.readline()
        info = json.loads(linea.decode() or "{}")
        if not info.get("listo"):
            raise RuntimeError("YOLO no arranco")
        self.nombre = "YOLO %s (%s)" % (info.get("modelo"), info.get("dispositivo"))
        self.lock = threading.Lock()
        self.ocupado = False
        self.ult = (None, [], 0.0)          # (t de la imagen, dets, ms)
        self.n = 0

    def _ida(self, t, jpg):
        try:
            self.p.stdin.write(struct.pack(">I", len(jpg)) + jpg)
            r = json.loads(self.p.stdout.readline().decode())
            dets = [Det(nombre_es(d[0]), *d[1:]) for d in r.get("dets", [])]
            with self.lock:
                self.ult = (t, dets, r.get("ms", 0.0))
                self.n += 1
        except Exception as e:  # noqa: BLE001
            self.log("YOLO: %s" % e)
        finally:
            self.ocupado = False

    def detectar(self, t, img):
        if not self.ocupado and self.p.poll() is None:
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                self.ocupado = True
                threading.Thread(target=self._ida, args=(t, buf.tobytes()), daemon=True).start()
        with self.lock:
            return self.ult

    def cerrar(self):
        try:
            self.p.kill()
        except Exception:  # noqa: BLE001
            pass


class DetectorOpenCV(object):
    """Sin YOLO: personas con el HOG de OpenCV (de cuerpo entero, 2-6 m) y caras de frente (Haar). Sincrono y mas
    pobre: solo 'persona' y 'cara'."""

    def __init__(self, log=print):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.caras = None
        for d in [os.path.expanduser("~/.go2_v2/"), getattr(getattr(cv2, "data", None), "haarcascades", None),
                  "/usr/share/opencv4/haarcascades/", "/usr/share/opencv/haarcascades/"]:
            if d and os.path.exists(os.path.join(d, "haarcascade_frontalface_default.xml")):
                self.caras = cv2.CascadeClassifier(os.path.join(d, "haarcascade_frontalface_default.xml"))
                break
        self.nombre = "OpenCV (HOG personas%s)" % (" + caras" if self.caras is not None else "")
        if self.caras is None:
            log("SIN DETECTOR DE CARAS: de cerca (< 2 m) no ve personas. Bajalo una vez (en el PC, no en docker): curl -L "
                "-o ~/.go2_v2/haarcascade_frontalface_default.xml https://raw.githubusercontent.com/opencv/opencv/4.x/"
                "data/haarcascades/haarcascade_frontalface_default.xml")
        self.ult = (None, [], 0.0)

    def detectar(self, t, img):
        t0 = time.perf_counter()
        esc = 480.0 / max(img.shape[0], 1)
        peq = cv2.resize(img, None, fx=esc, fy=esc) if abs(esc - 1.0) > 0.05 else img
        dets = []
        rects, pesos = self.hog.detectMultiScale(peq, winStride=(8, 8), padding=(8, 8), scale=1.06)
        for (x, y, w, h), p in zip(rects, np.ravel(pesos) if len(rects) else []):
            if p > 0.3:
                dets.append(Det("persona", min(0.99, 0.4 + 0.3 * float(p)), x / esc, y / esc, (x + w) / esc,
                                (y + h) / esc))
        if self.caras is not None:
            gris = cv2.cvtColor(peq, cv2.COLOR_BGR2GRAY)
            for (x, y, w, h) in self.caras.detectMultiScale(gris, 1.15, 5, minSize=(30, 30)):
                dets.append(Det("cara", 0.6, x / esc, y / esc, (x + w) / esc, (y + h) / esc))
        self.ult = (t, dets, (time.perf_counter() - t0) * 1000.0)
        return self.ult

    def cerrar(self):
        pass


def crear_detector(preferir="yolo", python="/opt/yolo/bin/python", modelo="/opt/yolo/yolo11n.pt", conf=0.35,
                   log=print):
    if preferir == "yolo" and os.path.exists(python) and os.path.exists(modelo):
        try:
            return DetectorYolo(python, modelo, conf, log=log)
        except Exception as e:  # noqa: BLE001
            log("YOLO no anduvo (%s): uso OpenCV" % e)
    elif preferir == "yolo":
        log("no hay YOLO en %s (falta 'go2v2 instalar' con el Dockerfile nuevo): uso OpenCV (solo personas)" % python)
    return DetectorOpenCV(log=log)


# ------------------------------------------------------------------------------------------------ seguidor
def distancia_estimada(det, fx, fy):
    """Distancia (m) por el tamano tipico de la clase. Las personas cortadas por el borde de la imagen (de cerca)
    se miden por el ancho."""
    alto, ancho = TAMANOS.get(det.clase, (0.5, 0.5))
    d_h = fy * alto / max(det.h, 1.0)
    d_w = fx * ancho / max(det.w, 1.0)
    if det.clase == "persona":
        d = d_w if det.h / max(det.w, 1.0) < 1.8 else min(d_h, 1.4 * d_w)   # cuerpo entero alto: por el alto
    else:
        d = math.sqrt(d_h * d_w)
    return float(np.clip(d, 0.35, 8.0))


def firma(img, det):
    """Histograma HS del torso (el medio del recuadro): para no cambiarse de persona."""
    if cv2 is None or img is None:
        return None
    h, w = img.shape[:2]
    x1 = int(np.clip(det.x1 + 0.2 * det.w, 0, w - 1))
    x2 = int(np.clip(det.x2 - 0.2 * det.w, x1 + 1, w))
    y1 = int(np.clip(det.y1 + 0.2 * det.h, 0, h - 1))
    y2 = int(np.clip(det.y1 + 0.6 * det.h, y1 + 1, h))
    roi = img[y1:y2, x1:x2]
    if roi.size < 30:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 1.0, 0.0, cv2.NORM_L1)
    return hist


def parecido(a, b):
    if a is None or b is None or cv2 is None:
        return 0.5
    return float(1.0 - cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


def compatible(buscada, clase):
    """19/11: siguiendo 'persona', una CARA tambien cuenta (de cerca el HOG de cuerpo entero no ve a nadie)."""
    return buscada in (None, "*") or clase == buscada or (buscada == "persona" and clase == "cara")


class Seguidor3D(object):
    """Un objetivo. actualizar(t, dets, T_cam, cam, img) con las detecciones de una imagen tomada con la camara en
    T_cam (marco del brazo). Estado: p (3D), v (m/s), visto (t de la ultima deteccion asociada)."""

    def __init__(self, clase="persona", ang_max_deg=14.0, a=0.6, b=0.25, v_max=3.0):
        self.clase = clase
        self.ang_max = math.radians(ang_max_deg)
        self.a, self.b, self.v_max = a, b, v_max
        self.reset()

    def reset(self):
        self.p = None
        self.v = np.zeros(3)
        self.t = None
        self.visto = -1e9
        self.firma = None
        self.det = None
        self.n_visto = 0
        self.conf = 0.0

    @property
    def activo(self):
        return self.p is not None

    def prediccion(self, t):
        if self.p is None:
            return None
        dt = float(np.clip(t - self.t, 0.0, 1.5))
        return self.p + self.v * dt

    def _punto(self, det, T_cam, cam):
        u, v = det.centro
        if det.clase == "persona":
            v = det.y1 + 0.35 * det.h                     # el pecho, no la cintura: mirar a la cara-pecho
        o, d = cam.rayo(T_cam, u, v)
        return o + d * distancia_estimada(det, cam.fx, cam.fy)

    def elegir(self, t, dets, T_cam, cam, img=None, centro=True):
        """Arranca con el candidato de la clase mas grande y mas al centro."""
        cand = [d for d in dets if compatible(self.clase, d.clase)]
        if not cand:
            return False
        def puntaje(d):
            cu, cv = d.centro
            off = math.hypot((cu - cam.cx) / cam.w, (cv - cam.cy) / cam.h)
            return d.w * d.h / float(cam.w * cam.h) - (0.6 * off if centro else 0.0) + 0.2 * d.conf
        d = max(cand, key=puntaje)
        self.reset()
        self.p = self._punto(d, T_cam, cam)
        self.t = t
        self.visto = t
        self.firma = firma(img, d)
        self.det = d
        self.n_visto = 1
        self.conf = d.conf
        if self.clase in (None, "*"):
            self.clase = d.clase
        return True

    def actualizar(self, t, dets, T_cam, cam, img=None):
        """-> True si encontro al objetivo en esta imagen."""
        if self.p is None:
            return False
        pred = self.prediccion(t)
        o = T_cam[:3, 3]
        dp = pred - o
        dp /= max(np.linalg.norm(dp), 1e-6)
        perdido_s = t - self.visto
        ang_max = self.ang_max * (1.0 + min(perdido_s, 3.0))        # perdido: busca mas abierto
        r_pred = float(np.linalg.norm(pred - o))
        mejor, mejor_s = None, -1e9
        for d in dets:
            if not compatible(self.clase, d.clase):
                continue
            pd = self._punto(d, T_cam, cam)
            dd = pd - o
            r_d = float(np.linalg.norm(dd))
            dd /= max(r_d, 1e-6)
            ang = math.acos(float(np.clip(dd @ dp, -1.0, 1.0)))
            if ang > ang_max:
                continue
            # la DISTANCIA tambien: dos personas en la misma direccion (una a 1.3 m, otra a 3 m) no son la misma.
            # Con la distancia por el tamano del recuadro (+-20 %), mas del doble es otra (si no estaba perdido)
            rel = abs(math.log(max(r_d, 0.1) / max(r_pred, 0.1)))
            if perdido_s < 1.0 and rel > math.log(1.8):
                continue
            f = firma(img, d)
            s = -ang / ang_max - 1.5 * rel + 1.2 * (parecido(self.firma, f) - 0.5) + 0.2 * d.conf
            if s > mejor_s:
                mejor, mejor_s, mejor_p, mejor_f = d, s, pd, f
        if mejor is None:
            return False
        dt = max(1e-3, t - self.t)
        r = mejor_p - pred
        self.p = pred + self.a * r
        self.v = self.v + self.b * r / dt
        n = np.linalg.norm(self.v)
        if n > self.v_max:
            self.v *= self.v_max / n
        self.t = t
        self.visto = t
        self.det = mejor
        self.conf = mejor.conf
        self.n_visto += 1
        if mejor_f is not None:
            self.firma = mejor_f if self.firma is None else 0.85 * self.firma + 0.15 * mejor_f
        return True

    def avanzar(self, t):
        """Sin deteccion: la prediccion pasa a ser el estado (frenando de a poco)."""
        if self.p is None:
            return
        dt = float(np.clip(t - self.t, 0.0, 1.5))
        self.p = self.p + self.v * dt
        self.v *= math.exp(-dt / 1.5)
        self.t = t


# ------------------------------------------------------------------------------------------------ bajada
def verificar_bajada(img_a, T_a, img_b, T_b, cam, borde, yaw, z_piso, ancho=1.0, min_puntos=12):
    """Dos fotos (gris o color) desde T_a y T_b (marco del brazo, OPTICO). borde: punto del borde (x, y) en el marco
    del brazo; yaw: hacia donde baja (rad, marco del brazo); z_piso: altura del piso del perro en el marco del brazo.
    -> dict(veredicto 'real' | 'falsa' | 'no_se', puntos, bajo, en_piso, prof_m, motivo, pts (n,3)).

    Robusto a los servos: el giro entre las dos fotos sale de las IMAGENES (matriz esencial, RANSAC), del brazo solo
    la distancia entre las dos posiciones (la escala). Y la altura del otro lado se mide CONTRA EL PISO DE ESTE LADO
    (un plano ajustado a los puntos antes del borde), no contra la cinematica: un error de 1-2 grados en los servos
    inclina todo igual y se cancela (con la cinematica pura, 1 grado de error ya no dejaba decidir)."""
    def gris(i):
        return i if i.ndim == 2 else cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)
    ga, gb = gris(img_a), gris(img_b)
    orb = cv2.ORB_create(nfeatures=2500, scaleFactor=1.2, nlevels=8, fastThreshold=10)
    ka, da = orb.detectAndCompute(ga, None)
    kb, db = orb.detectAndCompute(gb, None)
    vacio = dict(veredicto="no_se", puntos=0, bajo=0, en_piso=0, prof_m=None, pts=np.zeros((0, 3)))
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        vacio["motivo"] = "sin textura (%d / %d esquinas): el piso es liso, no puedo medir" % (len(ka), len(kb))
        return vacio
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(m) < 20:
        vacio["motivo"] = "pocas coincidencias entre las dos fotos (%d)" % len(m)
        return vacio
    pa = np.float64([ka[x.queryIdx].pt for x in m])
    pb = np.float64([kb[x.trainIdx].pt for x in m])
    K = cam.K
    base = float(np.linalg.norm(T_a[:3, 3] - T_b[:3, 3]))
    if base < 0.025:
        vacio["motivo"] = "el brazo casi no se movio entre las fotos (%.1f cm)" % (100 * base)
        return vacio
    # movimiento A -> B segun el brazo (x_b = R x_a + t)
    Tab = np.linalg.inv(T_b) @ T_a
    R0, t0 = Tab[:3, :3], Tab[:3, 3]
    Ki = np.linalg.inv(K)
    na = (Ki @ np.c_[pa, np.ones(len(pa))].T).T              # rayos normalizados
    nb = (Ki @ np.c_[pb, np.ones(len(pb))].T).T

    def sampson(R, t):
        tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
        E = tx @ R
        Ea, Etb = (E @ na.T).T, (E.T @ nb.T).T
        num = np.sum(nb * Ea, 1)
        den = Ea[:, 0] ** 2 + Ea[:, 1] ** 2 + Etb[:, 0] ** 2 + Etb[:, 1] ** 2
        return num / np.sqrt(np.maximum(den, 1e-18)) * cam.fx       # ~pixeles

    # 1) que coincidencias son buenas: con la geometria del brazo y holgura (los servos no son perfectos)
    ok = np.abs(sampson(R0, t0)) < 8.0
    if ok.sum() < 30:
        vacio["motivo"] = "las coincidencias no cumplen la geometria del brazo (%d de %d)" % (int(ok.sum()), len(m))
        return vacio
    # 2) afinar el giro y la DIRECCION del movimiento con las imagenes (la distancia la pone el brazo): un error de
    # 1 grado en los servos entre foto y foto ya arruinaba las alturas
    def armar(x):
        R = cv2.Rodrigues(x[:3])[0] @ R0
        t = t0 / np.linalg.norm(t0) + x[3:]
        return R, t / np.linalg.norm(t) * base
    x = np.zeros(6)
    for _ in range(12):
        R, t = armar(x)
        r = sampson(R, t)[ok]
        w = 1.0 / np.maximum(1.0, np.abs(r) / 1.5)            # Huber
        J = np.empty((len(r), 6))
        for i in range(6):
            dx = np.zeros(6)
            dx[i] = 1e-5
            J[:, i] = (sampson(*armar(x + dx))[ok] - r) / 1e-5
        Jw = J * w[:, None]
        paso = np.linalg.lstsq(Jw.T @ Jw + 1e-6 * np.eye(6), -(Jw.T @ (w * r)), rcond=None)[0]
        x = x + paso
        if np.abs(paso).max() < 1e-7:
            break
    R, t = armar(x)
    res = np.abs(sampson(R, t))
    ok = res < 2.0
    if ok.sum() < 20:
        vacio["motivo"] = "pocas coincidencias despues de afinar (%d)" % int(ok.sum())
        return vacio
    Pa = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    Pb = K @ np.hstack([R, t.reshape(3, 1)])
    X = cv2.triangulatePoints(Pa, Pb, pa[ok].T, pb[ok].T)
    Xa = (X[:3] / X[3]).T                                    # en el marco de la camara A
    Xa = Xa[(Xa[:, 2] > 0.1) & (Xa[:, 2] < 4.0)]
    X = (T_a[:3, :3] @ Xa.T).T + T_a[:3, 3]                 # al marco del brazo con la pose de A
    c, s = math.cos(yaw), math.sin(yaw)
    u = (X[:, 0] - borde[0]) * c + (X[:, 1] - borde[1]) * s
    v = -(X[:, 0] - borde[0]) * s + (X[:, 1] - borde[1]) * c
    franja = np.abs(v) < ancho / 2.0 + 0.25
    aca = franja & (u < -0.08) & (u > -1.0)
    alla = franja & (u > 0.08) & (u < 1.5)
    # el piso de ESTE lado: su altura (mediana; el piso esta nivelado con el perro: no se ajusta pendiente, con
    # puntos de cerca ruidosos la pendiente extrapolada al otro lado metia 5-10 cm de error). Si hay pocos, la
    # altura del perro (cinematica)
    if aca.sum() >= 15:
        z_ref = float(np.median(X[aca, 2]))
        ref = "el piso de este lado (%d puntos)" % int(aca.sum())
    else:
        z_ref = z_piso
        ref = "la altura del perro"
    dz = X[alla, 2] - z_ref
    n = int(alla.sum())
    r = dict(puntos=n, pts=X, prof_m=None, referencia=ref, bajo=int(np.sum(dz < -0.05)),
             en_piso=int(np.sum(np.abs(dz) < 0.05)))
    if n < min_puntos:
        r.update(veredicto="no_se", motivo="del otro lado del borde veo solo %d puntos (necesito %d)" % (n, min_puntos))
        return r
    med = float(np.median(dz))
    if med < -0.06 and r["bajo"] >= 0.6 * n:
        r.update(veredicto="real", prof_m=round(-med, 2),
                 motivo="del otro lado el piso esta %.0f cm mas abajo que %s (%d de %d puntos)"
                 % (-100 * med, ref, r["bajo"], n))
    elif abs(med) < 0.035 and r["en_piso"] >= 0.6 * n:
        r.update(veredicto="falsa", prof_m=0.0,
                 motivo="del otro lado el piso SIGUE a la altura de %s (%.0f cm; %d de %d puntos): el lidar se "
                 "equivoco" % (ref, 100 * med, r["en_piso"], n))
    else:
        r.update(veredicto="no_se", motivo="no es claro: del otro lado %.0f cm respecto de %s (%d abajo, %d a la "
                 "misma altura, de %d)" % (100 * med, ref, r["bajo"], r["en_piso"], n))
    return r


# ------------------------------------------------------------------------------------------------ dibujo
COLORES = {"persona": (60, 220, 60), "objeto": (255, 180, 40), "vigia": (255, 120, 0), "asomarse": (220, 60, 220),
           "plegado": (180, 180, 180), "perdido": (0, 200, 255)}


def dibujar(img, dets, objetivo, texto, modo, alerta=None):
    """Recuadros, el objetivo marcado y el estado arriba (la imagen de /go2/brazo/camara)."""
    out = img.copy()
    for d in dets:
        es = objetivo is not None and d is objetivo
        col = COLORES.get("persona" if es else "objeto", (255, 255, 255))
        cv2.rectangle(out, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), col, 3 if es else 1)
        cv2.putText(out, "%s %.0f%%" % (d.clase, 100 * d.conf), (int(d.x1) + 3, max(14, int(d.y1) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    h, w = out.shape[:2]
    cv2.rectangle(out, (0, 0), (w, 26), (0, 0, 0), -1)
    cv2.putText(out, texto[:90], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, COLORES.get(modo, (255, 255, 255)), 1,
                cv2.LINE_AA)
    if alerta:
        cv2.rectangle(out, (0, h - 30), (w, h), (0, 0, 120), -1)
        cv2.putText(out, alerta[:80], (6, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.drawMarker(out, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 16, 1)
    return out
