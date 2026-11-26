"""Saca de una grabacion de grabar_giro.sh lo justo para Claude, compacto, en pedazos de ~1 MB (la conexion no pasa
archivos grandes). Solo biblioteca de Python.
    python3 ~/go2v2/diagnostico/compactar.py ~/go2v2/diagnostico/giro_XXXX [--kb=900] [--extra]
Deja giro_XXXX/compacto.bin.000, .001, ... (se vuelven a unir con cat). --extra: SOLO lo chico (lo que le dijeron las patas
a FAST-LIO, su estado y la odometria de Unitree) en giro_XXXX/extra.bin."""
import glob
import math
import os
import sqlite3
import struct
import sys

KB = 900
SOLO_EXTRA = False
MAX_PUNTOS = 800          # por nube (las nubes enteras van 1 de cada CADA_ENTERA)
CADA_ENTERA = 20


class Cdr(object):
    def __init__(self, b):
        self.b = b
        self.p = 4                       # despues del encabezado de 4 bytes; la alineacion cuenta desde ahi

    def al(self, n):
        r = (self.p - 4) % n
        if r:
            self.p += n - r

    def u8(self):
        v = self.b[self.p]
        self.p += 1
        return v

    def u32(self):
        self.al(4)
        v = struct.unpack_from("<I", self.b, self.p)[0]
        self.p += 4
        return v

    def i32(self):
        self.al(4)
        v = struct.unpack_from("<i", self.b, self.p)[0]
        self.p += 4
        return v

    def f64(self, n=1):
        self.al(8)
        v = struct.unpack_from("<%dd" % n, self.b, self.p)
        self.p += 8 * n
        return v

    def s(self):
        n = self.u32()
        v = self.b[self.p:self.p + n - 1].decode("latin-1") if n else ""
        self.p += n
        return v

    def header(self):
        sec = self.i32()
        ns = self.u32()
        fr = self.s()
        return sec + ns * 1e-9, fr


def destino(carpeta):
    """04/11: las grabaciones de 'go2v2 grabar' son de root (las escribe el Docker): si no se puede escribir ahi, los
    pedazos van a ~/go2v2/diagnostico/NOMBRE/."""
    if os.access(carpeta, os.W_OK):
        return carpeta
    d = os.path.join(os.path.expanduser("~/go2v2/diagnostico"), os.path.basename(carpeta))
    os.makedirs(d, exist_ok=True)
    return d


def nube(b):
    c = Cdr(b)
    st, fr = c.header()
    h = c.u32()
    w = c.u32()
    nf = c.u32()
    campos = {}
    for _ in range(nf):
        nombre = c.s()
        off = c.u32()
        dt = c.u8()
        cnt = c.u32()
        campos[nombre] = (off, dt)
    c.u8()                               # is_bigendian
    paso = c.u32()
    c.u32()                              # row_step
    nd = c.u32()
    datos = c.b[c.p:c.p + nd]
    return st, fr, h * w, paso, campos, datos


def imu(b):
    c = Cdr(b)
    st, _ = c.header()
    c.f64(4)
    c.f64(9)
    g = c.f64(3)
    c.f64(9)
    a = c.f64(3)
    return st, g, a


def odom(b):
    c = Cdr(b)
    st, _ = c.header()
    c.s()
    p = c.f64(3)
    q = c.f64(4)
    return st, p, q


def twist(b):
    c = Cdr(b)
    st, _ = c.header()
    v = c.f64(6)
    return st, v


def texto(b):
    return Cdr(b).s()


def sport(b):
    """unitree_go/SportModeState: (sec, nanosec, rpy, posicion, velocidad, yaw_speed)."""
    c = Cdr(b)
    sec = c.i32()
    ns = c.u32()
    c.u32()                              # error_code
    c.al(4)
    q = struct.unpack_from("<4f", c.b, c.p); c.p += 16
    gy = struct.unpack_from("<3f", c.b, c.p); c.p += 12
    ac = struct.unpack_from("<3f", c.b, c.p); c.p += 12
    rpy = struct.unpack_from("<3f", c.b, c.p); c.p += 12
    c.p += 1                             # temperature
    c.p += 1                             # mode
    c.al(4)
    c.p += 4                             # progress
    c.p += 1                             # gait_type
    c.al(4)
    c.p += 4                             # foot_raise_height
    pos = struct.unpack_from("<3f", c.b, c.p); c.p += 12
    c.p += 4                             # body_height
    vel = struct.unpack_from("<3f", c.b, c.p); c.p += 12
    ys = struct.unpack_from("<f", c.b, c.p)[0]
    return sec + ns * 1e-9, rpy, pos, vel, ys, gy


def extra(carpeta, db):
    src = sqlite3.connect(db)
    top = {i: n for i, n in src.execute("select id, name from topics")}
    out = bytearray(b"EXTRA1")
    n_sp = 0
    for tid, tsb, data in src.execute("select topic_id, timestamp, data from messages order by timestamp"):
        nombre = top.get(tid)
        data = bytes(data)
        try:
            if nombre == "/go2/vel_patas_slam":
                st, v = twist(data)
                out += struct.pack("<Bdd6d", 20, tsb * 1e-9, st, *v)
            elif nombre == "/go2/fastlio_estado":
                tx = texto(data).encode("utf-8")
                out += struct.pack("<BdI", 21, tsb * 1e-9, len(tx)) + tx
            elif nombre == "/go2/quieto":
                out += struct.pack("<BdB", 22, tsb * 1e-9, data[4] if len(data) > 4 else 0)
            elif nombre in ("/sportmodestate", "/lf/sportmodestate"):
                n_sp += 1
                if nombre == "/sportmodestate" and n_sp % 3:
                    continue
                st, rpy, pos, vel, ys, gy = sport(data)
                out += struct.pack("<Bdd14d", 23 if nombre == "/sportmodestate" else 24, tsb * 1e-9, st,
                                   *(tuple(rpy) + tuple(pos) + tuple(vel) + (ys,) + tuple(gy) + (0.0,)))
        except (struct.error, IndexError, UnicodeDecodeError) as e:
            print("  (%s: %s)" % (nombre, e))
    src.close()
    carpeta = destino(carpeta)
    with open(os.path.join(carpeta, "extra.bin"), "wb") as f:
        f.write(out)
    print("listo: %s/extra.bin (%.0f KB). Avisale a Claude" % (carpeta, len(out) / 1e3))


def stats_y_puntos(n, paso, campos, datos, todos):
    ox = campos["x"][0]
    oy = campos["y"][0]
    oz = campos["z"][0]
    ot = campos["time"][0] if "time" in campos and campos["time"][1] == 7 else None
    tt = [struct.unpack_from("<f", datos, i * paso + ot)[0] for i in range(n)] if ot is not None else [0.0] * n
    ordenado = all(tt[i] <= tt[i + 1] for i in range(n - 1))
    le0 = sum(1 for v in tt if v <= 0.0)
    st = struct.pack("<IffffIB", n, tt[-1] if n else 0.0, tt[0] if n else 0.0, min(tt) if n else 0.0,
                     max(tt) if n else 0.0, le0, 1 if ordenado else 0)
    idx = range(n) if todos else range(0, n, max(1, int(math.ceil(n / float(MAX_PUNTOS)))))
    pts = bytearray()
    m = 0
    for i in idx:
        x, y, z = (struct.unpack_from("<f", datos, i * paso + o)[0] for o in (ox, oy, oz))
        pts += struct.pack("<ffff", x, y, z, tt[i])
        m += 1
    return st, m, bytes(pts)


def compactar(carpeta):
    carpeta = os.path.expanduser(carpeta.rstrip("/"))
    dbs = [f for f in sorted(glob.glob(os.path.join(carpeta, "*.db3"))) if not os.path.basename(f).startswith("parte_")]
    if not dbs:
        print("no hay .db3 en %s" % carpeta)
        return
    if SOLO_EXTRA:
        return extra(carpeta, dbs[0])
    src = sqlite3.connect(dbs[0])
    top = {i: n for i, n in src.execute("select id, name from topics")}
    codigo = {"/utlidar/transformed_cloud": 1, "/utlidar/cloud": 2, "/utlidar/cloud_deskewed": 3,
              "/utlidar/transformed_raw_imu": 4, "/utlidar/imu": 5, "/state_estimation": 6, "/utlidar/robot_odom": 7}
    cuenta = {}
    out = bytearray(b"GIRO1")
    for tid, tsb, data in src.execute("select topic_id, timestamp, data from messages order by timestamp"):
        nombre = top.get(tid)
        k = codigo.get(nombre)
        if k is None:
            continue
        cuenta[k] = cuenta.get(k, 0) + 1
        data = bytes(data)
        try:
            if k in (1, 2, 3):
                st, fr, n, paso, campos, datos = nube(data)
                if n == 0:
                    continue
                entera = (cuenta[k] - 1) % CADA_ENTERA == 0
                if k in (2, 3) and not entera:
                    s, m, pts = stats_y_puntos(n, paso, campos, datos, False)
                    out += struct.pack("<BddI", k, tsb * 1e-9, st, 0) + s
                    continue
                s, m, pts = stats_y_puntos(n, paso, campos, datos, entera)
                out += struct.pack("<BddI", k + (10 if entera else 0), tsb * 1e-9, st, m) + s + pts
            elif k in (4, 5):
                st, g, a = imu(data)
                out += struct.pack("<Bdd6d", k, tsb * 1e-9, st, *(tuple(g) + tuple(a)))
            else:
                if k == 7 and (cuenta[k] - 1) % 3:
                    continue
                st, p, q = odom(data)
                out += struct.pack("<Bdd7d", k, tsb * 1e-9, st, *(tuple(p) + tuple(q)))
        except (struct.error, KeyError, IndexError, UnicodeDecodeError) as e:
            print("  (%s: %s)" % (nombre, e))
    src.close()
    carpeta = destino(carpeta)
    for f in glob.glob(os.path.join(carpeta, "compacto.bin.*")):
        os.remove(f)
    tam = int(KB * 1000)
    partes = 0
    for i in range(0, len(out), tam):
        with open(os.path.join(carpeta, "compacto.bin.%03d" % partes), "wb") as f:
            f.write(out[i:i + tam])
        partes += 1
    print("listo: %s -> %d pedazos de ~%d KB (%.1f MB en total). Avisale a Claude" % (
        carpeta, partes, KB, len(out) / 1e6))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    for a in sys.argv[1:]:
        if a.startswith("--kb="):
            KB = float(a[5:])
        if a == "--extra":
            SOLO_EXTRA = True
    if not args:
        print(__doc__)
    for c in args:
        compactar(c)
