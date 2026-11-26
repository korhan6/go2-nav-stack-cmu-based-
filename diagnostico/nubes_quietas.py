"""01/11 noche: la VERDAD de una prueba de giro (grabar_giro.sh) sin el SLAM. Saca de la grabacion las nubes del L1 de los
ratos con el perro QUIETO (al principio, entre los giros y al final): Claude las encaja entre si con la lidar sola y sabe
cuanto se movio y giro el perro DE VERDAD, para medir el error de cada variante del SLAM (las patas tambien se corren).
Solo biblioteca de Python. Lee la grabacion (no la toca) y deja ~/go2v2/diagnostico/quietas_<grabacion>.bin.gz
    python3 ~/go2v2/diagnostico/nubes_quietas.py [giro_XXXX]        (sin nombre: la giro_ mas nueva)
"""
import glob
import gzip
import math
import os
import sqlite3
import struct
import sys

BAGS = os.path.expanduser("~/.go2_v2/bags")
DESTINO = os.path.expanduser("~/go2v2/diagnostico")
QUIETO_W, QUIETO_V, MIN_S, USAR_S, SALTAR_S = 0.03, 0.04, 2.0, 3.0, 0.5


class Cdr(object):
    def __init__(self, b):
        self.b = b
        self.p = 4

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
        return list(v)

    def s(self):
        n = self.u32()
        v = self.b[self.p:self.p + n - 1].decode("latin-1") if n else ""
        self.p += n
        return v

    def header(self):
        sec = self.i32()
        ns = self.u32()
        self.s()
        return sec + ns * 1e-9


def nube_xyz(b):
    c = Cdr(b)
    st = c.header()
    h = c.u32()
    w = c.u32()
    campos = {}
    for _ in range(c.u32()):
        nombre = c.s()
        off = c.u32()
        dt = c.u8()
        c.u32()
        campos[nombre] = (off, dt)
    c.u8()
    paso = c.u32()
    c.u32()
    nd = c.u32()
    datos = c.b[c.p:c.p + nd]
    ox, oy, oz = campos["x"][0], campos["y"][0], campos["z"][0]
    pts = []
    for i in range(h * w):
        x, y, z = (struct.unpack_from("<f", datos, i * paso + o)[0] for o in (ox, oy, oz))
        if x == x and y == y and z == z and abs(x) < 32 and abs(y) < 32 and abs(z) < 32:
            pts.append((int(round(x * 1000)), int(round(y * 1000)), int(round(z * 1000))))
    return st, pts


def sport(b):
    """(sello, rumbo, x, y, vx, vy, yaw_speed) de unitree_go/SportModeState."""
    c = Cdr(b)
    sec = c.i32()
    ns = c.u32()
    c.u32()
    c.al(4)
    c.p += 16 + 12 + 12
    rpy = struct.unpack_from("<3f", c.b, c.p)
    c.p += 12
    c.p += 2
    c.al(4)
    c.p += 4
    c.p += 1
    c.al(4)
    c.p += 4
    pos = struct.unpack_from("<3f", c.b, c.p)
    c.p += 12
    c.p += 4
    vel = struct.unpack_from("<3f", c.b, c.p)
    c.p += 12
    ys = struct.unpack_from("<f", c.b, c.p)[0]
    return sec + ns * 1e-9, rpy[2], pos[0], pos[1], vel[0], vel[1], ys


def odom(b):
    c = Cdr(b)
    st = c.header()
    c.s()
    return st, c.f64(3), c.f64(4)


def ventanas_quietas(sp):
    """sp: [(tb, ...sport)] -> [(ta, tb)] ratos quietos de >= MIN_S (hora de la bolsa)."""
    v, ini = [], None
    for tb, (_, _, _, _, vx, vy, ys) in sp:
        q = abs(ys) < QUIETO_W and math.hypot(vx, vy) < QUIETO_V
        if q and ini is None:
            ini = tb
        if not q and ini is not None:
            if tb - ini >= MIN_S:
                v.append((ini, tb))
            ini = None
    if ini is not None and sp and sp[-1][0] - ini >= MIN_S:
        v.append((ini, sp[-1][0]))
    return v


def media(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    g = sys.argv[1] if len(sys.argv) > 1 else None
    if g is None:
        cs = sorted(glob.glob(os.path.join(BAGS, "giro_*")), key=os.path.getmtime)
        if not cs:
            print("no hay grabaciones giro_ en %s" % BAGS)
            return 1
        g = os.path.basename(cs[-1])
    dbs = sorted(glob.glob(os.path.join(BAGS, g, "*.db3")))
    if not dbs:
        print("no hay .db3 en %s" % os.path.join(BAGS, g))
        return 1
    sp, slam = [], []
    for db in dbs:
        c = sqlite3.connect(db)
        top = {i: n for i, n in c.execute("select id, name from topics")}
        ids = [i for i, n in top.items() if n in ("/sportmodestate", "/state_estimation")]
        q = "select topic_id, timestamp, data from messages where topic_id in (%s) order by timestamp" % ",".join(
            str(i) for i in ids)
        for tid, tsb, data in c.execute(q):
            try:
                if top[tid] == "/sportmodestate":
                    sp.append((tsb * 1e-9, sport(bytes(data))))
                else:
                    slam.append((tsb * 1e-9, odom(bytes(data))))
            except (struct.error, IndexError):
                pass
        c.close()
    vs = ventanas_quietas(sp)
    print("%s: %d ratos con el perro quieto: %s" % (g, len(vs), ", ".join("%.0f-%.0f s" % (a - sp[0][0], b - sp[0][0])
                                                                        for a, b in vs)))
    if len(vs) < 2:
        print("hacen falta al menos 2 (principio y final)")
        return 1
    usar = [(max(a + SALTAR_S, b - USAR_S - 0.3), b - 0.3) for a, b in vs]
    out = bytearray(b"QUIETAS1")
    for k, (a, b) in enumerate(usar):
        S = [s for t, s in sp if a <= t <= b]
        O = [o for t, o in slam if a <= t <= b]
        un = (media([s[2] for s in S]), media([s[3] for s in S]), math.atan2(media([math.sin(s[1]) for s in S]),
                                                                         media([math.cos(s[1]) for s in S])))
        if O:
            pm = [media([o[1][i] for o in O]) for i in range(3)]
            qm = list(O[len(O) // 2][2])
        else:
            pm, qm = [float("nan")] * 3, [float("nan")] * 4
        out += b"W" + struct.pack("<idd3d3d4d", k, a, b, *(list(un) + pm + qm))
    n_nubes = [0] * len(usar)
    for db in dbs:
        c = sqlite3.connect(db)
        top = {i: n for i, n in c.execute("select id, name from topics")}
        ids = [i for i, n in top.items() if n == "/utlidar/transformed_cloud"]
        if not ids:
            continue
        for tid, tsb, data in c.execute("select topic_id, timestamp, data from messages where topic_id = %d "
                                        "order by timestamp" % ids[0]):
            tb = tsb * 1e-9
            for k, (a, b) in enumerate(usar):
                if a <= tb <= b:
                    try:
                        st, pts = nube_xyz(bytes(data))
                    except (struct.error, IndexError, KeyError):
                        break
                    out += b"S" + struct.pack("<idI", k, tb, len(pts)) + b"".join(struct.pack("<3h", *p) for p in pts)
                    n_nubes[k] += 1
                    break
        c.close()
    ruta = os.path.join(DESTINO, "quietas_%s.bin.gz" % g)
    with gzip.open(ruta, "wb") as f:
        f.write(out)
    print("listo: %s (%.0f KB; nubes por rato: %s). Avisale a Claude" % (ruta, os.path.getsize(ruta) / 1e3,
                                                                        ", ".join(str(v) for v in n_nubes)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
