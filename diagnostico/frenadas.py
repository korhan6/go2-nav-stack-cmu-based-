"""Saca de una grabacion de 'go2v2 grabar' lo justo para ver por que la pose de RViz se pasa al frenar / se corre al girar.
    python3 ~/go2v2/diagnostico/frenadas.py                 (la ultima grabacion de ~/.go2_v2/bags)
    python3 ~/go2v2/diagnostico/frenadas.py CARPETA_O_DB3
Deja ~/go2v2/diagnostico/frenadas_<grabacion>.json.gz (~1-2 MB). Solo biblioteca de Python (sqlite3, struct)."""
import glob
import gzip
import json
import os
import sqlite3
import struct
import sys


class R(object):
    """Lector CDR (little endian) minimo."""

    def __init__(self, b):
        self.b, self.o = b, 4

    def al(self, n):
        r = (self.o - 4) % n
        if r:
            self.o += n - r

    def u32(self):
        self.al(4)
        v = struct.unpack_from("<I", self.b, self.o)[0]
        self.o += 4
        return v

    def i32(self):
        self.al(4)
        v = struct.unpack_from("<i", self.b, self.o)[0]
        self.o += 4
        return v

    def d(self, n=1):
        self.al(8)
        v = struct.unpack_from("<%dd" % n, self.b, self.o)
        self.o += 8 * n
        return v

    def f(self, n):
        self.al(4)
        v = struct.unpack_from("<%df" % n, self.b, self.o)
        self.o += 4 * n
        return v

    def s(self):
        n = self.u32()
        v = self.b[self.o:self.o + n - 1].decode("utf-8", "replace") if n else ""
        self.o += n
        return v

    def header(self):
        sec, ns = self.i32(), self.u32()
        self.s()
        return sec + ns * 1e-9


def odom(b):
    r = R(b)
    st = r.header()
    r.s()
    p = r.d(3)
    q = r.d(4)
    r.d(36)
    v = r.d(3)
    w = r.d(3)
    return [st] + [round(x, 5) for x in p + q + v + w]


def imu(b):
    r = R(b)
    st = r.header()
    r.d(4)
    r.d(9)
    g = r.d(3)
    r.d(9)
    a = r.d(3)
    return [st] + [round(x, 4) for x in g + a]


def twist(b):
    r = R(b)
    st = r.header()
    return [st] + [round(x, 4) for x in r.d(6)]


def joy(b):
    r = R(b)
    st = r.header()
    n = r.u32()
    return [st] + [round(x, 3) for x in r.f(n)]


def boolean(b):
    return [bool(b[4])]


def string(b):
    return [R(b).s()]


QUE = {"/state_estimation": odom, "/utlidar/transformed_raw_imu": imu, "/go2/imu_cuerpo": imu,
       "/go2/vel_patas": twist, "/go2/vel_patas_slam": twist, "/cmd_vel": twist, "/joy": joy,
       "/go2/quieto": boolean, "/go2/mapa_ok": boolean, "/go2/fastlio_estado": string, "/go2/patas_estado": string,
       "/go2/autocalib_estado": string, "/go2/autocalib_imu": string, "/go2/sensores_estado": string,
       "/go2/guardian_estado": string}
CADA = {"/go2/imu_cuerpo": 2}


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(os.path.expanduser("~/.go2_v2/bags/go2_*")))[-1]
    arg = os.path.expanduser(arg.rstrip("/"))
    db = arg if arg.endswith(".db3") else sorted(glob.glob(os.path.join(arg, "*.db3")))[0]
    c = sqlite3.connect(db)
    top = {i: n for i, n in c.execute("select id, name from topics")}
    out, err, k = {n: [] for n in QUE}, {}, {}
    for tid, ts, data in c.execute("select topic_id, timestamp, data from messages order by timestamp"):
        n = top.get(tid)
        if n not in QUE:
            continue
        k[n] = k.get(n, 0) + 1
        if k[n] % CADA.get(n, 1):
            continue
        try:
            out[n].append([round(ts * 1e-9, 6)] + QUE[n](bytes(data)))
        except Exception as e:  # noqa
            err[n] = repr(e)
    nombre = os.path.basename(os.path.dirname(db)) or os.path.basename(db)
    dest = os.path.expanduser("~/go2v2/diagnostico/frenadas_%s.json.gz" % nombre)
    with gzip.open(dest, "wt") as fh:
        json.dump({"db": db, "errores": err, "datos": out}, fh)
    print("listo: %s (%.1f MB)" % (dest, os.path.getsize(dest) / 1e6))
    for n, v in out.items():
        print("  %6d  %s" % (len(v), n))
    if err:
        print("errores:", err)


if __name__ == "__main__":
    main()
