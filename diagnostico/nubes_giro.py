"""05/11: TODAS las nubes crudas del L1 (x y z time) de un tramo de una grabacion, para que Claude mida el giro solo con el
lidar (sin FAST-LIO, sin IMU) y lo compare con las IMU. Solo biblioteca de Python.
    python3 ~/go2v2/diagnostico/nubes_giro.py go2_20261104_224843 4 24      (grabacion, desde s, hasta s)
Deja ~/go2v2/diagnostico/NOMBRE/nubes_giro.bin.gz.000, .001 ... (pedazos de ~900 KB)."""
import glob
import gzip
import os
import sqlite3
import struct
import sys


def nube(b):
    p = [4]

    def al(n):
        r = (p[0] - 4) % n
        if r:
            p[0] += n - r

    def u32():
        al(4)
        v = struct.unpack_from("<I", b, p[0])[0]
        p[0] += 4
        return v

    def s():
        n = u32()
        p[0] += n
    al(4)
    sec, ns = struct.unpack_from("<iI", b, p[0])
    p[0] += 8
    s()
    h, w = u32(), u32()
    campos = {}
    for _ in range(u32()):
        n = u32()
        nombre = b[p[0]:p[0] + n - 1].decode()
        p[0] += n
        off = u32()
        p[0] += 1
        u32()
        campos[nombre] = off
    p[0] += 1
    paso = u32()
    u32()
    nd = u32()
    d = b[p[0]:p[0] + nd]
    out = bytearray()
    for i in range(h * w):
        out += struct.pack("<4f", *(struct.unpack_from("<f", d, i * paso + campos[c])[0]
                                    for c in ("x", "y", "z", "time")))
    return sec + ns * 1e-9, h * w, bytes(out)


def main():
    g = sys.argv[1]
    a, z = float(sys.argv[2]), float(sys.argv[3])
    carpeta = os.path.expanduser("~/.go2_v2/bags/" + g)
    db = sorted(f for f in glob.glob(os.path.join(carpeta, "*.db3")) if not os.path.basename(f).startswith("parte_"))[0]
    c = sqlite3.connect(db)
    top = {n: i for i, n in c.execute("select id, name from topics")}
    t0 = c.execute("select min(timestamp) from messages").fetchone()[0]
    out = bytearray(b"NUBES1")
    k = 0
    q = "select timestamp, data from messages where topic_id = ? and timestamp between ? and ? order by timestamp"
    for ts, data in c.execute(q, (top["/utlidar/cloud"], t0 + int(a * 1e9), t0 + int(z * 1e9))):
        st, n, pts = nube(bytes(data))
        out += struct.pack("<ddI", ts * 1e-9, st, n) + pts
        k += 1
    zb = gzip.compress(bytes(out), 6)
    dest = os.path.join(os.path.expanduser("~/go2v2/diagnostico"), g)
    os.makedirs(dest, exist_ok=True)
    for f in glob.glob(os.path.join(dest, "nubes_giro.bin.gz.*")):
        os.remove(f)
    n = 0
    for i in range(0, len(zb), 900000):
        with open(os.path.join(dest, "nubes_giro.bin.gz.%03d" % n), "wb") as f:
            f.write(zb[i:i + 900000])
        n += 1
    print("listo: %d nubes -> %s (%d pedazos, %.1f MB). Avisale a Claude" % (k, dest, n, len(zb) / 1e6))


if __name__ == "__main__":
    main()
