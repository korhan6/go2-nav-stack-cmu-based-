#!/usr/bin/env python3
"""Achica una grabacion CRUDA ('go2v2 grabar' o crudo_2) para mandarsela a Claude por partes chicas.

Uso (en la laptop, fuera del Docker; solo necesita python3):
    python3 ~/go2v2/diagnostico/extraer_crudo.py ~/.go2_v2/bags/crudo_2
    python3 ~/go2v2/diagnostico/extraer_crudo.py ~/.go2_v2/bags/go2_20261031_013000

Deja ~/go2v2/diagnostico/<nombre>_ext/parte_000.bin, parte_001.bin ... (cada una <= 20 MB) y lista.txt.
La grabacion original no se toca.

Guarda lo que hace falta para reprocesar el SLAM y medir: la nube del L1 (x y z en mm, intensidad, anillo, tiempo de
cada punto), la IMU del L1, la IMU del cuerpo + pies + 12 motores (/lowstate), /sportmodestate y la pose del SLAM que
corria (1 de cada 10). Formato: un gzip partido en trozos; cada registro = tipo (1 byte), hora de grabacion (f64),
largo (u32) y los datos.
"""
import glob
import gzip
import io
import os
import sqlite3
import struct
import sys

try:
    import numpy as np  # noqa
except ImportError:  # sin numpy anda igual (mas lento)
    np = None

PARTE = 20 * 1024 * 1024
TIPOS = {"/utlidar/cloud": 1, "/utlidar/imu": 2, "/lowstate": 3, "/sportmodestate": 4, "/state_estimation": 5,
         "/lf/lowstate": 6, "/lf/sportmodestate": 7, "/go2/imu_cuerpo": 8, "/go2/vel_patas": 9, "/go2/quieto": 10,
         "/utlidar/transformed_cloud": 11, "/api/sport/request": 12, "/go2/fastlio_estado": 13,
         "/go2/guardian_estado": 14, "/cmd_vel": 15}
CADA = {"/state_estimation": 10}


def _al(o, n):
    r = (o - 4) % n
    return o + (n - r if r else 0)


def _str(b, o):
    o = _al(o, 4)
    n = struct.unpack_from("<I", b, o)[0]
    return o + 4 + n


def _header(b, o):
    o = _al(o, 4)
    sec, ns = struct.unpack_from("<iI", b, o)
    o = _str(b, o + 8)
    return sec + ns * 1e-9, o


def nube(b):
    """PointCloud2 -> bytes: sello f64, n u32, paso..., puntos (x y z int16 mm... ver abajo)."""
    t, o = _header(b, 4)
    o = _al(o, 4)
    h, w, nf = struct.unpack_from("<III", b, o)
    o += 12
    campos = {}
    for _ in range(nf):
        o = _al(o, 4)
        n = struct.unpack_from("<I", b, o)[0]
        nom = b[o + 4:o + 4 + n - 1].decode("latin1")
        o = _al(o + 4 + n, 4)
        off = struct.unpack_from("<I", b, o)[0]
        dt = b[o + 4]
        o = _al(o + 5, 4)
        o += 4
        campos[nom] = (off, dt)
    o += 1                                      # is_bigendian
    o = _al(o, 4)
    ps, rs, nd = struct.unpack_from("<III", b, o)
    o += 12
    datos = b[o:o + nd]
    n = h * w
    out = io.BytesIO()
    out.write(struct.pack("<dI", t, n))
    ox, oy, oz = campos["x"][0], campos["y"][0], campos["z"][0]
    oi = campos.get("intensity", (None,))[0]
    orr = campos.get("ring", (None,))[0]
    ot = campos.get("time", (None,))[0]
    if np is not None:
        dt = np.dtype({"names": ["x", "y", "z", "i", "r", "t"],
                       "formats": ["<f4", "<f4", "<f4", "<f4" if oi is not None else "u1", "<u2" if orr is not None else "u1",
                                   "<f4" if ot is not None else "u1"],
                       "offsets": [ox, oy, oz, oi or 0, orr or 0, ot or 0], "itemsize": ps})
        a = np.frombuffer(datos, dt, count=n)
        o2 = np.zeros(n, np.dtype([("x", "<i4"), ("y", "<i4"), ("z", "<i4"), ("i", "<u2"), ("r", "<u2"), ("t", "<f4")]))
        for k in "xyz":
            o2[k] = np.clip(np.nan_to_num(np.round(a[k].astype(np.float64) * 1000.0)), -2147483647, 2147483647)
        o2["i"] = np.clip(np.round(a["i"].astype(np.float64) * 10), 0, 65535) if oi is not None else 0
        o2["r"] = a["r"] if orr is not None else 0
        o2["t"] = a["t"] if ot is not None else 0.0
        out.write(o2.tobytes())
        return out.getvalue()
    pts = bytearray()
    for i in range(n):
        base = i * ps
        x, y, z = struct.unpack_from("<3f", datos, base + ox)
        it = struct.unpack_from("<f", datos, base + oi)[0] if oi is not None else 0.0
        rg = struct.unpack_from("<H", datos, base + orr)[0] if orr is not None else 0
        tm = struct.unpack_from("<f", datos, base + ot)[0] if ot is not None else 0.0
        def mm(v):
            v = int(round(v * 1000.0))
            return max(-2147483647, min(2147483647, v))
        pts += struct.pack("<iiiHHf", mm(x), mm(y), mm(z), max(0, min(65535, int(round(it * 10)))),
                           rg & 0xFFFF, tm)
    out.write(pts)
    return out.getvalue()


def imu(b):
    t, o = _header(b, 4)
    o = _al(o, 8)
    v = struct.unpack_from("<4d9d3d9d3d", b, o)
    return struct.pack("<d4d3d3d", t, *v[0:4], *v[13:16], *v[25:28])


def odom(b):
    t, o = _header(b, 4)
    o = _str(b, o)
    o = _al(o, 8)
    v = struct.unpack_from("<7d", b, o)
    return struct.pack("<d7d", t, *v)


def lowstate(b):
    # offsets con el encabezado CDR de 4 bytes (ver go2_v2/gravedad.py y patas.py):
    # quat@28 giro@44 acel@56 rpy@68, motor k: q@84+48k dq@88+48k tau@96+48k, pies@1084, tick@1100
    if len(b) < 1104:
        return None
    q = struct.unpack_from("<4f", b, 28)
    g = struct.unpack_from("<3f", b, 44)
    a = struct.unpack_from("<3f", b, 56)
    r = struct.unpack_from("<3f", b, 68)
    mot = []
    for k in range(12):
        mot += struct.unpack_from("<2f", b, 84 + 48 * k)
        mot += struct.unpack_from("<f", b, 96 + 48 * k)
    pies = struct.unpack_from("<4h", b, 1084)
    tick = struct.unpack_from("<I", b, 1100)[0]
    return struct.pack("<I4f3f3f3f36f4h", tick, *q, *g, *a, *r, *mot, *pies)


def crudo(b):
    return bytes(b)


CONV = {1: nube, 2: imu, 3: lowstate, 4: crudo, 5: odom, 6: lowstate, 7: crudo, 8: imu, 9: crudo, 10: crudo,
        11: nube, 12: crudo, 13: crudo, 14: crudo, 15: crudo}


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    carpeta = os.path.expanduser(sys.argv[1].rstrip("/"))
    dbs = sorted(glob.glob(os.path.join(carpeta, "*.db3"))) if os.path.isdir(carpeta) else [carpeta]
    dbs = [d for d in dbs if not d.endswith("_chico.db3")]
    if not dbs:
        print("no encuentro .db3 en %s" % carpeta)
        sys.exit(1)
    nombre = os.path.basename(carpeta).replace(".db3", "")
    base = os.path.expanduser(sys.argv[2]) if len(sys.argv) > 2 else os.path.expanduser("~/go2v2/diagnostico")
    salida = os.path.join(base, nombre + "_ext")
    os.makedirs(salida, exist_ok=True)
    for f in glob.glob(os.path.join(salida, "parte_*.bin")):
        os.remove(f)
    buf = io.BytesIO()
    gz = gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=9)
    cuenta = {}
    for db in dbs:
        c = sqlite3.connect("file:%s?mode=ro" % db, uri=True)
        tops = {i: n for i, n in c.execute("select id, name from topics")}
        ids = {i: TIPOS[n] for i, n in tops.items() if n in TIPOS}
        if not ids:
            continue
        k_odom = {}
        q = "select topic_id, timestamp, data from messages where topic_id in (%s) order by timestamp" % \
            ",".join(str(i) for i in ids)
        for tid, ts, data in c.execute(q):
            nom = tops[tid]
            if nom in CADA:
                k_odom[nom] = k_odom.get(nom, 0) + 1
                if k_odom[nom] % CADA[nom]:
                    continue
            tipo = ids[tid]
            try:
                p = CONV[tipo](bytes(data))
            except Exception as e:  # un mensaje raro no corta todo
                cuenta["error_" + nom] = cuenta.get("error_" + nom, 0) + 1
                continue
            if p is None:
                continue
            gz.write(struct.pack("<BdI", tipo, ts * 1e-9, len(p)))
            gz.write(p)
            cuenta[nom] = cuenta.get(nom, 0) + 1
        c.close()
        print("leido %s" % os.path.basename(db))
    gz.close()
    datos = buf.getvalue()
    partes = []
    for i in range(0, len(datos), PARTE):
        ruta = os.path.join(salida, "parte_%03d.bin" % (i // PARTE))
        with open(ruta, "wb") as f:
            f.write(datos[i:i + PARTE])
        partes.append(ruta)
    with open(os.path.join(salida, "lista.txt"), "w") as f:
        f.write("grabacion: %s\nbytes: %d\n" % (carpeta, len(datos)))
        for k, v in sorted(cuenta.items()):
            f.write("%s %d\n" % (k, v))
    print("listo: %d partes en %s (%.1f MB)" % (len(partes), salida, len(datos) / 1e6))
    for k, v in sorted(cuenta.items()):
        print("  %-28s %d" % (k, v))
    print("avisale a Claude")


if __name__ == "__main__":
    main()
