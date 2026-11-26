"""01/11 noche: junta lo que dejo cada 'go2v2 reprocesar' de una grabacion (la trayectoria del SLAM, su estado, lo que le
mandaron las patas y el log) en archivos CHICOS en ~/go2v2/diagnostico/reproceso/ para Claude. No vuelve a reprocesar
nada: lee lo que ya esta en ~/.go2_v2/reproceso. Solo biblioteca de Python.
    python3 ~/go2v2/diagnostico/traer_reproceso.py [giro_20261101_170757]
    python3 ~/go2v2/diagnostico/traer_reproceso.py --vale CARPETA_DEL_REPROCESO   (si el SLAM arranco bien: lo usa
                                                                                    probar_giro.sh)
"""
import glob
import gzip
import json
import os
import sqlite3
import struct
import sys

ORIGEN = os.path.expanduser("~/.go2_v2/reproceso")
DESTINO = os.path.expanduser("~/go2v2/diagnostico/reproceso")


class Cdr(object):
    def __init__(self, b):
        self.b = b
        self.p = 4

    def al(self, n):
        r = (self.p - 4) % n
        if r:
            self.p += n - r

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
        v = self.b[self.p:self.p + n - 1].decode("utf-8", "replace") if n else ""
        self.p += n
        return v

    def header(self):
        sec = self.i32()
        ns = self.u32()
        self.s()
        return sec + ns * 1e-9


def traer(carpeta):
    nombre = os.path.basename(carpeta.rstrip("/"))
    dbs = sorted(glob.glob(os.path.join(carpeta, "tray", "*.db3")))
    os.makedirs(DESTINO, exist_ok=True)
    salida = os.path.join(DESTINO, nombre + ".jsonl.gz")
    n = {}
    efectivos = []
    with gzip.open(salida, "wt") as f:
        for db in dbs:
            c = sqlite3.connect(db)
            top = {i: t for i, t in c.execute("select id, name from topics")}
            for tid, tsb, data in c.execute("select topic_id, timestamp, data from messages order by timestamp"):
                t = top.get(tid)
                data = bytes(data)
                tb = tsb * 1e-9
                try:
                    if t == "/state_estimation":
                        m = Cdr(data)
                        st = m.header()
                        m.s()
                        p = m.f64(3)
                        q = m.f64(4)
                        f.write(json.dumps({"k": "odom", "tb": tb, "st": st, "p": p, "q": q}) + "\n")
                    elif t in ("/go2/vel_patas", "/go2/vel_patas_slam"):
                        m = Cdr(data)
                        st = m.header()
                        v = m.f64(6)
                        f.write(json.dumps({"k": "vel" if t == "/go2/vel_patas" else "vel_slam", "tb": tb, "st": st,
                                            "v": v}) + "\n")
                    else:
                        d = Cdr(data).s()
                        f.write(json.dumps({"k": t, "tb": tb, "d": d}) + "\n")
                        if t == "/go2/fastlio_estado":
                            try:
                                efectivos.append(json.loads(d)["efectivos"])
                            except (ValueError, KeyError):
                                pass
                except (struct.error, IndexError, UnicodeDecodeError) as e:
                    n["errores"] = n.get("errores", 0) + 1
                    continue
                n[t] = n.get(t, 0) + 1
            c.close()
    log = os.path.join(carpeta, "launch.log")
    if os.path.exists(log):
        with open(log, "rb") as a, gzip.open(os.path.join(DESTINO, nombre + "_launch.log.gz"), "wb") as b:
            b.write(a.read())
    tam = os.path.getsize(salida) / 1e3
    e = sorted(efectivos)
    print("  %s: %d poses del SLAM, %s KB%s" % (
        nombre, n.get("/state_estimation", 0), int(round(tam)),
        "" if not e else " (puntos que encajan: min %d, mediana %d)" % (e[0], e[len(e) // 2])))
    if not dbs:
        print("    (sin tray/: ese reproceso no termino)")


def vale(carpeta, max_sesgo=0.06):
    """El SLAM arranca tomando lo que mide el giro como SESGO (supone el perro quieto). Si el perro ya se movia, ese giro
    queda como sesgo y el rumbo y todo lo demas salen mal: la prueba no vale (01/11: 0.26 rad/s en la de las 17:07)."""
    for db in sorted(glob.glob(os.path.join(carpeta, "tray", "*.db3"))):
        c = sqlite3.connect(db)
        top = {i: t for i, t in c.execute("select id, name from topics")}
        for tid, data in c.execute("select topic_id, data from messages order by timestamp"):
            if top.get(tid) != "/go2/fastlio_estado":
                continue
            try:
                bg = json.loads(Cdr(bytes(data)).s())["bg"]
            except (ValueError, KeyError, struct.error, IndexError):
                continue
            c.close()
            m = sum(v * v for v in bg) ** 0.5
            if m > max_sesgo:
                print("    NO VALE: el SLAM arranco con el perro moviendose (sesgo del giro %.3f rad/s; tiene que ser ~0)" % m)
            else:
                print("    vale (el SLAM arranco con el perro quieto: sesgo del giro %.3f rad/s)" % m)
            return m <= max_sesgo
        c.close()
    print("    ? (sin estado del SLAM en %s)" % carpeta)
    return None


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--vale":
        vale(sys.argv[2])
        sys.exit(0)
    g = sys.argv[1] if len(sys.argv) > 1 else "giro_20261101_170757"
    cs = sorted(d for d in glob.glob(os.path.join(ORIGEN, g + "*")) if os.path.isdir(d))
    if not cs:
        print("no hay reprocesos de %s en %s" % (g, ORIGEN))
        sys.exit(1)
    print("junto %d reprocesos de %s en %s:" % (len(cs), g, DESTINO))
    for d in cs:
        traer(d)
    print("listo. Avisale a Claude")
