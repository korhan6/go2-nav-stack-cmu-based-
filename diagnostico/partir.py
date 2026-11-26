"""Parte una grabacion de grabar_giro.sh en pedazos chicos (solo lo que Claude necesita) para mandarsela.
    python3 ~/go2v2/diagnostico/partir.py ~/go2v2/diagnostico/giro_XXXX [otra carpeta ...]
Deja giro_XXXX/parte_1.db3, parte_2.db3 ... (sqlite: tablas topics y messages, como el .db3 de ros2 bag). El original no se
toca. Solo usa la biblioteca de Python (sqlite3)."""
import glob
import os
import sqlite3
import sys

MB = 15
# topico -> 1 de cada N mensajes (0 = no va)
CADA = {"/utlidar/transformed_cloud": 1, "/utlidar/cloud": 4, "/utlidar/cloud_deskewed": 4,
        "/utlidar/transformed_raw_imu": 1, "/utlidar/imu": 1, "/state_estimation": 1, "/utlidar/robot_odom": 1,
        "/sportmodestate": 3, "/lf/sportmodestate": 1, "/go2/vel_patas_slam": 1, "/go2/quieto": 1, "/go2/mapa_ok": 1,
        "/go2/fastlio_estado": 1, "/api/sport/request": 1, "/lowstate": 0}


def nueva(carpeta, k, topicos):
    ruta = os.path.join(carpeta, "parte_%d.db3" % k)
    if os.path.exists(ruta):
        os.remove(ruta)
    c = sqlite3.connect(ruta)
    c.execute("create table topics (id integer primary key, name text, type text, serialization_format text, "
              "offered_qos_profiles text)")
    c.execute("create table messages (id integer primary key, topic_id integer, timestamp integer, data blob)")
    c.executemany("insert into topics values (?, ?, ?, ?, ?)", topicos)
    return ruta, c


def partir(carpeta):
    carpeta = os.path.expanduser(carpeta.rstrip("/"))
    dbs = [f for f in sorted(glob.glob(os.path.join(carpeta, "*.db3"))) if not os.path.basename(f).startswith("parte_")]
    if not dbs:
        print("no hay .db3 en %s" % carpeta)
        return
    for f in glob.glob(os.path.join(carpeta, "parte_*.db3")):
        os.remove(f)
    src = sqlite3.connect(dbs[0])
    topicos = list(src.execute("select id, name, type, serialization_format, offered_qos_profiles from topics"))
    cada = {i: CADA.get(n, 1) for i, n, *_ in topicos}
    cuenta = {i: 0 for i in cada}
    k, tam = 1, 0
    ruta, dst = nueva(carpeta, k, topicos)
    partes = [ruta]
    for mid, tid, ts, data in src.execute("select id, topic_id, timestamp, data from messages order by timestamp"):
        n = cada.get(tid, 1)
        cuenta[tid] = cuenta.get(tid, 0) + 1
        if n == 0 or (cuenta[tid] - 1) % n:
            continue
        if tam + len(data) > MB * 1e6 and tam > 0:
            dst.commit()
            dst.close()
            k += 1
            tam = 0
            ruta, dst = nueva(carpeta, k, topicos)
            partes.append(ruta)
        dst.execute("insert into messages values (?, ?, ?, ?)", (mid, tid, ts, data))
        tam += len(data)
    dst.commit()
    dst.close()
    src.close()
    for p in partes:
        print("  %s  %.1f MB" % (p, os.path.getsize(p) / 1e6))
    print("listo: %d partes en %s (avisale a Claude)" % (len(partes), carpeta))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
    for c in sys.argv[1:]:
        partir(c)
