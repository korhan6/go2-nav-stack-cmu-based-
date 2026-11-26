"""04/11: saca de una grabacion de 'go2v2 grabar' los mensajes CRUDOS (bytes tal cual, sin decodificar) de la odometria del
perro, para que Claude los estudie: /sportmodestate (patas, pies, odometria de Unitree), /lowstate (articulaciones, fuerza
de los pies), las ordenes, el joystick, el SLAM y las IMU. Las nubes van aparte con compactar.py.
    python3 ~/go2v2/diagnostico/crudo_chico.py                    (la ultima grabacion de ~/.go2_v2/bags)
    python3 ~/go2v2/diagnostico/crudo_chico.py CARPETA
Deja CARPETA/crudo_chico.bin.gz.000, .001, ... (pedazos de ~900 KB; la conexion no pasa archivos grandes).
Solo biblioteca de Python."""
import glob
import gzip
import os
import sqlite3
import struct
import sys

KB = 900
# topico -> 1 de cada N mensajes
CADA = {"/sportmodestate": 3, "/lf/sportmodestate": 1, "/lowstate": 10, "/api/sport/request": 1, "/joy": 1,
        "/cmd_vel": 1, "/state_estimation": 1, "/go2/vel_patas": 1, "/go2/vel_patas_slam": 1, "/go2/quieto": 1,
        "/go2/mapa_ok": 1, "/go2/imu_cuerpo": 5, "/utlidar/transformed_raw_imu": 2, "/utlidar/imu": 2,
        "/go2/fastlio_estado": 1, "/go2/patas_estado": 1, "/go2/autocalib_estado": 1, "/go2/sensores_estado": 1,
        "/go2/guardian_estado": 1}


def destino(carpeta):
    """04/11: las grabaciones de 'go2v2 grabar' son de root (las escribe el Docker): si no se puede escribir ahi, los
    pedazos van a ~/go2v2/diagnostico/NOMBRE/."""
    if os.access(carpeta, os.W_OK):
        return carpeta
    d = os.path.join(os.path.expanduser("~/go2v2/diagnostico"), os.path.basename(carpeta))
    os.makedirs(d, exist_ok=True)
    return d


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(os.path.expanduser("~/.go2_v2/bags/go2_*")),
                                                       key=os.path.getmtime)[-1]
    carpeta = os.path.expanduser(arg.rstrip("/"))
    db = sorted(f for f in glob.glob(os.path.join(carpeta, "*.db3")) if not os.path.basename(f).startswith("parte_"))[0]
    c = sqlite3.connect(db)
    top = {i: (n, t) for i, n, t in c.execute("select id, name, type from topics")}
    out = bytearray(b"CRUDO1")
    ids = {}
    for i, (n, t) in top.items():
        if n in CADA:
            ids[i] = len(ids)
            nb, tb = n.encode(), t.encode()
            out += b"T" + struct.pack("<BH", ids[i], len(nb)) + nb + struct.pack("<H", len(tb)) + tb
    k = {}
    for tid, ts, data in c.execute("select topic_id, timestamp, data from messages order by timestamp"):
        if tid not in ids:
            continue
        n = top[tid][0]
        k[n] = k.get(n, 0) + 1
        if (k[n] - 1) % CADA[n]:
            continue
        data = bytes(data)
        out += b"M" + struct.pack("<BqI", ids[tid], ts, len(data)) + data
    z = gzip.compress(bytes(out), 9)
    carpeta = destino(carpeta)
    for f in glob.glob(os.path.join(carpeta, "crudo_chico.bin.gz.*")):
        os.remove(f)
    tam = KB * 1000
    partes = 0
    for i in range(0, len(z), tam):
        with open(os.path.join(carpeta, "crudo_chico.bin.gz.%03d" % partes), "wb") as f:
            f.write(z[i:i + tam])
        partes += 1
    print("listo: %s -> %d pedazos (%.1f MB). Avisale a Claude" % (carpeta, partes, len(z) / 1e6))
    for n in sorted(k):
        print("  %6d  %s (1 de cada %d)" % (k[n], n, CADA[n]))


if __name__ == "__main__":
    main()
