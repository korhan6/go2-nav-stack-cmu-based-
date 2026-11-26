#!/usr/bin/env python3
"""19/11 go2_brazo: proceso aparte que corre YOLO (ultralytics) en su propio entorno (/opt/yolo, ver el Dockerfile),
asi torch / numpy nuevo / opencv de pip no tocan el python del ROS.

Protocolo por stdin / stdout (lo usa brazo_vision.DetectorYolo):
  entra:  4 bytes (big endian) con el largo + la imagen JPEG
  sale:   una linea JSON {"ok": true, "ms": 12.3, "dets": [[clase, conf, x1, y1, x2, y2], ...]}
Primera linea al arrancar: {"listo": true, "modelo": "...", "dispositivo": "cpu|cuda"}.
"""
import json
import os
import struct
import sys
import time


def main():
    modelo = sys.argv[1] if len(sys.argv) > 1 else "/opt/yolo/yolo11n.pt"
    conf = float(sys.argv[2]) if len(sys.argv) > 2 else 0.35
    import numpy as np
    import cv2
    from ultralytics import YOLO
    try:
        import torch
        disp = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        disp = "cpu"
    red = YOLO(modelo)
    red.predict(np.zeros((480, 640, 3), np.uint8), verbose=False, device=disp)      # calentar
    sal = sys.stdout
    sal.write(json.dumps({"listo": True, "modelo": os.path.basename(modelo), "dispositivo": disp}) + "\n")
    sal.flush()
    ent = sys.stdin.buffer
    while True:
        cab = ent.read(4)
        if len(cab) < 4:
            return 0
        n = struct.unpack(">I", cab)[0]
        buf = ent.read(n)
        if len(buf) < n:
            return 0
        t0 = time.perf_counter()
        img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
        dets = []
        if img is not None:
            r = red.predict(img, verbose=False, conf=conf, device=disp)[0]
            nombres = r.names
            for b in r.boxes:
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
                dets.append([nombres[int(b.cls[0])], round(float(b.conf[0]), 3),
                             round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)])
        sal.write(json.dumps({"ok": True, "ms": round((time.perf_counter() - t0) * 1000.0, 1), "dets": dets}) + "\n")
        sal.flush()


if __name__ == "__main__":
    sys.exit(main())
