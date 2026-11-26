#!/usr/bin/env python3
"""31/10 16:30: 'go2v2 rviz-prueba [segundos] [veces] [variantes...]'. RViz quedaba NEGRO con 'Could not load display config: Invalid argument' (una
excepcion al cargar el .rviz corta la carga: no arranca el dibujo). Esto abre RViz unos segundos con variantes del
.rviz (sin la herramienta Goalpoint, sin la vista, sin el panel de teleop, solo la grilla...) y dice cual carga bien.
Deja el resultado en ~/.go2_v2/rviz_prueba.txt (para Claude). No toca el .rviz de verdad."""
import copy
import os
import subprocess
import sys
import time

import yaml

RVIZ = "/ws/src/go2_v2/rviz"
SAL = os.path.expanduser("~/.go2_v2/rviz_prueba.txt")
SEG = float(sys.argv[1]) if len(sys.argv) > 1 else 9.0
VECES = int(sys.argv[2]) if len(sys.argv) > 2 else 3          # 31/10: falla A VECES (una carrera): repetir
VARIANTES = sys.argv[3:]                                        # por defecto todas


def variantes():
    base = yaml.safe_load(open(os.path.join(RVIZ, "go2_rutas.rviz")))
    V = [("go2_rutas.rviz tal cual", None), ("go2_rutas.rviz releido", base)]

    def v(nombre, f):
        d = copy.deepcopy(base)
        f(d)
        V.append((nombre, d))
    vm = "Visualization Manager"
    v("sin la herramienta Goalpoint",
      lambda d: d[vm].__setitem__("Tools", [t for t in d[vm]["Tools"] if "Goalpoint" not in t["Class"]]))
    v("solo la herramienta MoveCamera", lambda d: d[vm].__setitem__("Tools", [{"Class": "rviz_default_plugins/MoveCamera"}]))
    v("sin la vista (Views)", lambda d: d[vm].pop("Views", None))
    v("sin el panel Teleop", lambda d: d.__setitem__("Panels", [p for p in d["Panels"] if "eleop" not in p["Class"]]))
    v("sin MapaHD", lambda d: d[vm].__setitem__("Displays", [x for x in d[vm]["Displays"] if x.get("Name") != "MapaHD"]))
    v("sin las Image", lambda d: d[vm].__setitem__("Displays", [x for x in d[vm]["Displays"]
                                                                  if "Image" not in x.get("Class", "")]))
    v("solo la grilla (minimo)", lambda d: (d[vm].__setitem__("Displays", d[vm]["Displays"][:1]),
                                            d[vm].__setitem__("Tools", [{"Class": "rviz_default_plugins/MoveCamera"}])))
    try:
        V.append(("go2_local.rviz", yaml.safe_load(open(os.path.join(RVIZ, "go2_local.rviz")))))
    except OSError:
        pass
    return V


def probar(nombre, d, i):
    ruta = "/tmp/rviz_prueba_%d.rviz" % i
    if d is None:
        ruta = os.path.join(RVIZ, "go2_rutas.rviz")
    else:
        with open(ruta, "w") as f:
            yaml.safe_dump(d, f, default_flow_style=False, sort_keys=False)
    t0 = time.time()
    try:
        p = subprocess.run(["timeout", "-s", "INT", str(SEG), "rviz2", "-d", ruta], capture_output=True, text=True,
                           timeout=SEG + 15)
        log = p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        log = (e.stdout or "") + (e.stderr or "") if isinstance(e.stdout, str) else "timeout"
    malo = [l for l in log.splitlines() if "Could not load display config" in l or "terminate called" in l
            or "Segmentation" in l]
    otros = [l for l in log.splitlines() if ("ERROR" in l or "error" in l) and l not in malo][:6]
    return ("FALLA" if malo else "ok"), malo, otros, time.time() - t0


def main():
    L = ["rviz-prueba %s (cada variante %.0f s, %d veces)" % (time.strftime("%Y-%m-%d %H:%M:%S"), SEG, VECES)]
    print(L[0], flush=True)
    for i, (nombre, d) in enumerate(variantes()):
        if VARIANTES and not any(v in nombre for v in VARIANTES):
            continue
        fallas, detalle = 0, []
        for k in range(VECES):
            r, malo, otros, dt = probar(nombre, d, i)
            if r != "ok":
                fallas += 1
                detalle = malo
        L.append("%-6s %s  (%d de %d fallaron)" % ("FALLA" if fallas else "ok", nombre, fallas, VECES))
        for l in detalle:
            L.append("        " + l.strip()[:300])
        print("\n".join(L[-1 - len(detalle):]), flush=True)
    os.makedirs(os.path.dirname(SAL), exist_ok=True)
    with open(SAL, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\nlisto: %s (avisale a Claude)" % SAL)


if __name__ == "__main__":
    main()
