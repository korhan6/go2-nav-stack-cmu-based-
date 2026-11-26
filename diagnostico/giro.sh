#!/usr/bin/env bash
# 01/11 tarde (4): "giro el perro en su sitio y en RViz se corre en circulo": de quien es el circulo, del SLAM o del perro.
# Compara el SLAM con la odometria propia de Unitree (patas + IMU del cuerpo) mientras lo giras (prueba_giro.py).
#   bash ~/go2v2/diagnostico/giro.sh [segundos]      (con la v2 lanzada: 'go2v2 lanzar'; por defecto 40 s)
set -u
if ! docker ps --format '{{.Names}}' 2>/dev/null | grep -qx go2v2; then
  echo "la v2 no esta lanzada: 'go2v2 lanzar' primero (perro parado y quieto al arrancar)"
  exit 1
fi
docker exec -it -e GO2V2_SILENCIO=1 go2v2 /entrypoint.sh python3 /ws/src/go2_v2/go2_v2/prueba_giro.py "${1:-40}"
ult="$(ls -1t "$HOME"/.go2_v2/diagnostico/giro_*.csv 2>/dev/null | head -n 1)"
if [ -n "$ult" ]; then
  cp "$ult" "$HOME/go2v2/diagnostico/" && echo "copiado a ~/go2v2/diagnostico/$(basename "$ult"): avisale a Claude"
fi
