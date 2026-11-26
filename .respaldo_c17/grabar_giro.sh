#!/usr/bin/env bash
# 01/11 tarde (6): el SLAM gira ~21 % de MAS que la IMU del cuerpo cuando el perro gira en el sitio (las dos IMU coinciden):
# lo agrega el encaje de la nube. Esto graba CRUDO (la nube del L1 con la hora de cada punto, su IMU, la del cuerpo, lo que
# le llega a FAST-LIO y su pose, y la odometria propia de Unitree) y lo deja en ~/go2v2/diagnostico/ para Claude.
#   bash ~/go2v2/diagnostico/grabar_giro.sh [segundos]       (con la v2 lanzada; por defecto 40 s)
set -u
s="${1:-40}"
if ! docker ps --format '{{.Names}}' 2>/dev/null | grep -qx go2v2; then
  echo "la v2 no esta lanzada: 'go2v2 lanzar' primero (perro parado y quieto al arrancar)"
  exit 1
fi
n="giro_$(date +%Y%m%d_%H%M%S)"
echo ""
echo "  Grabo $s s. Cuando diga GRABANDO: GIRA EL PERRO EN EL SITIO con el control,"
echo "  2 vueltas para un lado (despacio), quieto 3 s, 1 vuelta para el otro, y quieto hasta el final."
sleep 3
echo "  GRABANDO..."
docker exec -e GO2V2_SILENCIO=1 go2v2 /entrypoint.sh timeout -s INT "$s" ros2 bag record -o "/root/.go2_v2/bags/$n" \
  /utlidar/cloud /utlidar/imu /utlidar/cloud_deskewed /utlidar/robot_odom /lowstate /sportmodestate /lf/sportmodestate \
  /utlidar/transformed_cloud /utlidar/transformed_raw_imu /state_estimation /go2/vel_patas_slam /go2/quieto /go2/mapa_ok \
  /go2/fastlio_estado /api/sport/request >/dev/null 2>&1
sleep 2
echo "  listo, copio..."
if cp -r "$HOME/.go2_v2/bags/$n" "$HOME/go2v2/diagnostico/" 2>/dev/null; then
  du -sh "$HOME/go2v2/diagnostico/$n"
  echo "  avisale a Claude: ~/go2v2/diagnostico/$n"
else
  echo "  no pude copiar $HOME/.go2_v2/bags/$n (copialo a mano a ~/go2v2/diagnostico/)"
fi
