#!/usr/bin/env bash
# 01/11 tarde (6): el perro gira en el sitio y el SLAM se corre en circulo. Esto graba CRUDO (la nube del L1, su IMU, la
# del cuerpo, las patas, lo que le llega a FAST-LIO y su pose) en ~/.go2_v2/bags/giro_FECHA.
# 01/11 noche: la grabacion tiene que EMPEZAR CON EL PERRO QUIETO unos segundos: el SLAM del reproceso arranca con lo
# primero que ve y si el perro ya esta girando toma ese giro como "sesgo del giro" (las de las 17:07 y 17:09 no sirvieron
# por eso). Ahora te va diciendo que hacer con cuenta regresiva y AL TERMINAR prueba sola los arreglos sobre esta grabacion
# (apaga la v2, ~7 min, sin el perro) y junta los resultados para Claude.
#   bash ~/go2v2/diagnostico/grabar_giro.sh            (con la v2 lanzada y el perro DE PIE y quieto)
#   bash ~/go2v2/diagnostico/grabar_giro.sh --solo-grabar
set -u
solo=0
[ "${1:-}" = "--solo-grabar" ] && solo=1
if ! docker ps --format '{{.Names}}' 2>/dev/null | grep -qx go2v2; then
  echo "la v2 no esta lanzada: 'go2v2 lanzar' primero (perro DE PIE y quieto al arrancar)"
  exit 1
fi
s=62
n="giro_$(date +%Y%m%d_%H%M%S)"
echo ""
echo "  Graba $s s. El perro DE PIE, con ~1 m libre alrededor. Hace lo que diga la pantalla (con el control):"
echo "    QUIETO 10 s  ->  2 vueltas DESPACIO para un lado  ->  QUIETO 5 s  ->  1 vuelta para el otro  ->  QUIETO"
read -r -p "  listo? [s/N] " r
[ "$r" = "s" ] || [ "$r" = "S" ] || exit 0
docker exec -e GO2V2_SILENCIO=1 go2v2 /entrypoint.sh timeout -s INT "$s" ros2 bag record -o "/root/.go2_v2/bags/$n" \
  /utlidar/cloud /utlidar/imu /utlidar/cloud_deskewed /utlidar/robot_odom /lowstate /sportmodestate /lf/sportmodestate \
  /utlidar/transformed_cloud /utlidar/transformed_raw_imu /state_estimation /go2/vel_patas_slam /go2/quieto /go2/mapa_ok \
  /go2/fastlio_estado /api/sport/request >/dev/null 2>&1 &
grab=$!
sleep 2                                            # que arranque la grabacion
cuenta() {   # cuenta MENSAJE SEGUNDOS
  local i
  for ((i = $2; i > 0; i--)); do printf "\r  %-62s %3d s " "$1" "$i"; sleep 1; done
  printf "\r%-80s\r" ""
}
cuenta "QUIETO, no lo toques" 10
cuenta ">>> GIRA: 2 vueltas DESPACIO para un lado" 25
cuenta "QUIETO" 5
cuenta ">>> GIRA: 1 vuelta para el OTRO lado" 13
cuenta "QUIETO hasta el final" 6
wait "$grab" 2>/dev/null
sleep 2
if [ ! -d "$HOME/.go2_v2/bags/$n" ]; then
  echo "  no se grabo nada ($HOME/.go2_v2/bags/$n no existe)"
  exit 1
fi
echo "  grabado: $n ($(du -sh "$HOME/.go2_v2/bags/$n" 2>/dev/null | cut -f1))"
if [ "$solo" = 1 ]; then
  echo "  para probar: go2v2 detener; bash ~/go2v2/diagnostico/probar_giro.sh $n"
  exit 0
fi
echo "  ahora apago la v2 y pruebo los arreglos sobre esta grabacion (~7 min, el perro ya no hace falta)"
"$HOME/go2v2/go2v2" detener
bash "$HOME/go2v2/diagnostico/probar_giro.sh" "$n"
