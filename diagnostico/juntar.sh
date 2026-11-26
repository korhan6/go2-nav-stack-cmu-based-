#!/usr/bin/env bash
# Junta lo necesario para ver por que la ruta (A*) quiere atravesar una pared. Lo deja en ~/go2v2/diagnostico/pared_FECHA
#   bash ~/go2v2/diagnostico/juntar.sh          (mejor con la v2 todavia lanzada: guarda tambien la grilla del A*)
set -u
D="$HOME/.go2_v2"
S="$HOME/go2v2/diagnostico/pared_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$S"
echo "-> $S"

# 1. la grilla del A* de AHORA (si la v2 esta lanzada) y el log
if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx go2v2; then
  docker exec go2v2 /entrypoint.sh ros2 service call /go2/guardar_grilla std_srvs/srv/Trigger "{}" >/dev/null 2>&1 \
    && sleep 1 && cp "$D/mapas/grilla_ultima.npz" "$S/" 2>/dev/null && echo "   grilla del A*: ok"
  docker logs go2v2 > "$S/log.txt" 2>&1 && echo "   log: ok ($(wc -l < "$S/log.txt") lineas)"
  docker exec go2v2 /entrypoint.sh bash -c 'for t in /go2/planlocal_estado /go2/guardian_estado /go2/metas_estado /go2/terreno_estado; do echo "== $t"; timeout 3 ros2 topic echo --once $t 2>/dev/null; done' > "$S/estado.txt" 2>&1 \
    && echo "   estado: ok"
else
  echo "   (la v2 no esta lanzada: sin grilla ni log; si tienes el log de la terminal, copialo a $S/log.txt)"
fi

# 2. las fotos de lo que vio el A* (las 10 ultimas)
mkdir -p "$S/rutas"
ls -1t "$D"/rutas/ruta_*.png 2>/dev/null | head -n 10 | while read -r f; do cp "$f" "$S/rutas/"; done
echo "   fotos de rutas: $(ls "$S/rutas" | wc -l)"

# 3. la sesion cruda de ahora (cada nube del L1 + la pose del SLAM: con esto se reproduce todo en simulacion)
ult="$(ls -1dt "$D"/sesiones/*/ 2>/dev/null | head -n 1)"
if [ -n "$ult" ]; then
  tam=$(du -sm "$ult" | cut -f1)
  if [ "$tam" -lt 1500 ]; then
    cp -r "$ult" "$S/sesion" && echo "   sesion $(basename "$ult"): ${tam} MB"
  else
    mkdir -p "$S/sesion"
    cp "$ult"/*.json "$S/sesion/" 2>/dev/null
    ls -1t "$ult"/trozo_*.npz | head -n 40 | while read -r f; do cp "$f" "$S/sesion/"; done
    echo "   sesion $(basename "$ult"): ${tam} MB, copio solo los ultimos trozos"
  fi
fi

# 4. calibraciones
cp "$D"/calib_lidar*.yaml "$D"/huella.yaml "$D"/autocalib*.yaml "$S/" 2>/dev/null
echo "listo: $(du -sh "$S" | cut -f1). Avisale a Claude"
