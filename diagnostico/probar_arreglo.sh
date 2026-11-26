#!/usr/bin/env bash
# 04/11 noche: copia de probar_giro.sh para el arreglo de las patas en FAST-LIO (go2.vel_solo_traslacion; necesita el
# FAST-LIO nuevo: 'go2v2 instalar'). Funciona con cualquier grabacion ('go2v2 grabar' o grabar_giro.sh):
#   bash ~/go2v2/diagnostico/probar_arreglo.sh go2_20261104_224843
# 01/11 noche: prueba arreglos del "se corre en el mapa al girar en el sitio" SOBRE UNA GRABACION (grabar_giro.sh), sin
# el perro: el SLAM de verdad (go2v2 reprocesar) con cada variante, y la linea GIRO EN EL SITIO de cada una. ~90 s por
# variante. Deja el resumen en ~/go2v2/diagnostico/probar_giro_HORA.txt y lo de cada reproceso en
# ~/go2v2/diagnostico/reproceso/ (traer_reproceso.py) para Claude.
#   bash ~/go2v2/diagnostico/probar_giro.sh [giro_XXXX]      (sin nombre: la grabacion giro_ mas nueva)
# 01/11 noche: cada variante dice si VALE: si el SLAM arranco con el perro ya moviendose toma ese giro como sesgo y la
# prueba no sirve (las grabaciones de las 17:07 y 17:09: sesgo 0.26 rad/s).
set -u
G2="$HOME/go2v2/go2v2"
g="${1:-}"
[ -n "$g" ] || g="$(ls -1td "$HOME"/.go2_v2/bags/*/ 2>/dev/null | head -n 1 | xargs -r basename)"
if [ -z "$g" ] || [ ! -d "$HOME/.go2_v2/bags/$g" ]; then
  echo "no hay grabacion '$g' en $HOME/.go2_v2/bags (grabar_giro.sh primero)"
  exit 1
fi
out="$HOME/go2v2/diagnostico/probar_arreglo_$(date +%H%M%S).txt"
log="$HOME/go2v2/diagnostico/probar_giro_ultimo.log"
: > "$log"
variantes=(
  "arreglo|"
  "como_antes|solo_tras:=false"
  "sin_patas|vel_patas:=false"
)
if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx go2v2; then
  echo "OJO: la v2 esta lanzada. Para que el reproceso no compita por la CPU: go2v2 detener (y despues esto otra vez)"
  exit 1
fi
n=${#variantes[@]}
echo "probando $n variantes sobre $g (~90 s cada una, ~8 min en total). Resumen: $out"
echo "# probar_giro $g $(date)" > "$out"
k=0
for v in "${variantes[@]}"; do
  k=$((k + 1))
  nombre="${v%%|*}"
  args="rviz:=false calib_perro:=true ${v#*|}"
  et=""
  for a in $args; do et="${et}_${a//:=/-}"; done
  echo "[$k/$n] $nombre"
  "$G2" reprocesar "$g" $args >> "$log" 2>&1
  C="$HOME/.go2_v2/reproceso/${g}${et}"
  {
    echo "=== $nombre | $args"
    if [ -f "$C/launch.log" ]; then
      python3 "$HOME/go2v2/diagnostico/traer_reproceso.py" --vale "$C"
      grep -a "GIRO EN EL SITIO" "$C/launch.log" | sed 's/.*GIRO EN EL SITIO/GIRO/'
      echo "    (cortes 'no coinciden': $(grep -ac 'no coinciden' "$C/launch.log"))"
    else
      echo "    no hay $C/launch.log"
    fi
  } >> "$out"
done
cat "$out"
echo ""
python3 "$HOME/go2v2/diagnostico/traer_reproceso.py" "$g"
echo "listo. Avisale a Claude: $out"
