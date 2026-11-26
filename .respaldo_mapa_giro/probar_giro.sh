#!/usr/bin/env bash
# 01/11 noche: prueba arreglos del "se corre en el mapa al girar en el sitio" SOBRE TUS GRABACIONES (grabar_giro.sh), sin
# el perro: el SLAM de verdad (go2v2 reprocesar) con cada variante, y la linea GIRO EN EL SITIO de cada una. ~1 min por
# variante y grabacion. Deja el resumen en ~/go2v2/diagnostico/probar_giro_HORA.txt (Claude lo lee de ahi).
#   bash ~/go2v2/diagnostico/probar_giro.sh [giro_XXXX ...]
set -u
G2="$HOME/go2v2/go2v2"
grabs=("$@")
[ ${#grabs[@]} -gt 0 ] || grabs=(giro_20261101_170757 giro_20261101_170927)
out="$HOME/go2v2/diagnostico/probar_giro_$(date +%H%M%S).txt"
log="$HOME/go2v2/diagnostico/probar_giro_ultimo.log"
: > "$log"
variantes=(
  "como_ahora|"
  "patas_fuertes|vel_sigma0:=0.02 vel_k:=0.05"
  "menos_acelerometro|acc_cov:=2.0"
  "patas_fuertes+menos_acel|vel_sigma0:=0.02 vel_k:=0.05 acc_cov:=2.0"
  "imu_del_cuerpo|imu:=cuerpo"
  "sin_patas|vel_patas:=false"
)
if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx go2v2; then
  echo "OJO: la v2 esta lanzada. Para que el reproceso no compita por la CPU: go2v2 detener (y despues esto otra vez)"
  exit 1
fi
n=$(( ${#grabs[@]} * ${#variantes[@]} ))
echo "probando $n variantes (~1 min cada una, ~$n min en total). Resumen: $out"
echo "# probar_giro $(date)" > "$out"
k=0
for g in "${grabs[@]}"; do
  if [ ! -d "$HOME/.go2_v2/bags/$g" ]; then echo "no esta $HOME/.go2_v2/bags/$g" | tee -a "$out"; continue; fi
  for v in "${variantes[@]}"; do
    k=$((k + 1))
    nombre="${v%%|*}"
    args="rviz:=false calib_perro:=true ${v#*|}"
    et=""
    for a in $args; do et="${et}_${a//:=/-}"; done
    echo "[$k/$n] $g  $nombre"
    "$G2" reprocesar "$g" $args >> "$log" 2>&1
    L="$HOME/.go2_v2/reproceso/${g}${et}/launch.log"
    {
      echo "=== $g | $nombre | $args"
      if [ -f "$L" ]; then
        grep -a "GIRO EN EL SITIO" "$L" | sed 's/.*GIRO EN EL SITIO/GIRO/'
        echo "    (cortes 'no coinciden': $(grep -ac 'no coinciden' "$L"); errores: $(grep -acE 'ERROR|Traceback|terminate' "$L"))"
      else
        echo "    no hay $L"
      fi
    } >> "$out"
  done
done
echo "listo. Avisale a Claude: $out"
cat "$out"
