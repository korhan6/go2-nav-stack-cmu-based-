#!/usr/bin/env bash
# 19/11: pone el firmware TRANSPONDER en el M5 (la base) del myCobot 280, TODO dentro de un contenedor desechable con la
# imagen go2v2 (no instala nada en Ubuntu). Antes guarda una COPIA del firmware que tiene ahora (el tuyo) para poder
# volver.
#   bash ~/go2v2/flashear_transponder.sh            (puerto auto)
#   bash ~/go2v2/flashear_transponder.sh /dev/ttyACM0
#   bash ~/go2v2/flashear_transponder.sh volver     (vuelve a poner TU firmware desde la copia)
# Transponder no oficial de 3110 (github.com/3110/mycobot-transponder), compatible con pymycobot. El Atom de la punta
# tiene que tener AtomMain 2.5 o mas nuevo (el de fabrica).
set -e
rojo() { printf "\033[1;31m%s\033[0m\n" "$*"; }
verde() { printf "\033[1;32m%s\033[0m\n" "$*"; }
amarillo() { printf "\033[1;33m%s\033[0m\n" "$*"; }

DIR="$HOME/.go2_v2/firmware"
mkdir -p "$DIR"
MODO=flashear
if [ "${1:-}" = "volver" ]; then MODO=volver; shift; fi
P="${1:-$(ls /dev/ttyUSB* /dev/ttyACM* 2>/dev/null | head -n1)}"
if [ -z "$P" ] || [ ! -e "$P" ]; then rojo "no veo el puerto del brazo (enchufa el USB al costado del M5)"; exit 1; fi
if docker ps --format '{{.Names}}' | grep -qx go2v2; then
  rojo "el stack esta corriendo y tiene el puerto ocupado: cerralo (Ctrl+C en 'go2v2 lanzar') y volve a correr esto"; exit 1
fi
amarillo "puerto: $P   (fuente de 12 V puesta; NO desenchufes nada mientras graba)"

correr() {
  docker run --rm -it --device="$P" -v "$DIR":/fw -e P="$P" -e PIP_DEFAULT_TIMEOUT=300 --entrypoint bash go2v2 -c "$1"
}

if [ "$MODO" = "volver" ]; then
  [ -f "$DIR/respaldo_mi_firmware.bin" ] || { rojo "no hay copia en $DIR/respaldo_mi_firmware.bin"; exit 1; }
  correr 'pip3 install -q --retries 20 -U pip setuptools wheel && pip3 install -q --retries 20 "esptool==4.8.1" && python3 -m esptool --chip esp32 --port $P --baud 460800 write_flash 0x0 /fw/respaldo_mi_firmware.bin'
  verde "listo: el M5 tiene otra vez TU firmware"
  exit 0
fi

correr '
set -e
# el pip de Ubuntu 22.04 (22.0) no lee la metadata de las esptool nuevas y se queda probando versiones para siempre
pip3 install -q --retries 20 -U pip setuptools wheel
pip3 install -q --retries 20 "esptool==4.8.1" platformio
cd /fw
if [ ! -f respaldo_mi_firmware.bin ]; then
  echo ">> 1/3 copiando TU firmware actual (4 MB, ~1 min) a ~/.go2_v2/firmware/respaldo_mi_firmware.bin"
  python3 -m esptool --chip esp32 --port $P --baud 460800 read_flash 0x0 0x400000 respaldo_mi_firmware.bin
else
  echo ">> 1/3 ya habia copia de tu firmware: no la piso"
fi
echo ">> 2/3 bajando y compilando el Transponder (la primera vez baja ~300 MB de herramientas del ESP32)"
[ -d mycobot-transponder ] || git clone --depth 1 https://github.com/3110/mycobot-transponder
cd mycobot-transponder
# el proyecto es de 2021 y no fija versiones: con el framework de hoy (Arduino-ESP32 3.x) no compila. Las de su epoca:
sed -i -E "s/^platform = espressif32.*/platform = espressif32@3.5.0/; s/^upload_speed = .*/upload_speed = 460800/; s/^    M5Stack$/    m5stack\/M5Stack@0.3.9/" platformio.ini
grep -E "^platform|^upload_speed|M5Stack" platformio.ini
rm -rf .pio
export PLATFORMIO_CORE_DIR=/fw/.platformio
echo ">> 3/3 grabando en $P"
pio run -e m5stack-basic -t upload --upload-port $P
echo ">> probando con pymycobot..."
sleep 4
python3 - <<EOF
import os, time
from pymycobot import MyCobot280
mc = MyCobot280(os.environ["P"], "115200")
time.sleep(3)
print("version de la base:", mc.get_system_version() if hasattr(mc, "get_system_version") else "?")
print("atom conectado:", mc.is_controller_connected())
print("angulos:", mc.get_angles())
EOF
'
verde "listo. Si 'angulos' dio 6 numeros: go2v2 lanzar brazo:=true ...  Para volver a tu firmware: bash ~/go2v2/flashear_transponder.sh volver"
