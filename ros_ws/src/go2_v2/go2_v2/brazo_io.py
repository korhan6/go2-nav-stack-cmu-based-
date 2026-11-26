"""19/11 go2_brazo: conexion con el myCobot 280 (pymycobot) y un myCobot simulado. Sin ROS.
Copiado de ~/mycobot_quest_ros2/src/mycobot_quest/mycobot_quest/cobot_io.py (el de la teleoperacion con las Quest,
probado con tu brazo), con el LED (set_color) y el comando en grados.


Versiones:
- 280 M5 / Arduino: USB al PC  -> connection: serial, port /dev/ttyUSB0 (o ttyACM0), baud 115200
- 280 Pi:  el brazo lleva su propia Raspberry. Dos opciones:
           a) correr en la Pi el servidor oficial (pymycobot/demo/Server_280.py) y aquí
              connection: socket, host <IP de la Pi>, netport 9000
           b) correr este nodo en la misma Pi: serial /dev/ttyAMA0 a 1000000
- 280 Jetson Nano: serial /dev/ttyTHS1 a 1000000 (en la Jetson) o socket
"""

from __future__ import annotations

import math
import threading
import time
from typing import List, Optional, Sequence

import numpy as np

# Límites de pymycobot para el 280 (grados). Se recorta con un margen para que la librería
# nunca lance excepción por "ángulo fuera de rango".
ANGLE_MIN = np.array([-168.0, -135.0, -150.0, -145.0, -155.0, -180.0])
ANGLE_MAX = np.array([168.0, 135.0, 150.0, 145.0, 160.0, 180.0])
MARGIN_DEG = 2.0


def clamp_deg(angles_deg: Sequence[float]) -> List[float]:
    a = np.clip(np.asarray(angles_deg, float), ANGLE_MIN + MARGIN_DEG, ANGLE_MAX - MARGIN_DEG)
    return [round(float(x), 2) for x in a]


class FakeCobot:
    """myCobot simulado: cada articulación va al objetivo a una velocidad proporcional a 'speed'."""

    def __init__(self, start_deg=(0, 0, 0, 0, 0, 0)):
        self.q = np.asarray(start_deg, float)
        self.target = self.q.copy()
        self.speed = 50
        self.gripper = 100
        self.powered = True
        self._t = time.monotonic()
        self.sent = 0

    def _advance(self):
        now = time.monotonic()
        dt, self._t = now - self._t, now
        vmax = 3.6 * self.speed                 # ~ grados/s (speed 100 ≈ 360°/s de tope)
        self.q += np.clip(self.target - self.q, -vmax * dt, vmax * dt)

    def send_angles(self, angles, speed, _async=False):
        self._advance()
        self.target = np.asarray(angles, float)
        self.speed = speed
        self.sent += 1
        return 1

    def get_angles(self):
        self._advance()
        return [round(float(v), 2) for v in self.q]

    def set_gripper_value(self, value, speed, gripper_type=None, is_torque=None):
        self.gripper = int(value)
        return 1

    def set_fresh_mode(self, mode):
        return 1

    def power_on(self):
        self.powered = True

    def release_all_servos(self, data=None):
        self.powered = False

    def focus_all_servos(self):
        self.powered = True

    def stop(self):
        self._advance()
        self.target = self.q.copy()

    def set_color(self, r, g, b):
        self.color = (r, g, b)
        return 1


def connect(connection: str, port: str = "/dev/ttyUSB0", baud: int = 115200, host: str = "", netport: int = 9000):
    if connection == "fake":
        return FakeCobot()
    if connection == "serial":
        from pymycobot import MyCobot280
        return MyCobot280(port, str(baud))
    if connection == "socket":
        from pymycobot import MyCobot280Socket
        return MyCobot280Socket(host, int(netport))
    raise ValueError(f"connection desconocida: {connection} (serial | socket | fake)")


class CobotWorker:
    """Hilo único dueño del puerto serie: el myCobot no tolera comandos de varios hilos a la vez.
    - Manda el ÚLTIMO objetivo (descarta los intermedios) a rate_hz como máximo.
    - Lee los ángulos cada 1/state_hz.
    - La pinza sólo se manda cuando cambia de verdad (el bus es lento)."""

    def __init__(self, arm, speed: int = 60, rate_hz: float = 15.0, state_hz: float = 10.0,
                 gripper_enabled: bool = True, gripper_open: int = 100, gripper_closed: int = 0,
                 gripper_type: Optional[int] = None, fresh_mode: bool = True, on_state=None, on_error=None):
        self.arm = arm
        self.speed = int(np.clip(speed, 1, 100))
        self.period = 1.0 / rate_hz
        self.state_period = 1.0 / state_hz
        self.gripper_enabled = gripper_enabled
        self.g_open, self.g_closed, self.g_type = gripper_open, gripper_closed, gripper_type
        self.on_state = on_state or (lambda deg: None)
        self.on_error = on_error or (lambda msg: None)
        self._lock = threading.Lock()
        self._target: Optional[List[float]] = None
        self._target_speed: Optional[int] = None
        self._grip: Optional[int] = None
        self._grip_sent: Optional[int] = None
        self._cmd: Optional[str] = None
        self._led = None
        self._led_sent = None
        self.t_estado = 0.0
        self._stop = False
        self.last_deg: Optional[List[float]] = None
        self.sent = 0
        if fresh_mode:
            try:
                arm.set_fresh_mode(1)   # ejecutar siempre el comando más nuevo (clave para teleoperar)
            except Exception as e:
                self.on_error(f"set_fresh_mode no disponible: {e}")
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    # ---------------------------------------------------------------- API
    def set_target_rad(self, q_rad: Sequence[float], speed: Optional[int] = None):
        with self._lock:
            self._target = clamp_deg(np.degrees(np.asarray(q_rad, float)))
            self._target_speed = speed

    def set_target_deg(self, q_deg: Sequence[float], speed: Optional[int] = None):
        with self._lock:
            self._target = clamp_deg(q_deg)
            self._target_speed = speed

    def set_led(self, rgb):
        with self._lock:
            self._led = tuple(int(v) for v in rgb)

    def set_gripper(self, closed_fraction: float):
        v = self.g_open + (self.g_closed - self.g_open) * float(np.clip(closed_fraction, 0.0, 1.0))
        v = int(round(v / 5.0) * 5)            # cuantizado: evita inundar el bus
        with self._lock:
            self._grip = v

    def command(self, cmd: str):
        with self._lock:
            self._cmd = cmd

    def close(self):
        self._stop = True
        self.thread.join(timeout=2.0)

    # ---------------------------------------------------------------- hilo
    def _loop(self):
        t_state = 0.0
        while not self._stop:
            t0 = time.monotonic()
            with self._lock:
                target, speed, self._target = self._target, self._target_speed, None
                grip, cmd, self._cmd = self._grip, self._cmd, None
                led = self._led
            try:
                if cmd == "stop":
                    self.arm.stop()
                elif cmd == "release":
                    self.arm.release_all_servos()
                elif cmd in ("power_on", "focus"):
                    self.arm.power_on() if cmd == "power_on" else self.arm.focus_all_servos()
                if target is not None:
                    self.arm.send_angles(target, int(speed or self.speed))
                    self.sent += 1
                if self.gripper_enabled and grip is not None and grip != self._grip_sent:
                    if self.g_type is None:
                        self.arm.set_gripper_value(grip, 80)
                    else:
                        self.arm.set_gripper_value(grip, 80, self.g_type)
                    self._grip_sent = grip
                if led is not None and led != self._led_sent and hasattr(self.arm, "set_color"):
                    try:
                        self.arm.set_color(*led)      # la matriz de LED del Atom (280 M5)
                    except Exception:
                        pass
                    self._led_sent = led
                if t0 - t_state >= self.state_period:
                    t_state = t0
                    deg = self.arm.get_angles()
                    if isinstance(deg, (list, tuple)) and len(deg) == 6 and all(isinstance(v, (int, float)) for v in deg):
                        self.last_deg = [float(v) for v in deg]
                        self.t_estado = time.monotonic()
                        self.on_state(self.last_deg)
            except Exception as e:   # un fallo de bus no debe tumbar el nodo
                self.on_error(f"error de comunicación con el myCobot: {e}")
                time.sleep(0.2)
            time.sleep(max(0.0, self.period - (time.monotonic() - t0)))


def deg_to_rad(deg: Sequence[float]) -> List[float]:
    return [math.radians(v) for v in deg]
