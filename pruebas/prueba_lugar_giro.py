"""10/11: en el marco de una puerta con la meta ATRAS: no gira para un lado y para el otro (compromiso) y busca lugar
para girar (reversa hacia el cuarto, o adelante si el cuarto esta del otro lado)."""
import math, os, sys
import numpy as np
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "..", "ros_ws", "src", "go2_v2"))
from go2_v2 import planlocal as PL  # noqa: E402

def pared(x0, y0, x1, y1, paso=0.03):
    n = max(2, int(math.hypot(x1 - x0, y1 - y0) / paso))
    t = np.linspace(0, 1, n)
    return np.c_[x0 + t * (x1 - x0), y0 + t * (y1 - y0)]

# pared en x = 0 con una puerta de 62 cm (y -0.31..0.31); cuarto en x < 0 (abierto), pasillo de 1 m en x > 0
obs = np.vstack([pared(0, 0.31, 0, 3), pared(0, -3, 0, -0.31), pared(0.05, 0.31, 0.05, 3), pared(0.05, -3, 0.05, -0.31),
                 pared(1.0, -3, 1.0, 3)])
fallas = 0
def ok(c, txt):
    global fallas
    print(("ok   " if c else "FALLA ") + txt)
    fallas += 0 if c else 1

# 1) el perro con el centro en la puerta mirando al pasillo (+x), meta atras en el cuarto
pl = PL.PlanLocal(holgura_min=0.05)
sx = pl.sensor_x
cx, cy, yaw = 0.0, 0.0, 0.0
x, y = cx + sx, cy
ruta = np.array([[cx, cy], [-1.0, 0.0], [-2.5, 0.0]])
L = pl.buscar_lugar_giro(x, y, yaw, obs, -2.5, 0.0, ruta)
print("   lugar:", L)
ok(L is not None and -0.9 < L["d"] < -0.2, "puerta, meta atras en el cuarto: va en REVERSA al cuarto (d %s)" % (L and L["d"]))
# 2) mirando al cuarto (-x... yaw pi) y la meta en el pasillo... el pasillo de 1 m no deja girar: tambien al cuarto (adelante)
L2 = pl.buscar_lugar_giro(cx + sx * math.cos(math.pi), cy, math.pi, obs, 0.5, 2.5, np.array([[0, 0], [0.5, 0.5], [0.5, 2.5]]))
print("   lugar 2:", L2)
ok(L2 is not None and L2["d"] < -0.2, "mirando al cuarto, meta en el pasillo (95 cm, el giro cabe): REVERSA al pasillo (d %s)" % (L2 and L2["d"]))
# 3) en el medio del cuarto el giro ya cabe: d chico
L3 = pl.buscar_lugar_giro(-1.5 + sx, 0, 0.0, obs, -2.5, 0.0, None)
ok(L3 is not None and abs(L3["d"]) <= 0.06, "en el cuarto abierto: ya cabe ahi (d %s)" % (L3 and L3["d"]))
# 4) encerrado (caja de 75 x 40): None
caja = np.vstack([pared(-0.4, -0.21, 0.4, -0.21), pared(-0.4, 0.21, 0.4, 0.21), pared(-0.4, -0.21, -0.4, 0.21), pared(0.4, -0.21, 0.4, 0.21)])
ok(pl.buscar_lugar_giro(sx, 0, 0.0, caja, -2, 0, None) is None, "encerrado: no inventa lugar")
# 5) COMPROMISO: lugar abierto, meta atras un poco a la DERECHA (normalmente gira a la derecha). Si viene girando a la
#    IZQUIERDA (compromiso), sigue a la izquierda; sin compromiso, a la derecha
abierto = np.vstack([pared(-3, -3, 3, -3), pared(-3, 3, 3, 3)])
pl = PL.PlanLocal(holgura_min=0.05)
r = pl.calcular(sx, 0, 0.0, abierto, -2.0, -0.4, None)
ok(r["valido"] and r["giro"] < 0, "sin compromiso: gira a la derecha (%s)" % r["giro"])
pl.giro_signo, pl.giro_ciclos = 1, 30
r = pl.calcular(sx, 0, 0.0, abierto, -2.0, -0.4, None)
ok(r["valido"] and r["giro"] > 0, "con compromiso a la izquierda: sigue a la izquierda (%s)" % r["giro"])
pl.giro_ciclos = 0
r = pl.calcular(sx, 0, 0.0, abierto, -2.0, -0.4, None)
ok(r["valido"] and r["giro"] < 0, "vencido el compromiso: vuelve a la derecha (%s)" % r["giro"])
print("FALLAS: %d" % fallas if fallas else "OK lugar para girar")
sys.exit(1 if fallas else 0)
