"""Maniobras de escalera (go2_v2/escaleras_logica.py) con un perro simulado: bajar en reversa, subir de frente,
cancelar con palancas, cortes de seguridad. python3 pruebas/prueba_escaleras.py"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ros_ws", "src", "go2_v2"))
from go2_v2.escaleras_logica import Escaleras, ang  # noqa: E402

BORDE, ALTO, HUELLA, N = 2.0, 0.17, 0.28, 6       # escalera que baja en +x desde x = 2.0
DT = 0.05


def piso_z(x):
    if x < BORDE:
        return 0.0
    return -ALTO * min(N, math.ceil((x - BORDE) / HUELLA + 1e-9))


class Perro(object):
    def __init__(self, x, y, yaw, subiendo=False):
        self.xc, self.y, self.yaw = x, y, yaw      # centro del cuerpo
        self.sub = subiendo

    def z_suelo(self, x):
        return piso_z(x) if not self.sub else -piso_z(4.0 - x) - ALTO * N if False else piso_z(x)

    def pitch(self):
        # el tronco sigue la linea de las narices de los escalones (~31 grados en esta escalera)
        def lin(x):
            return max(-ALTO * N, min(0.0, -(x - BORDE) / HUELLA * ALTO))
        xf = self.xc + 0.3 * math.cos(self.yaw)
        xr = self.xc - 0.3 * math.cos(self.yaw)
        return -math.atan((lin(xf) - lin(xr)) / 0.6)

    def z_l1(self):
        return piso_z(self.xc) + 0.32

    def mover(self, vx, vy, wz):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.xc += (c * vx - s * vy) * DT
        self.y += (s * vx + c * vy) * DT
        self.yaw = ang(self.yaw + wz * DT)


def deteccion(p, tipo="bajada"):
    """Lo que daria go2_terreno: solo si mira hacia la escalera y esta antes del borde."""
    if tipo == "bajada":
        if p.xc >= BORDE or abs(ang(p.yaw)) > math.radians(70):
            return None
        return {"tipo": "bajada", "dist": BORDE - p.xc, "yaw": 0.0, "escalon": ALTO, "escalones": 4,
                "ancho": 1.2, "borde": [BORDE, 0.0]}
    # subida: escalera que sube en -x desde x = BORDE + N*HUELLA (perro abajo mirando a -x)
    xb = BORDE + N * HUELLA
    if p.xc <= xb or abs(ang(p.yaw - math.pi)) > math.radians(70):
        return None
    return {"tipo": "subida", "dist": p.xc - xb, "yaw": math.pi, "escalon": ALTO, "escalones": 4,
            "ancho": 1.2, "borde": [xb, 0.0]}


def simular(e, p, segundos, tipo="bajada", meta=(5.0, 0.0, -1.0), plan=(0.4, 0.0, 0.0), roll=0.0, palancas_en=None):
    t = 100.0
    estados = [e.estado]
    adelante_bajando = False
    for k in range(int(segundos / DT)):
        t += DT
        e.pose(t, p.xc + 0.3 * math.cos(p.yaw), p.y + 0.3 * math.sin(p.yaw), p.z_l1(), p.yaw)
        e.inclinacion(t, roll, p.pitch())
        e.escalera(t, deteccion(p, tipo))
        e.plan(t, *plan)
        e.meta(t, *meta)
        if palancas_en is not None and k * DT >= palancas_en:
            e.manual(t)
            palancas_en = None
        cmd = e.paso(t)
        if not estados or estados[-1] != e.estado:
            estados.append(e.estado)
        if cmd is None:
            if tipo == "bajada":
                cmd = (0.0, 0.0, 0.0)       # el planificador no se mete con la bajada (es obstaculo)
            else:
                cmd = plan
        if e.estado == "retroceder" and cmd[0] > 0.01:
            adelante_bajando = True
        p.mover(*cmd)
    return estados, adelante_bajando


def probar_bajar_en_reversa():
    e = Escaleras()
    p = Perro(0.9, 0.2, math.radians(20))
    estados, adelante = simular(e, p, 60.0)
    print("bajada:", " -> ".join(estados), "| final x %.2f y %.2f yaw %.0f" % (p.xc, p.y, math.degrees(p.yaw)))
    assert estados[:4] == ["libre", "acercar", "girar", "retroceder"], estados
    assert estados[-1] == "libre" and e.motivo == "termino", (estados, e.motivo)
    assert p.xc > BORDE + N * HUELLA + 0.25, p.xc                 # abajo del todo
    assert abs(ang(p.yaw - math.pi)) < math.radians(8), p.yaw       # de espaldas a la bajada = mirando arriba
    assert abs(p.y) < 0.15, p.y                                      # centrado
    assert not adelante, "nunca debe ir hacia adelante mientras baja"


def probar_no_baja_si_la_meta_no_esta_abajo():
    e = Escaleras()
    p = Perro(1.0, 0.0, 0.0)
    estados, _ = simular(e, p, 5.0, meta=(1.0, 3.0, 0.0))
    assert estados == ["libre"], estados
    # pedido explicito (servicio): la baja igual
    e.pedir_bajar(100.0 + DT)
    estados, _ = simular(e, p, 3.0, meta=(1.0, 3.0, 0.0))
    assert "acercar" in estados, estados
    print("meta del mismo lado: no baja; con /go2/bajar_escalera: baja")


def probar_palancas_cancelan():
    e = Escaleras()
    p = Perro(1.0, 0.0, 0.0)
    estados, _ = simular(e, p, 8.0, palancas_en=3.0)
    assert "girar" in estados or "acercar" in estados, estados
    assert estados[-1] == "libre" and "palancas" in e.motivo, (estados, e.motivo)
    print("palancas durante la maniobra: cancela (%s)" % e.motivo)


def probar_corte_por_inclinacion():
    e = Escaleras()
    p = Perro(1.0, 0.0, 0.0)
    estados, _ = simular(e, p, 4.0, roll=math.radians(30))
    assert estados[-1] == "parar", estados
    assert e.paso(1e9) == (0.0, 0.0, 0.0)                     # se queda quieto
    print("inclinado 30 grados de costado: PARA y queda quieto (%s)" % e.motivo)


def probar_subir_de_frente():
    e = Escaleras()
    xb = BORDE + N * HUELLA
    p = Perro(xb + 0.7, -0.1, math.pi - math.radians(30))
    estados, _ = simular(e, p, 40.0, tipo="subida", meta=(0.0, 0.0, 0.0), plan=(0.4, 0.0, 0.0))
    print("subida:", " -> ".join(estados), "| final x %.2f yaw %.0f" % (p.xc, math.degrees(p.yaw)))
    assert estados[:3] == ["libre", "alinear", "subir"], estados
    assert "libre" == estados[-1] and e.motivo == "termino", (estados, e.motivo)
    assert p.xc < BORDE - 0.25, p.xc


def probar_guardian_con_escalera():
    """El guardian usa la orden de go2_escaleras en lugar de la del planificador; las palancas mandan."""
    import numpy as np
    from go2_v2.guardian_logica import API_MOVE, Guardian
    g = Guardian(vigencia=0.25, freno={"largo": 0.7, "ancho": 0.36, "margen": 0.3, "margen_v": 0.4})
    g.terreno(0.0)
    g.orden(0.0, 0.4, 0.0, 0.0)                     # el planificador quiere ir adelante
    g.orden_escalera(0.0, -0.2, 0.0, 0.0)           # la maniobra: atras (bajando en reversa)
    out = [p for a, p in g.paso(0.0) if a == API_MOVE]
    assert out and out[0]["x"] < 0, out             # manda la escalera
    # la orden de la escalera vencida: vuelve el planificador
    g.orden(0.5, 0.4, 0.0, 0.0)
    out = [p for a, p in g.paso(0.5) if a == API_MOVE]
    assert out and out[0]["x"] > 0, out
    # una pared atras (no la bajada): el freno sigue en la maniobra
    g.orden_escalera(1.0, -0.2, 0.0, 0.0)
    g.obstaculos(1.0, np.array([[-0.5, 0.0]]))
    out = [p for a, p in g.paso(1.0) if a == API_MOVE]
    assert not out or abs(out[0]["x"]) < 1e-6, out
    # palancas (manual R2): la escalera no manda
    g.obstaculos(1.0, np.zeros((0, 2)))
    g.manual = True
    assert not g.escalera_activa(1.02)
    print("guardian: la maniobra manda sobre el planificador, el freno sigue, las palancas mandan sobre todo")


if __name__ == "__main__":
    probar_bajar_en_reversa()
    probar_no_baja_si_la_meta_no_esta_abajo()
    probar_palancas_cancelan()
    probar_corte_por_inclinacion()
    probar_subir_de_frente()
    probar_guardian_con_escalera()
    print("OK escaleras")
