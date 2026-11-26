"""31/10: las maniobras de escalera arrancan SOLAS solo si la meta esta en OTRO PISO (o si se piden). Una 'escalera'
falsa (un sillon, una mesa baja, un reflejo) con la meta del mismo piso -> el planificador sigue mandando.

    python3 pruebas/prueba_escaleras_31oct.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prueba_escaleras import Perro, simular, BORDE, N, HUELLA  # noqa: E402
from go2_v2.escaleras_logica import Escaleras  # noqa: E402


def prueba_subida_falsa_mismo_piso():
    e = Escaleras()
    p = Perro(BORDE + N * HUELLA + 1.5, 0.0, math.pi)
    est, _ = simular(e, p, 6.0, tipo="subida", meta=(0.0, 0.0, p.z_l1()), plan=(0.4, 0.0, 0.0))
    assert est == ["libre"], est
    print("ok  'subida' delante y la meta en el MISMO piso: no se mete a subir (antes: alinear -> subir)")


def prueba_subida_otro_piso():
    e = Escaleras()
    p = Perro(BORDE + N * HUELLA + 1.5, 0.0, math.pi)
    est, _ = simular(e, p, 30.0, tipo="subida", meta=(0.0, 0.0, p.z_l1() + 1.0), plan=(0.4, 0.0, 0.0))
    assert "subir" in est, est
    print("ok  meta 1 m mas ARRIBA: la sube (%s)" % " -> ".join(est))


def prueba_bajada_falsa_mismo_piso():
    # con auto_bajadas=False (como el 31/10)
    e = Escaleras(auto_bajadas=False)
    p = Perro(1.2, 0.0, 0.0)
    est, _ = simular(e, p, 6.0, tipo="bajada", meta=(5.0, 0.0, 0.32))
    assert est == ["libre"], est
    print("ok  auto_bajadas=False: 'bajada' delante y la meta del otro lado en el MISMO piso: no gira ni retrocede")


def prueba_bajada_auto_mismo_piso():
    """09/11 (Korhan): por defecto una bajada (o caida) con la ruta del otro lado se baja sola, aunque sea el mismo piso.
    Una meta que NO esta del otro lado no la dispara."""
    e = Escaleras()
    p = Perro(1.2, 0.0, 0.0)
    est, _ = simular(e, p, 40.0, tipo="bajada", meta=(5.0, 0.0, 0.32))
    assert "acercar" in est and "retroceder" in est, est
    e = Escaleras()
    p = Perro(1.2, 0.0, 0.0)
    est2, _ = simular(e, p, 6.0, tipo="bajada", meta=(0.0, 3.0, 0.32))
    assert est2 == ["libre"], est2
    print("ok  auto_bajadas (por defecto): la baja sola con la meta del otro lado (%s); con la meta a un costado no"
          % " -> ".join(est))


def prueba_bajada_meta_final():
    """09/11 tarde (escalera real): la RUTA no cruza el borde (A* ve la bajada como pared) y el way_point queda de este
    lado; la meta de RViz si esta del otro lado -> la baja igual. Sin meta final del otro lado, no."""
    e = Escaleras()
    p = Perro(1.2, 0.0, 0.0)
    e.meta_final(0.0, 5.0, 1.5, 0.32)
    est, _ = simular(e, p, 40.0, tipo="bajada", meta=(0.5, 0.0, 0.32))
    assert "acercar" in est and "retroceder" in est, est
    e = Escaleras()
    p = Perro(1.2, 0.0, 0.0)
    e.meta_final(0.0, -3.0, 0.0, 0.32)
    est2, _ = simular(e, p, 6.0, tipo="bajada", meta=(0.5, 0.0, 0.32))
    assert est2 == ["libre"], est2
    print("ok  way_point de este lado pero la meta de RViz del otro: la baja (%s); con la meta detras, no" % " -> ".join(est))


def prueba_bajada_pedida():
    e = Escaleras()
    p = Perro(1.2, 0.0, 0.0)
    e.pedir_bajar(100.0, 60.0)
    est, _ = simular(e, p, 40.0, tipo="bajada", meta=(5.0, 0.0, 0.32))
    assert "acercar" in est and "retroceder" in est, est
    print("ok  con 'go2v2 bajar-escalera': baja aunque la meta este en el mismo piso")


if __name__ == "__main__":
    prueba_subida_falsa_mismo_piso()
    prueba_subida_otro_piso()
    prueba_bajada_falsa_mismo_piso()
    prueba_bajada_auto_mismo_piso()
    prueba_bajada_meta_final()
    prueba_bajada_pedida()
    print("OK escaleras 31/10")
