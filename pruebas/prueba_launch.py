"""31/10: chequeo de los .launch SIN ROS: cada $(var X) declarado ANTES de usarse (ros2 launch lee en orden; si no:
"launch configuration 'X' does not exist" y no arranca nada) y cada $(eval ...) valido, con las combinaciones de args
que usa go2v2. Lo que las pruebas con ROS falso no ven."""
import os
import re
import sys
import xml.etree.ElementTree as ET

AQUI = os.path.dirname(os.path.abspath(__file__))
LAUNCH = os.path.join(AQUI, "..", "ros_ws", "src", "go2_v2", "launch")
OVR = {}


def sustituir(txt, vals):
    def var(m):
        k = m.group(1)
        if k not in vals:
            raise KeyError(k)
        return str(vals[k])
    out = re.sub(r'\$\(var ([A-Za-z0-9_]+)\)', var, txt)
    out = re.sub(r'\$\(env ([A-Za-z0-9_]+)(?: ([^)]*))?\)', lambda m: os.environ.get(m.group(1), m.group(2) or ''), out)
    out = re.sub(r'\$\(find-pkg-share ([A-Za-z0-9_]+)\)', lambda m: '/PKG/' + m.group(1), out)
    # eval: el contenido puede tener parentesis
    while '$(eval ' in out:
        i = out.index('$(eval ')
        j = i + 7; prof = 1
        while prof:
            if out[j] == '(':
                prof += 1
            elif out[j] == ')':
                prof -= 1
            j += 1
        expr = out[i + 7:j - 1].strip()
        if expr[0] in "'\"" and expr[-1] == expr[0]:
            expr = expr[1:-1]
        # 18/11: ros2 launch (PythonExpression) evalua con los builtins de Python (min / max andan: giro_max lo usa)
        v = eval(expr, {"__builtins__": {"min": min, "max": max, "abs": abs}}, {})
        out = out[:i] + str(v) + out[j:]
    return out

def recorrer(el, vals, ruta, errores, prof=0):
    for hijo in el:
        tag = hijo.tag
        for k, v in hijo.attrib.items():
            if '$(' in v:
                try:
                    r = sustituir(v, vals)
                    if k in ('if', 'unless') and r.lower() not in ('true', 'false', '1', '0'):
                        errores.append('%s: %s="%s" -> %r (no es bool)' % (ruta, k, v, r))
                except KeyError as e:
                    errores.append("%s <%s %s>: launch configuration '%s' does not exist (se usa antes de declararla)" % (ruta, tag, k, e.args[0]))
                except Exception as e:
                    errores.append('%s <%s %s="%s">: eval falla: %s' % (ruta, tag, k, v[:80], e))
        if tag == 'arg':
            n = hijo.attrib['name']
            if n in OVR:
                vals[n] = OVR[n]
            elif 'default' in hijo.attrib:
                try:
                    vals[n] = sustituir(hijo.attrib['default'], vals)
                except KeyError as e:
                    errores.append("%s arg %s: default usa '%s' antes de declararla" % (ruta, n, e.args[0])); vals[n] = ''
            else:
                vals[n] = vals.get(n, '')
        elif tag == 'let':
            vals[hijo.attrib['name']] = sustituir(hijo.attrib.get('value', ''), vals)
        if tag == 'group':
            sub = dict(vals) if hijo.attrib.get('scoped', 'true') != 'false' else vals
            recorrer(hijo, sub, ruta, errores, prof + 1)
        else:
            recorrer(hijo, vals, ruta, errores, prof + 1)


COMBOS = {
    "go2_v2.launch": ["", "mapa:=ultimo", "mapa:=ultimo mapa_fijo:=false", "slam:=pointlio", "imu:=cuerpo", "ruta:=true",
                      "planificador:=far", "rviz:=false", "autocalib:=false", "arriba:=false", "nivelar:=gravedad slam:=pointlio",
                      "grabar_sesion:=false", "filtro:=false", "omni:=false", "recordar_paredes:=false",
                      "planificador_local:=cmu", "perfil:=false", "vel_max:=0.6 maxSpeed:=0.5", "vel_max:=2.5", "vel_max:=2.5 perfil:=false", "brazo:=true", "brazo:=true brazo_plegar_acostado:=false", "vel_max:=2.5 pista:=true", "mapa:=ultimo vel_max:=2.5", "docking_modo:=pared", "mapa:=ultimo cruceta:=false", "mapa:=ultimo cruceta_signo:=-1.0", "mapa:=ultimo mapa_fijo:=false vel_max:=1.0", "caja_gap:=0.15 lado_docking:=0.1", "brazo:=true brazo_camara:=0 brazo_x:=0",
                      "perfil:=false maxSpeed:=0.6 autonomySpeed:=0.6"],
    "reprocesar.launch": ["", "imu:=cuerpo", "vel_patas:=false", "limpiar:=false", "autocalib:=false", "arriba:=false"],
}


def main():
    malos = 0
    for f in sorted(os.listdir(LAUNCH)):
        if not f.endswith(".launch"):
            continue
        for combo in COMBOS.get(f, [""]):
            OVR.clear()
            OVR.update(dict(a.split(":=", 1) for a in combo.split()))
            errores = []
            recorrer(ET.parse(os.path.join(LAUNCH, f)).getroot(), {}, f, errores)
            if errores:
                malos += 1
                print("FALLA %s [%s]:\n  %s" % (f, combo, "\n  ".join(errores)))
            else:
                print("ok    %s [%s]" % (f, combo))
    print("OK launch" if not malos else "FALLAS: %d" % malos)
    return 1 if malos else 0


if __name__ == "__main__":
    sys.exit(main())
