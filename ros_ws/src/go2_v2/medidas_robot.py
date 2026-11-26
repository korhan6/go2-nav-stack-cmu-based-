"""MEDIDAS DEL ROBOT Y MARGENES: el archivo para ir jugando hasta que el perro NO se choque pero SI pase por
espacios chicos.

  * Se aplica SOLO, sin relanzar: los nodos revisan este archivo cada ~3 s (go2_metas, go2_planlocal,
    go2_guardian, go2_fantasmas). Guardas, esperas 3 s y en 'go2v2 log' sale "medidas_robot.py: ...".
  * Si el archivo tiene un error (te falta una coma, etc.) se sigue con lo de antes y sale un aviso en el log.
  * None = no tocar (queda lo del launch / guardian.yaml / huella.yaml).
  * Todo en METROS medidos desde el CENTRO del cuerpo (el marco 'vehicle' de CMU), salvo que diga otra cosa.

COMO PASA UN HUECO (ancho minimo que necesita cada parte; si UNA no deja, no pasa):
  ruta A* (go2_metas) .......... ~ 2 x (MEDIO_ANCHO + MARGEN_RUTA) + 0.10   (la grilla es de 10 cm)
  planificador local ........... 2 x (MEDIO_ANCHO + HOLGURA_MIN)          (y si no hay: HOLGURA_ANGOSTA, despacio)
  freno del guardian ........... no deja ir DE COSTADO hacia algo a menos de FRENO_LADO_FRAC x FRENO_MARGEN del
                                 costado, ni de frente a algo a menos de FRENO_MARGEN de la nariz
Con los valores de abajo (Go2: 0.70 x 0.31 m): A* ~0.47 m, planlocal 0.43 m (0.39 apretado).

QUE TOCAR SEGUN LO QUE PASA:
  "no pasa por la puerta / el pasillo"   -> bajar MARGEN_RUTA, HOLGURA_MIN, HOLGURA_ANGOSTA (de a 1 cm)
                                            y revisar que MEDIO_ANCHO no este inflado
  "se queda trabado en la puerta"        -> bajar FRENO_MARGEN / FRENO_LADO_FRAC, subir OBSTACULO_MIN_VECINOS
                                            (puntos sueltos del L1 que parecen pared)
  "roza / se choca"                      -> subir HOLGURA_MIN o MEDIO_ANCHO de a 1 cm, subir FRENO_MARGEN
  "ve paredes que no existen (fantasmas)" -> subir FANTASMAS_MIN_PUNTOS (2 -> 3) u OBSTACULO_MIN_VECINOS (3 -> 4)
  "el perro se come paredes ralas"       -> bajar FANTASMAS_MIN_PUNTOS (pero no a menos de 2)
"""

# ============================================================================================ 1. EL CUERPO
# True = mandan las medidas de ESTE archivo (se ignora ~/.go2_v2/huella.yaml de 'go2v2 calibrar-ancho').
# False = manda la huella calibrada; de este archivo solo se usan los margenes (secciones 2 a 5).
USAR_ESTAS_MEDIDAS = True

# Go2 de fabrica: 0.70 m de largo x 0.31 m de ancho (con las patas abiertas al caminar ~0.33-0.40).
MEDIO_ANCHO = 0.165   # m: del centro al costado (ancho total = 2 x esto). Go2 real: 0.155
FRENTE = 0.35         # m: del centro a la nariz
ATRAS = 0.35          # m: del centro a la cola

# ============================================================================================ 2. RUTA (A*, go2_metas)
# Lo que la ruta le suma al MEDIO_ANCHO. La ruta va por celdas de 10 cm y ya pide ~5 cm de mas por lado.
MARGEN_RUTA = 0.0         # m (antes, fijo en huella.py: 0.02; 09/11 -> 0.0: la ruta veia la puerta 'cerrada'). 0.0 = lo mas justo
# Hasta esta distancia de una pared la ruta "cuesta mas" (prefiere ir por el centro). No cierra nada.
RUTA_MARGEN_CENTRO = None  # m (defecto 0.5)
# puntos del lidar en una celda de 10 cm para que la ruta la crea obstaculo (1 punto suelto no cierra una puerta)
RUTA_MIN_PUNTOS = None     # (defecto 2)

# ============================================================================================ 3. PLANIFICADOR LOCAL (go2_planlocal)
HOLGURA_MIN = 0.05        # m libres a cada lado del cuerpo en camino normal (launch: holgura_min 0.05)
HOLGURA_ANGOSTA = 0.03    # m: si con HOLGURA_MIN no hay camino, prueba con esta (paso justo). 0 = no probar
OMNI_HOLGURA_EXTRA = 0.03  # m extra para ir de costado/diagonal (defecto 0.03)
PASILLO_LADO = 0.30       # m: algo a menos de esto de los DOS costados = pasillo/puerta -> no va de costado
# Que cuenta como obstaculo:
ALTURA_OBSTACULO = None   # m sobre el piso (launch: 0.3). Mas bajo ve cosas bajas pero el ruido del L1 molesta mas
ALTURA_BAJA = None        # m: de esto a ALTURA_OBSTACULO cuenta solo cerca (defecto 0.18)
CERCA_BAJO = None         # m: ese "cerca" (defecto 0.8)
OBSTACULO_MIN_VECINOS = None  # puntos juntos (en 15x15 cm) para ser pared (defecto 3). Mas = ignora mas ruido

# ============================================================================================ 4. FRENO DEL GUARDIAN (go2_guardian)
# El ANCHO/LARGO del freno salen del cuerpo de arriba (2 x MEDIO_ANCHO, 2 x max(FRENTE, ATRAS)).
FRENO_MARGEN = 0.12       # m delante de la nariz / detras de la cola (guardian.yaml: 0.12)
FRENO_MARGEN_V = 0.6      # m extra por cada m/s (guardian.yaml: 0.6). A 0.22 m/s: 0.12 + 0.13 = 25 cm
FRENO_LADO_FRAC = 0.7     # a los costados el margen es esto x FRENO_MARGEN (0.7 x 0.12 = 8.4 cm). Era fijo en 0.7
FRENO_ALTO = None         # m sobre el piso: desde aca frena (guardian.yaml: 0.25)

# ============================================================================================ 5. VELOCIDAD EN LO ANGOSTO (go2_guardian)
HOLGURA_LENTA = None      # m: con esta holgura o menos va a V_LENTA (guardian.yaml: 0.06)
HOLGURA_RAPIDA = None     # m: con esta o mas, sin limite (guardian.yaml: 0.25)
V_LENTA = None            # m/s en lo angosto (guardian.yaml: 0.22; el Go2 por debajo de ~0.2 pisa en el sitio)

# ============================================================================================ 6. FILTRO ANTIFANTASMAS (go2_fantasmas)
FANTASMAS_ACTIVO = None       # False = pasa todo (sin filtro)
FANTASMAS_MIN_PUNTOS = None   # un punto se queda si en su cubo hubo al menos esto (launch: 2). Mas = filtra mas
FANTASMAS_VENTANA = None      # s de nubes que se miran (defecto 0.5)
FANTASMAS_VOXEL = None        # m: lado del voxel (defecto 0.1; el cubo que se mira es 3x esto)
