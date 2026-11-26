# Go2 v2 — stack de CMU en Docker

## 01/11 tarde (5): GIRANDO EN EL SITIO SE CORRE EN EL MAPA (paredes dobles)

- **Arreglado (un error de verdad)**: la velocidad de las patas entra a FAST-LIO justamente para que, girando con poca
  pared a la vista, el lidar no invente traslacion (30/10). El control del 31/10 ("las patas no coinciden con el SLAM",
  pensado para resbalones caminando) las CORTABA en cuanto el SLAM empezaba a correrse: en cada giro el SLAM se quedaba
  sin lo unico que lo sostenia. Ahora, **girando en el sitio** (las patas: < 0.15 m/s y > 0.3 rad/s) **no se cortan**;
  caminando sigue como antes y un empujon las corta igual (el golpe). `patas_al_girar:=false` = como antes.
- **Cada giro en el sitio (>= 90 grados) deja una linea en el log** `GIRO EN EL SITIO (...)`: cuanto movio el SLAM el
  centro del cuerpo contra la odometria de Unitree, cuanto giro el SLAM contra la IMU del cuerpo, que circulo hizo el L1
  (~29 cm si gira sobre su centro), cuanto del giro FAST-LIO tuvo las patas, y la **causa probable** (rumbo / escala de
  la IMU del L1 / brazo de palanca / deriva / el perro de verdad no gira sobre su centro). Cada causa tiene un arreglo
  distinto: con esa linea se ataca la que es. Tambien en `go2v2 autocalib` (`giro_sitio`).
- La comparacion de las dos IMU (cada 10 s) mide ahora tambien la **escala del giro** del L1 contra la del cuerpo.
- Mientras tanto, para navegar sin que el mapa se dane: mapear (girando despacio), `go2v2 mapa`, y navegar con
  `go2v2 lanzar mapa:=ultimo` (el mapa queda congelado: un giro no lo puede ensuciar).

## 01/11 tarde (4): EL DOCKING SE QUEDABA QUIETO DELANTE DEL CODIGO (arreglado) + MAS PRECISO

En el perro: `DOCKING: veo el codigo 0 a 0.48 m: me acerco` y nada mas (ni giraba ni se acostaba). Causa: el tramo final
mandaba **5-15 cm/s** para los ultimos cm y pedia quedar a 4 cm / 5 grados; el Go2 por debajo de ~0.2 m/s **pisa en el
sitio sin avanzar** (lo mismo que ya decia `v_min_caminar` en el guardian). La prueba no lo veia: su perro de mentira
seguia cualquier velocidad. Ahora:

- **Por tandas** (`aruco.Ajuste`): gira a >= 0.3 rad/s, camina a >= 0.22 m/s cortando un poco antes (lo que sigue
  andando al frenar), se queda quieto hasta que la pose deja de moverse y mide otra vez. Errores chicos: un empujon corto;
  si no lo movio, el siguiente dura mas (aprende el perro y el piso). Probado con 32 perros de mentira que NO caminan
  despacio (con retardo, inercia, +-20 % de escala y girando corrido): todos llegan, ~1 cm / 1 grado tipico.
- **Pasos**: va con la ruta al punto -> se pone DELANTE del codigo (la camara a 60 cm, de frente) -> lo mira quieto 1.5 s
  -> gira 180 -> retrocede hasta dejar la cola a 25 cm (+-2 cm, +-2 grados) -> se acuesta / se sienta.
- **Hacia donde mira el codigo, con el LIDAR**: la camara lo da con +-3-5 grados de una foto a otra (a 60 cm = 5 cm
  corrido). Mientras lo mira quieto junta los puntos del L1 sobre la pared alrededor del codigo y ajusta la pared: < 1
  grado. Si ahi no hay una pared derecha (mueble, puerta) usa la camara (lo dice en el log: `hacia donde mira: ...`).
  Simulado entero (go2_aruco + guardian + camara + lidar + perro): cola a 24-26 cm, corrido <= 0.7 cm, <= 2 grados.
- **El freno de cercania en el docking**: margen 6 cm (+20 cm por m/s); el de caminar (12 + 60 cm por m/s) lo frenaba
  justo antes de dejar la cola a 25 cm de la pared.
- **El log dice que pasa**: cada 2 s `DOCKING retroceder: falta X cm ... mando vx ... | guardian: docking si, freno -`, y si
  le manda moverse 4 s y no se mueve: `le mando moverse hace 4 s y NO se mueve (POR QUE)`. Si dice que el guardian manda
  Move y el perro no camina: subir `v_min_docking` (0.22) / `w_min_docking` (0.30) en el launch.
- (01/11 tarde 3) `go2v2 guardar docking` guarda tambien hacia donde mira el perro; al llegar, si no ve el codigo, gira a
  ese rumbo (o hacia donde lo vio la ultima vez) antes de buscarlo. Los puntos guardados antes no tienen rumbo: guardar
  de nuevo.
- **"Lo giro en el sitio y en RViz se corre en circulo"**: `bash ~/go2v2/diagnostico/giro.sh` (con la v2 lanzada) y giras
  el perro 2 vueltas con el control. Compara el SLAM con la odometria propia de Unitree (patas + IMU del cuerpo) y dice de
  quien es el circulo: del SLAM (y si es el brazo de palanca L1-centro o deriva) o del perro (gira alrededor de otro
  punto). Deja `~/go2v2/diagnostico/giro_FECHA.csv`.

## 01/11 tarde (2): CODIGOS ARUCO: PUESTOS (docking = se acuesta, escalera = se sienta)

Con la camara de la cara del Go2 (servicio `videohub` de Unitree por el mismo DDS que ya usa el guardian) y los codigos
del PDF `aruco_0-3_15cm_carta.pdf` (DICT_4X4_50, 15 cm). Nodo `go2_aruco` (`aruco.py` + `aruco_nodo.py`), arranca con
`go2v2 lanzar` (`aruco:=false` lo apaga). Corre como script: **no hace falta `go2v2 instalar`**.

- **Guardar el puesto**: el perro DELANTE del codigo y `go2v2 guardar docking` (codigo 0) o `go2v2 guardar escalera`
  (codigo 1). Es un punto como los de `go2v2 guardar NOMBRE` (vale mientras el mapa sea el mismo).
- **Ir**: `go2v2 ir docking` (= `go2v2 dock` = boton **PS**) o `go2v2 ir escalera` (= **CUADRADO**). Va con la ruta al
  punto; cuando ve el codigo se **acerca mirandolo** (la camara a 60 cm, derecho y centrado), **gira 180** en el sitio
  (la cola hacia el codigo), **retrocede** hasta dejar la cola a **25 cm** y al final se **ACUESTA** (docking) o se
  **SIENTA** (escalera). Para seguir: TRIANGULO / `go2v2 levantar` (de sentado usa RiseSit). Simulado (camara del Go2
  dibujando el codigo, perro con retardo, 4 arranques): la cola queda a 28 cm +-3, centrado +-2 cm, derecho +-3 grados.
  Si al llegar no ve el codigo gira una vuelta buscandolo. Las palancas, otro boton, otra meta o `go2v2 dock-cancelar` lo
  cortan. Todo el tramo final pasa por el guardian (freno de cercania). Pega el codigo **vertical, con el centro a ~40 cm
  del piso**, mirando hacia donde viene el perro.
- **`go2v2 camara`**: la camara en una ventana con los codigos marcados (`/go2/camara`). Si no llega imagen, prueba el
  video del Go2 5 s y deja `~/go2v2/diagnostico/camara_*` (que contesto, la foto, el log).
- **Marcha de escaleras**: NO existe en el firmware 1.1.x (con WalkStair el perro sigue en modo 100 = FreeWalk). Segun
  MYBOTSHOP (distribuidor de Unitree) la subida de escaleras quedo dentro del modo IA/agil, que es FreeWalk: la que ya
  usa. CUADRADO ya no la cambia (ahora es el puesto escalera); `go2v2 marcha` sigue para probar.
- `go2v2 aruco`: que ve, los puestos, como va. Si al final queda corrido, `go2v2 calibrar-camara 1.0` con un codigo
  derecho a 1.0 m (cinta).

## 01/11 tarde: EL MAPA NO BORRABA A LA GENTE, COSAS QUE NO ESTAN Y PASOS JUSTOS

**"Me le pare al frente y cuando me quite me seguia viendo ahi"**. Tres lugares guardaban a la persona:

- **El mapa de RViz** (`go2_mapa`, `/go2/mapa_paredes`) **solo sumaba**: quieto 1 s alguien junta las 5 vistas y quedaba
  para siempre (asi fue siempre). Ahora **despeja**: cada rayo del L1 va del L1 al punto que vio, y lo que esta EN el camino
  del rayo ya no esta; 2 nubes seguidas asi (sin volver a verse) y se borra (`filtros.AcumuladorMapa.despejar`). Para no comer
  paredes: el rayo se corta 25 cm (o 12 % del largo) antes del punto, no cuenta el piso, ni lo que esta al lado de algo que esa
  nube vio. Lo que el L1 no puede ver (atras, muy arriba, tapado) queda hasta que lo mire. Simulado: persona a 1.1 m, 128
  puntos -> 4 a los 3 s (al costado, pegada a la nariz: igual); paredes sin agujeros (pasillo de 50 cm con la pared a 25 cm:
  0.7 % del borde ruidoso); una caja que queda atras 25 s, intacta. Tambien limpia el `.pcd` que guardas (menos gente para
  `mapa:=ultimo`). `despejar:=false` en go2_mapa = como antes.
- **La grilla del A\***: el arreglo de la manana (solo borra lo que el L1 puede ver) dejaba **para siempre** a alguien parado
  a menos de ~45 cm delante de la nariz o al costado. Ahora: delante (+-50 grados, < 0.6 m) alcanza con ver la franja justo
  encima de la altura de obstaculo; y con los **rayos** de `/registered_scan` (del L1 al piso de mas alla, a 22-30 cm de
  altura sobre la celda) se borra lo del costado. Una pared no deja ver el piso de atras, asi que sus celdas nunca se cruzan:
  las 7 pruebas de paredes (costado, atras 20 s, nariz a 15 cm, pasillo) siguen al 100 % y la ruta no las cruza. Simulado:
  persona delante o pegada a la nariz, la grilla la borra en 3.4 s; al costado a 1 m en 5 s, a 0.6 m en 8 s (antes: nunca).
  `borrar_con_rayos:=false` en go2_metas = sin rayos.
- **El terreno** recordaba 10 s lo que el L1 vio a 30-32 cm (y el ruido del L1 de cerca): ahora 2 s, como todo lo que ve.

**"A veces ve cosas que no estan"**: la tabla de rango de `calibrar-ancho` (tecla L) tenia **`118 cm -18.1`** (medido contra
otra cosa). np.interp la aplicaba a TODO lo que esta a mas de 1.18 m: las paredes 18 cm mas cerca, una puerta de 80 cm vista
desde 1.5 m de 70, y el piso como un tazon (escaleras y bordes que no existen). Ahora una correccion no creible (mas de 6 cm a
mas de 0.9 m, mas de 15 cm mas cerca) **se descarta al leer** (go2_sensores lo dice en ROJO al lanzar), la tecla L ya no la
acepta, y la proxima L buena la borra del archivo. Tu tabla queda en `51 cm +9.6`, `76 cm -1.6`.

**Pasos justos**:
- El freno en diagonal de la manana miraba todo y frenaba todo: **entrando a una puerta justa**, con el marco a 3 cm al
  costado, el pathFollower corrige con un poco de vy hacia el marco y el perro **se quedaba quieto en la puerta**. Ahora solo
  mira la esquina y solo frena lo de costado (derecho no toca lo que esta fuera de su ancho), como antes de la manana.
- go2_planlocal: si con `holgura_min` (5 cm) no hay camino, prueba en el mismo ciclo con **`holgura_angosta` (3 cm)**, como
  antes (sin omni); girar en el sitio sigue pidiendo 5 cm. El guardian ya va a 0.22 m/s con poca holgura.
  `holgura_angosta:=0` = como antes. Simulado (lazo completo): puerta de 50 cm llegando corrido 60 cm: antes se quedaba
  quieto delante, ahora pasa; 46-48 cm no pasa (el A\* con radio 19 cm no la deja); ningun choque.
- El A\* sigue con el radio de tu huella (19.5 cm: pasos de ~49 cm). Si una puerta mas angosta tiene que entrar,
  `go2v2 calibrar-ancho` con **P** (puerta) baja el radio lo justo.

Solo Python + launch: **no hace falta `go2v2 instalar`**, relanzar alcanza. Pruebas: `pruebas/prueba_mapa_vivo.py` (nueva),
`prueba_paredes_omni.py`, `prueba_nodo_metas.py`.

## 01/11: QUIERE ATRAVESAR PAREDES Y SE CHOCA (arreglado) + OMNI (esquiva de costado)

**La causa** (reproducida con el codigo real + un L1 simulado por rayos con su campo de vision medido: +13 grados adelante,
+4 a los costados, -15 atras, zona ciega 0.3 m): el L1 **no ve una pared que queda al costado, atras o a menos de ~25 cm de
la nariz**, pero SI ve el **piso al pie** de esa pared. Dos cosas la borraban:

1. **go2_terreno olvidaba todo a los 2 s**: el planificador local y el freno dejaban de ver esa pared.
2. **La grilla del A\* la borraba**: esas celdas traian "solo piso" y restaban evidencia. Simulado con el codigo de antes:
   pared al costado 5 s -> quedaba el 65 %; atras 6 s -> 16 %; la nariz a 15 cm 6 s -> 81 %; y **la ruta la cruzaba**. Despues
   el planificador local seguia esa ruta contra una pared que tampoco veia. (Y una celda con UN punto alto contaba como libre.)

**El arreglo** (`recordar_paredes:=false` = como antes):
- `terreno.py`: lo que el L1 **no puede volver a ver** desde donde esta se recuerda **10 s** (`memoria_fuera`); lo que si ve
  se renueva a los 2 s como siempre (una persona que se va de delante se borra igual: 2 s en el terreno, ~4 s en la grilla).
- `ruta.py`: la grilla solo borra una celda donde el L1 **podria ver** algo a la altura de un obstaculo (y a menos de 3 m).
  Mismo campo de vision (`terreno.visible_l1`). Marcar obstaculos sigue igual.
- Simulado despues: la pared queda al 100 % en los 5 casos y la ruta nunca la cruza; en el lazo completo (pegado a una
  pared y despues la meta del otro lado) antes daba vueltas con la ruta atravesando la pared 25-140 veces, ahora va por la
  puerta. (Lo que estaba al COSTADO y se fue: ver 01/11 tarde, ahora se borra con los rayos.)

**OMNI** (`omni:=false` = como antes). El pathFollower de CMU gira el cuerpo hacia el camino y si el camino se va a mas de 23
grados de la nariz **frena y gira en el sitio**. Ahora hay un **segundo pathFollower** (el mismo de CMU, `dirDiffThre` 1.4:
traslada aunque el camino quede a 80 grados) y **go2_guardian pone el rumbo** (hacia donde sigue la ruta del A*,
`/go2/rumbo`): **esquiva deslizandose de costado / en diagonal, mirando para adelante, sin frenar**. go2_planlocal predice
eso mismo para revisar choques y le exige 3 cm mas de holgura. **Como antes** (el pathFollower de siempre) en: pasillos y
puertas (algo a los dos costados), pegado a algo, si el giro hacia la ruta no cabe, o si de costado no hay camino (y 1 s
despues). Con el control, en la escalera o sin meta: como antes. El freno del guardian ahora mira tambien la **esquina**
hacia donde va en diagonal.

| simulado | antes | omni |
|---|---|---|
| persona aparece a 1 m | gira el cuerpo 41 grados | gira 6, de costado a 0.47 m/s |
| caja de 80 cm aparece a 1.2 m | frena y gira 52 grados | gira 4, sin frenar |
| puertas 50/60 cm, pasillo 55 cm, L de 65/75 cm, meta atras | ok | ok (ahi va como antes) |

En `go2v2 estado`: `/go2/planlocal_estado` -> `modo` (`omni`, `pasillo`, `cerca`, `no_gira`, `espera`, `sin_camino_omni`) y
`/go2/guardian_estado` -> `omni`; `/go2/terreno_estado` -> `recordados`. Solo Python + launch: **no hace falta `go2v2
instalar`**, relanzar alcanza. Pruebas: `pruebas/prueba_paredes_omni.py` (nueva) y `prueba_planlocal_lazo.py --omni`.

## 31/10 noche: POR DONDE CABE (no paso por una puerta donde cabia)

Korhan: "lo mande del punto A al B por una puerta y se fue a buscar una punta que no habia mapeado, porque penso que no
cabia por la puerta". Cada parte usaba su propio tamano del perro escrito a mano (la ruta A* 0.25 m de radio, el
planificador local 0.165, el freno 0.70 x 0.36), ninguno medido. Y la ruta medía la distancia a las paredes de centro a
centro de celdas de 10 cm: con radio 0.25 una puerta necesitaba 0.55-0.6 m segun como cayera contra la grilla.

- **`go2v2 calibrar-ancho`** (con la v2 lanzada; ~5 min), con **CINTA METRICA** (20:53, idea de Korhan; el primer metodo,
  tocar la pared con ESPACIO, no sirvio: el L1 no ve a menos de 0.3 m y empujando la pared el SLAM se corria 12 cm porque
  las patas seguian 'caminando'). Para cada lado: el perro QUIETO con ese lado a 20-60 cm de una pared, aprietas **1**
  (adelante), **2** (izquierda), **3** (derecha) o **4** (atras); el lidar mide 1.5 s y dice a cuantos cm ve la pared de la
  NARIZ / del COSTADO / de la COLA (el borde que el perro cree tener) y tu escribes lo que da la cinta desde ese mismo
  borde. La diferencia corrige el borde (con el mismo lidar y SLAM que usan los planificadores). W S Z C lo mueven despacio y se para solo cerca de la
  pared (X frena). **P** = puerta (opcional). **G** guarda en `~/.go2_v2/huella.yaml`; la ruta, el planificador local y
  el freno lo toman solos en ~3 s. `go2v2 calibrar-ancho borrar` = lo de antes.
- **La ruta (A\*) mide la distancia de verdad**: cada celda guarda la caja de los puntos solidos que tiene adentro (no
  la celda entera). Simulado (puerta en 7 angulos): pasa pasos de ~2 x radio + 10 cm; antes, en saltos de 10 cm.
  Radio = medio ancho + 2 cm (sin calibrar: 0.19 m, pasos de ~0.5 m; antes ~0.6). Si calibraste una puerta, el radio
  baja lo necesario para que ESA puerta entre.
- **`go2v2 rutas`**: con cada meta (y cuando no llega o no hay ruta) go2_metas guarda una FOTO de lo que vio el A*
  (`~/.go2_v2/rutas`: negro sin mapear, gris piso, blanco solido, ROJO donde el cuerpo no entra, verde la ruta) y escribe
  en el log el largo, cuanto va por zona SIN MAPEAR y el paso mas angosto. Si vuelve a irse por otro lado, esa foto
  dice por que (la puerta en rojo = la vio angosta; una ruta por negro = creyo que por ahi habia paso).
- Pruebas nuevas: `pruebas/prueba_huella.py` (medidas, puerta, buffer, A* en puertas de 40/52/70 cm, planlocal) y
  `pruebas/prueba_huella_nodo.py` (el comando entero en una terminal simulada con un perro que toca una pared).

## 31/10 17:00: el mapa en vivo tardaba en aparecer, y se inclinaba en los giros

Medido con la sesion de las 16:47 (`~/.go2_v2/sesiones/20261031_214749`, 160 s, 10 m caminados):

- **Por que tardaba**: el L1 ve casi solo el piso alrededor de las patas. De 492 puntos por barrido (15 por segundo),
  365 caen a menos de 1 m, 81 entre 1 y 2 m y solo **46 a mas de 2 m**. El mapa mostraba un voxel de 5 cm recien cuando
  se veia en 5 barridos distintos: una pared a 3 m tardaba **34 s** (mediana) y el 72 % no llegaba nunca. Ahora tambien
  se cuentan las vistas de cada CELDA de 15 cm (3x3x3 voxeles): un voxel se muestra si se vio 5 veces **o** si se vio y
  su celda se vio en 6 barridos (`min_vistas_celda`, 0 = como antes). El ruido suelto sigue afuera (su celda tambien se
  ve una vez). En esa sesion: las paredes aparecen **al primer barrido** (antes 24.5 s de mediana), 3 veces mas pared
  (a los 15 s: 3657 puntos contra 858), y lo agregado esta pegado a lo que habia (15 voxeles a mas de 30 cm del mapa HD).
  RViz se actualiza cada 1.5 s (antes 3). El mapa guardado (`go2v2 mapa`) usa la misma regla.
- **Por que se inclinaba** ("el MAPA esta inclinado 7.8 grados"): no era el arranque (eso ya lo corrige `corregir_acel`:
  arranco a 2.5 grados). Fue en el giro rapido de t = 80 s (75 grados/s a 1.5 m/s): el filtro paso de 2.5 a 6 grados en
  3 s y el perro "bajo" 23 cm en 3.4 m. Con tan pocos puntos lejos y el acelerometro del L1 vibrando, nada lo volvia a
  enderezar. Ahora **FAST-LIO usa la vertical de la IMU del CUERPO en cada barrido** (go2_sensores la publica en
  `/go2/arriba`; FAST-LIO la toma como medida de la inclinacion, `go2.arriba` en `config/fastlio_l1.yaml`). Se ignora
  durante un golpe o si difiere mas de 12 grados. En `/go2/fastlio_estado`: `arriba` (usadas), `arriba_rech`,
  `arriba_dif` (grados entre el filtro y el cuerpo antes de corregir; tendria que quedar en 0-2).
  La cuenta nueva se probo compilada aparte (Eigen + IKFoM de FAST-LIO: 6 grados de error -> 0.2 en 20 barridos, el
  rumbo no se toca, 20 grados se rechaza); el parche se regenero contra el commit fijo y aplica limpio.
  **Hay que reconstruir la imagen**: `go2v2 instalar` (recompila FAST-LIO; al final tiene que decir
  "FAST-LIO compilado (con la vertical del cuerpo)"). Para comparar sin el perro:
  `go2v2 reprocesar crudo_2` y `go2v2 reprocesar crudo_2 arriba:=false`. `go2v2 lanzar arriba:=false` = como antes.

## 31/10 tarde: arreglos despues de probar en el perro

- **`go2v2 lanzar` no arrancaba** ("launch configuration 'autocalib' does not exist"): en el launch se usaba el arg antes
  de declararlo. Arreglado. Nuevo `pruebas/prueba_launch.py`: revisa todos los .launch sin ROS (orden de los args y los
  `$(eval ...)`) con las combinaciones que usa go2v2.
- **RViz negro**: los mapas en RViz volvieron a `Points` (con `Flat Squares` el 3D quedo negro en la laptop).
- **El mapa del SLAM salia INCLINADO ~7 grados** (medido en la sesion de las 13:28: el piso derecho en la nube, 1.4 grados,
  pero 7-8 grados en el mapa; el perro "bajaba" 35 cm en 3 m). FAST-LIO toma la vertical del acelerometro del L1 al
  arrancar y ese acelerometro tenia un sesgo de ~1 m/s2. Ahora go2_sensores, en el rato QUIETO del arranque (el mismo
  del sesgo del giro), compara la vertical del L1 con la de la IMU del CUERPO del Go2 y le resta esa diferencia a lo que
  manda a FAST-LIO (`corregir_acel`, tope 2 m/s2 / 15 grados). En `go2v2 estado` -> `/go2/sensores_estado` -> `acel_l1`.
  **Arrancar con el perro PARADO y quieto ~3 s** (como siempre).

## 31/10 mediodia: MAPA HD (el mapa nitido, desde lo crudo)

Desde ahora **cada sesion se graba sola en crudo** (go2_mapa: cada nube del SLAM en el marco del cuerpo + la pose del
SLAM de ese instante, ~3-4 MB por minuto, tope 4 GB en `~/.go2_v2/sesiones/`). Con eso, **`go2v2 mapa-hd`** rehace el
mapa entero desde lo crudo (`go2_v2/mapa_hd.py`, solo numpy, corre en el Docker con o sin el perro):

1. **Cierra lazos**: cuando el perro vuelve a pasar por un lugar, alinea lo que ve ahora con lo que vio antes (busqueda
   2D de giro y corrimiento + ICP punto-plano de 4 grados) y reparte la correccion por todo el camino (grafo de poses;
   los lazos dudosos pesan menos). **Se va el mapa doble.** Un pasillo largo no fija el avance: el ICP lo sabe y el
   grafo tambien.
2. **Saltos del SLAM** (el "salto 4.84 m"): corta ahi y une los dos tramos solo si VARIOS lugares reconocidos (scan
   context: huella del lugar que no depende del rumbo) dicen la misma correccion. Si no se puede, deja afuera el tramo
   chico y lo avisa.
3. **Limpia**: ruido suelto; **reflejos del porcelanato** (la casa en espejo DEBAJO del piso: un punto que el lidar vio
   A TRAVES de un piso que si vio; una escalera que baja se ve por encima del borde y queda); **gente y cosas que se
   movieron** (los rayos pasan por donde estaban DESPUES de la ultima vez que se los vio). Las patas de una mesa quedan.
4. **Nitido**: cada punto se proyecta sobre el plano de SU cara (las dos caras de una pared no se mezclan): paredes de
   1 punto de espesor. Piso nivelado.
5. Deja en `SESION/hd/`: **`visor.html`** (3D en el navegador, sin internet: girar, desde arriba, cortar el techo, color
   por altura / intensidad / gris, sombreado EDL como CloudCompare), **`planta.png`** (desde arriba), **`vista3d.png`**,
   `mapa_hd.pcd` (para localizar), `mapa_hd_color.pcd` (CloudCompare), `trayectoria.csv`, `informe.txt`.

```bash
go2v2 mapa-hd               # la ultima sesion (abre el visor)
go2v2 mapa-hd lista         # las sesiones grabadas
go2v2 mapa-hd 20261031_153000 usar   # y dejarlo como el mapa de 'go2v2 lanzar mapa:=ultimo' (localizar)
go2v2 mapa-hd crudo_2_v3    # el de un 'go2v2 reprocesar' (graba su sesion en el reproceso)
```

Con el perro andando, el mapa HD de la sesion actual aparece tambien en RViz (`MapaHD`, `/go2/mapa_hd`). RViz: el mapa en
vivo ahora en cuadrados de 5 cm, color por altura de verde agua a casi blanco (menos colores, se ve la forma).

Medido con una casa simulada (`pruebas/prueba_mapa_hd.py`: L1 simulado con ruido de 2 cm, SLAM con deriva, reflejos,
una persona caminando, paredes de 12 cm), contra la casa de verdad:

| | Mapa en vivo (go2_mapa) | Mapa HD |
|---|---|---|
| Distancia de cada punto a la pared/piso de verdad (mediana / p90) | 45 / 125 mm | **3.9 / 23.7 mm** |
| Puntos fantasma (mapa doble, a mas de 10 cm de todo) | 16.2 % | **0.17 %** |
| Reflejos debajo del piso | 942 | **47** |
| Pared de 12 cm: desvio de los puntos a su cara | 72 mm | **9 mm** |
| Persona caminando por la sala | (el en vivo tira todo lo visto < 5 veces: tambien lo real ralo) | **24 puntos de ~3.500** |
| Patas de la mesa (6 cm) | 31 puntos | **550** (quedan) |
| El SLAM salta 3.5 m y 25 grados a mitad de camino | mapa doble (p90 275 mm, 16.7 % fantasma) | **unido: p90 30 mm, 0.18 %** |
| Escalera que baja (3 escalones) | | queda el 93 % (se come un poco el canto del primero) |

Las imagenes: `pruebas/prueba_mapa_hd.py --guardar CARPETA` deja la planta, la vista 3D y el visor de la simulacion.

Ojo con lo que el L1 puede dar: ~21.600 puntos/s (un Livox Mid-360 da 200.000, un Ouster 1-2 millones). Las fotos de
FAST-LIO que se ven en internet son esos lidares. Con el L1 el mapa HD queda nitido donde el perro estuvo un rato y mas
ralo lejos o donde paso una sola vez: **para un mapa lindo, camina despacio y pasa 2 veces por cada lugar**.

## 31/10 manana: AUTOCALIBRACION EN VIVO

El perro se calibra SOLO mientras camina (manejado o navegando) y los valores se ajustan en vivo, de a poco y con topes
(`go2_v2/autocalib.py`, lo corren go2_patas y go2_sensores). Se guarda solo y se carga al lanzar.

| Que | Como se mide | Como se aplica | Tope |
|---|---|---|---|
| **Escala de las patas** (adelante, de lado, giro) | velocidad de Unitree contra la del SLAM, en ventanas de 0.4 s caminando parejo y con el SLAM bien agarrado | `/go2/vel_patas` sale corregida; a FAST-LIO (`/go2/vel_patas_slam`) solo con la escala confiable y si coincide con el SLAM (si resbala o lo empujan: se corta) | 0.4-3.0 |
| **Rotacion de la IMU del L1** | sus giros contra los de la IMU del cuerpo, con el tiempo alineado a 0.5 ms, cada 10 s, solo con movimiento en 2+ ejes | go2_sensores la gira a 0.1 grados/s (FAST-LIO no se entera) | 6 grados de la medida a mano |
| **Atraso de la IMU del cuerpo** | lo mismo | sus sellos se corren a 5 ms/s (sirve con `imu:=cuerpo`) | 0.25 s |
| **Montaje del L1** (rolido, cabeceo) | con el perro QUIETO: el piso que ve contra la vertical de la IMU del cuerpo | la nube se gira a 0.1 grados/s | 1.5 grados de `calibrar-lidar` |

```bash
go2v2 lanzar               # como siempre (autocalib:=false la apaga)
go2v2 autocalib            # OTRA terminal: en pantalla cuanto falta de cada cosa y QUE MOVIMIENTO hacer
go2v2 autocalib borrar     # empezar de cero
go2v2 reprocesar crudo_2   # sin el perro: tambien calibra con la grabacion (mira 'go2v2 autocalib' mientras corre)
go2v2 autocalib usar crudo_2_v3   # usar en el perro la calibracion sacada de esa grabacion
```

La primera vez, para que quede todo en ~2 minutos: camina recto adelante y atras 3-4 m varias veces, de lado 2-3 m,
gira en el sitio para los dos lados, y deja el perro quieto ~10 s en 2-3 lugares. La pantalla dice LISTO cuando esta.
Archivos: `~/.go2_v2/autocalib.yaml` (patas, atraso) y `~/.go2_v2/autocalib_sensores.yaml` (IMU del L1, montaje).
Pruebas: `pruebas/prueba_autocalib.py` (escala 1.84 -> 1.838; IMU 4 grados -> 0.1; montaje 1 grado -> 0.02; resbalon y
un solo eje no ensucian) y `prueba_autocalib_nodos.py` (dentro de los nodos, guardar/cargar, la pantalla).

## 31/10 madrugada: revision completa (SLAM, guardian, reflejos, escaleras)

Lo que se vio en la terminal (01:19): `PARO: el SLAM salto 4.84 m y 23 grados en 5.60 s` cada 2 s, alternando con
`datos al dia otra vez: sigo`; `MAPA en pausa: golpe (5.0 m/s2)` cada 1-2 s; `escalera: subida a 1.3-1.8 m` en la sala.
Revisado todo el camino de los datos. Las causas, de mas grave a menos:

| Problema | Causa | Arreglo |
|---|---|---|
| **El SLAM se perdia ("salto", mapa doble, torcido)** | FAST-LIO usaba la IMU del CUERPO, que llega **~60 ms corrida** respecto de la nube del L1 (medido en vivo por go2_patas: `imu_l1_vs_cuerpo: atraso -60 ms, correlacion 0.98`). FAST-LIO no lo corregia: en cada giro la nube "des-torcida" no encajaba | **FAST-LIO con la IMU del L1** (`imu:=l1`, por defecto): viene en el MISMO reloj que la nube (medido el 23/10) |
| La IMU del L1 "no servia" | Esta **girada ~122 grados** en su eje z respecto de la nube (CMU supone 180). El 30/10 se concluyo que la rotacion "era un error de tiempos": **no**. Medida 3 veces por separado (23/10 contra el lidar, 28/10 contra la IMU del cuerpo, 31/10 en vivo con el tiempo alineado): coinciden en 1-3 grados | go2_sensores la gira con esa rotacion (`transformacion.ROT_IMU_L1`, o la de `~/.go2_v2/imu_rot.yaml`: no la borres). Sin el sesgo del acelerometro de `go2v2 calibrar`, que con la rotacion buena inclinaba la vertical 4 grados |
| El mapa no crecia caminando | `golpe` saltaba con 5 m/s2: **caminando con el control**. Cada golpe = 1 s sin agregar nubes al mapa de FAST-LIO; al entrar a un lugar nuevo encajaba contra un mapa que no lo tenia | golpe = solo caidas (15 m/s2, 4 rad/s, 40 grados) |
| Velocidad de las patas en el SLAM | Entraba como medida con ruido de 2 cm/s, sin haber medido nunca su escala (la v1 tuvo que multiplicarla por 1.84 a mano) | **apagada** (`go2.vel_patas: false` en `config/fastlio_l1.yaml`) hasta medirla con una grabacion. El ZUPT (quieto = velocidad 0) sigue |
| Reflejos del porcelanato | ~100 puntos por nube DEBAJO del piso (imagen espejo de paredes y muebles) entraban al SLAM, al terreno y al mapa | go2_sensores los saca antes del SLAM: mas de 6 cm (+1.5 cm por m) bajo el piso medido, a mas de 1.2 m. Mas cerca quedan (una escalera que baja se tiene que ver). Con el perro inclinado > 12 grados (escalera) no filtra |
| Barridos de varios segundos | Al arrancar o despues de un corte el L1 manda UNA nube con puntos de hasta 6.6 s (crudo_1): FAST-LIO integraba todo eso | go2_sensores deja los ultimos 0.11 s de un barrido largo y corre el sello |
| `PARO: SLAM salto ...` cada 2 s | Con el PS4 "sin evasion" el modo manual se prende y apaga con el stick: cada vez repetia PARO / "sigo". Y un hueco sin nube CAMINANDO (4.84 m en 5.6 s = 0.86 m/s) contaba como salto: el perro no caminaba solo NUNCA MAS | Un solo aviso. A traves de un hueco, si las patas dicen que camino eso, no es salto |
| `el SLAM se mueve con el perro QUIETO (2 cm y 3.6 grados)` | "quieto" de las patas deja girar hasta 4.6 grados/s (el perro se acomoda) y el SLAM lo veia bien | deriva solo por posicion (8 cm en 2 s) |
| Freno con nada delante | 5-46 puntos "a 0.0 m de la nariz, 25 cm de alto" con el perro quieto en la sala: la carcasa de la cabeza | el freno de la nube ignora lo que esta a menos de 22 cm del L1 |
| **Se ponia a "subir" un sillon / girar 180 frente a un reflejo** | La maniobra de escalera arrancaba sola con cualquier "subida" delante yendo hacia adelante, o con la meta "del otro lado" de una "bajada". El terreno ve escaleras falsas en la sala | Arranca sola SOLO si la meta esta en OTRO PISO (35+ cm de altura) o con `go2v2 bajar-escalera` |
| CPU | FAR + terrainAnalysisExt corrian siempre (80 ms por actualizacion) aunque las rutas las hace A* | FAR solo con `ruta:=true` o `planificador:=far`. RViz siempre el mismo (boton Goalpoint -> A*) |
| Reiniciar el SLAM pedia la terminal | | **SHARE + L1** en el control (perro parado y quieto) = `go2v2 slam-reset` |

**Probar la grabacion sin el perro** (el SLAM de verdad, con RViz):

```bash
go2v2 reprocesar crudo_2                 # como 'go2v2 lanzar' ahora (IMU del L1)
go2v2 reprocesar crudo_2 imu:=cuerpo     # como antes: compara los dos mapas en RViz
# queda en ~/.go2_v2/reproceso/<nombre>_<variante>/ (mapa_ultimo.pcd, tray/, launch.log)
```

**En el perro**: `go2v2 lanzar` (no hace falta `go2v2 instalar`), perro PARADO y quieto ~3 s al arrancar. En
`go2v2 estado`: `/go2/patas_estado` -> `imu_l1_vs_cuerpo.rot_grados` tiene que dar **0-5** (si da mas, avisar);
`/go2/sensores_estado` -> `reflejos.sacados_por_nube`. Volver a lo de antes: `go2v2 lanzar imu:=cuerpo`.

Pruebas nuevas: `pruebas/prueba_limpieza.py`, `prueba_guardian_31oct.py`, `prueba_escaleras_31oct.py` (+ las 23 de antes).

## 31/10: el SLAM ya no salta en un hueco de la nube; bajadas y bordes falsos fuera

Lo que mostraron `go2v2 que-ve` y el log del perro, y lo que se cambio:

- **"El SLAM salto 2.35 m"** (y 1.09 m) con el perro quieto: justo antes, **"la nube del L1 no llega hace 1.3 s"**.
  Cuando la nube vuelve, FAST-LIO integra la IMU sola todo el hueco de una vez; 1-2 grados de error en la vertical son
  0.2-0.4 m/s2 de mas: **metros en 3 s**. Simulado (`pruebas/sim_hueco_fastlio.py`, FAST-LIO de verdad, 3 s sin nube):
  quieto **205 cm -> 1 cm**, caminando **270 cm -> 1 cm**. Ahora en un hueco la pose sigue a velocidad constante (cero
  quieto, la de las patas caminando) y el giro con el giroscopio. `go2.hueco` en `config/fastlio_l1.yaml`.
  **Necesita `go2v2 instalar`** (recompila FAST-LIO; baja el codigo de GitHub).
- **"bajada a 0.96-1.6 m, 2 escalones de ~13 cm"** en la sala (y eso bloquea 1.8 x 1.9 m delante: no avanza): desde
  36 cm de alto los escalones de una escalera que baja estan **tapados por el borde** (con el borde a 1 m no se ve
  ninguno). Lo que se veia eran **imagenes espejo** en el porcelanato de lo de abajo de un sillon o una cama (13 y 26 cm),
  pegadas a donde termina el piso. Ahora una bajada tiene que ser visible (fuera de la sombra del borde) y, si en la
  misma celda se ve el piso del perro, lo de abajo es reflejo. Una escalera de verdad se detecta con el borde a menos
  de ~0.6 m (antes de eso frena el "sin datos" del hueco). Parametros `sombra` y `espejo` de go2_terreno.
- **Bordes sueltos** salpicados a 1.5-2.5 m (celdas con 2-3 puntos): una celda de borde sin ninguna vecina de borde y
  con menos de 6 puntos ya no es obstaculo (`borde_solo_min`). Una caja o un muro de verdad siguen.
- `go2v2 diagnostico` ahora guarda tambien la CPU de la laptop cada 5 s (`cpu.txt`): los huecos de la nube pueden ser
  la laptop a full.

## 30/10 noche: ubicarse en el mapa por las paredes, calibrar el L1, ver por que frena

**Lo que pasaba y por que** (simulado con FAST-LIO de verdad; `pruebas/sim_giro_fastlio.py`, `sim_ubicar_fastlio.py`):

- **"Solo con rotar el cuerpo se corre en RViz"**: en un pasillo, o con una sola pared a la vista, el lidar NO ve el
  avance a lo largo. Girando en el sitio la pose se iba 50 cm; moviendo el cuerpo con las patas quietas, 40 cm. Y si el
  L1 esta montado **3 grados** distinto de lo que dice el URDF (tolerancia normal), **3 metros**. En una pieza cerrada
  nada de esto pasa (1 cm): por eso a veces si y a veces no.
- **"Algo a 2 m y ya se reniega"**: en un **piso brillante** (porcelanato, encerado) el L1 ve reflejos: puntos sueltos
  por DEBAJO del piso. go2_terreno tomaba ese punto como el "piso" de su celda: el piso de verdad salia "alto"
  (obstaculo) y las celdas de al lado como BORDE. Con 5 reflejos a 1.3-2.5 m: **103 puntos de pared que no existe**
  delante del perro. Ahora: 0. No es la unica causa posible: `go2v2 que-ve` dice cual es (abajo).
- **El mapa se ensuciaba con cualquier deriva** porque se arma mientras camina. Lo "industrial" (como la app de
  Unitree): mapear una vez, guardar, y despues solo **ubicarse** en ese mapa, que ya no se toca.

| | antes | ahora |
|---|---|---|
| Velocidad de las patas | solo "quieto" (ZUPT) | **tambien caminando y girando** (`/go2/vel_patas` -> FAST-LIO) |
| Giro 180 en un pasillo | 50 cm (3 m con el L1 torcido 3 grados) | **5 cm** (23 cm torcido; ~0 calibrado) |
| Mover el cuerpo quieto (pasillo) | 40 cm | **6 cm** |
| Montaje del L1 | el del URDF, sin revisar | **`go2v2 calibrar-lidar`**: piso vs gravedad, girando el perro; se aplica solo |
| Distancias del L1 | sin revisar | contra tu cinta (ancho entre paredes o una pared) |
| Piso brillante | reflejos = paredes falsas a 1-2 m | el piso de cada celda necesita apoyo (otro punto a < 4 cm) |
| Mapa guardado | habia que arrancar en el MISMO lugar | **se ubica solo mirando las paredes**, en cualquier lugar; el mapa queda **congelado** |
| Lo levantan y lo dejan en otro lado | mapa doble | `perdido` en ~3 s (el guardian no lo deja caminar) y **`go2v2 ubicar`** lo encuentra |
| "Por que no avanza" | adivinar | **`go2v2 que-ve`**: lo que hay delante y que regla lo frena, en vivo, con foto |

Simulado de punta a punta (FAST-LIO + go2_ubicar de verdad, casa de 9 x 7 m): arranca a 6 m del origen del mapa
mirando para otro lado -> **ubicado en 4 s, error 0.1 cm**; gira 120 grados -> 0.1 cm; lo "secuestran" a otra pieza ->
`perdido` -> `go2v2 ubicar` -> 0.3 cm. Busqueda global en la casa: 0.3-0.5 s.

**Como usarlo** (una vez: `go2v2 instalar`, recompila FAST-LIO con las patas y el mapa previo):

```bash
# 1) CALIBRAR el L1 (una vez, o si lo golpeaste). Con la v2 lanzada, perro de pie en una pieza:
go2v2 calibrar-lidar                # te pide girarlo 3 veces ~90 grados con el control y medir una pared con cinta
go2v2 calibrar-lidar ancho=2.43     # o ya con el ancho medido entre dos paredes paralelas
#    guarda ~/.go2_v2/calib_lidar.yaml -> relanzar (go2v2 detener; go2v2 lanzar) y correrlo otra vez: ~0
# 2) MAPEAR la casa una vez, con calma (manejando o 'go2v2 explorar'), y guardar:
go2v2 mapa
# 3) De ahi en adelante, LOCALIZACION en ese mapa (perro parado y quieto al lanzar; en cualquier lugar de la casa):
go2v2 lanzar mapa:=ultimo           # mapa_fijo:=false = suma las piezas nuevas que vea
go2v2 ubicar                        # si lo moviste con todo apagado y no se ubico, o si dice 'perdido'
#    o en RViz: boton '2D Pose Estimate' -> flecha donde esta el perro y hacia donde mira
# 4) Si frena sin razon:
go2v2 que-ve                        # 'f' + Enter = foto desde arriba; al salir copia todo a ~/go2v2/diagnostico
```

En `go2v2 estado`: `/go2/ubicar_estado` (modo `ubicado`/`dudoso`/`perdido`, `coincide` = fraccion de lo que ve que cae
sobre las paredes del mapa: sano 0.6-0.9), `/go2/fastlio_estado` (`vel_patas` subiendo al caminar, `ubicado`,
`congelado`), `/go2/patas_estado` (`vel_cuerpo`).

Archivos nuevos: `go2_v2/localizar.py` + `ubicar_nodo.py` (go2_ubicar), `calib_lidar.py` + `calibrar_lidar_nodo.py`,
`que_ve.py`; FAST-LIO: velocidad de las patas, mapa previo congelado, pose inicial (`docker/fastlio/go2_fastlio.patch`).
Pruebas: `prueba_localizar.py`, `prueba_calib_lidar.py`, `prueba_que_ve.py`, `prueba_terreno.py` (reflejos),
`prueba_guardian.py` (ubicacion), `sim_giro_fastlio.py --mundo pasillo [--sin-vel] [--montaje 0,3]`,
`sim_ubicar_fastlio.py` (los dos ultimos con ROS + FAST-LIO).

## 30/10: SLAM nuevo (FAST-LIO2 + patas) y arreglos del giro

**Lo que fallaba** (empujon -> el perro quieto pero el mapa corriendose; "no paso" girando cuando si pasaba):

- **Point-LIO nunca vio la aceleracion de verdad.** CMU le pone la aceleracion en cero y go2_sensores la cambiaba por
  la gravedad. Asi el SLAM solo sabe la velocidad por el lidar: despues de un empujon, frente a una pared o en un
  pasillo, nada le dice que el perro paro y la pose se sigue corriendo (la raya en RViz).
- **La "IMU del L1 girada 57 grados" era un error de tiempos.** Se comparaban las dos IMU por hora de LLEGADA a la
  laptop; un atraso de 40-60 ms entre ellas inventa una rotacion de ese tamaño alrededor del eje vertical (probado en
  `pruebas/prueba_patas.py`). Ya no se usa (`~/.go2_v2/imu_rot.yaml` se puede borrar).
- **El guardian paraba giros buenos** ("gira en el sitio hace 6 s ... no ve camino libre"): cerca de la meta un giro de
  180 grados tarda mas de 6 s, y despues no se soltaba nunca (ni con una meta nueva).
- **El planificador tomaba 1-2 puntos sueltos del L1 como pared**: con dos en las diagonales del perro no lo dejaba girar.
- Con el SLAM corrido, las **pisadas borraban paredes reales** (5 min) y el **mapa 3D se embarraba para siempre**.

**Lo nuevo:**

| | antes | ahora |
|---|---|---|
| SLAM | Point-LIO, aceleracion en cero / solo gravedad | **FAST-LIO2** con la IMU **real del cuerpo** del Go2 (`slam:=pointlio` = antes) |
| Perro quieto | nada | **go2_patas**: las patas + IMU dicen "quieto" -> FAST-LIO pone la velocidad en 0 (**ZUPT**) |
| Mapa | se sumaba todo | solo nubes sanas: ni golpes/caidas (`/go2/mapa_ok`) ni con el SLAM dudoso; 3 cm, RViz a 5 cm |
| Relojes | desfase fijo del primer segundo | seguido (los relojes se corren ~60 ms cada 10 min); IMU del cuerpo con el tick del MCU |
| Giro en el sitio | quieto a los 6 s, para siempre | para solo si **manda girar y no gira**; reintenta a los 5 s; una meta nueva lo suelta |
| Deriva | nada la veia | el guardian frena si el SLAM se mueve con el perro quieto (`deriva` en `go2v2 estado`) |
| Obstaculos | 1 punto = pared | necesita compania (3 puntos en 15 x 15 cm); pata de silla si, ruido no |

Simulacion con FAST-LIO de verdad (`pruebas/sim_empujon_fastlio.py`, empujon de 35 cm y despues quieto):

| mundo | caso | se corre quieto despues del empujon |
|---|---|---|
| pasillo (el lidar no ve el avance) | IMU sin aceleracion (lo de antes) | 2 cm/s (28 cm/s antes del empujon, y el empujon no lo vio) |
| pasillo | FAST-LIO solo, sin las patas | 55 cm/s |
| pasillo | **FAST-LIO + patas (ZUPT)** | **0.2-0.3 cm/s** |
| sala (el lidar ve todo) | los tres | < 0.1 cm/s |

O sea: en una pieza normal cualquiera anda; lo que lo hace firme cuando el lidar no alcanza son **las patas**.

**Usar** (una vez: `go2v2 instalar`, compila FAST-LIO: unos minutos mas):

```bash
go2v2 lanzar                 # FAST-LIO + patas. Perro PARADO y quieto ~1 s al lanzar (nivela el mapa)
go2v2 lanzar slam:=pointlio  # lo de antes
go2v2 lanzar imu:=l1         # FAST-LIO con la IMU del L1 (ver imu_l1_vs_cuerpo abajo)
go2v2 estado                 # /go2/patas_estado: quieto, motivo, hora (tick), imu_l1_vs_cuerpo
                             # /go2/fastlio_estado: efectivos (puntos que encajan), zupt, saltadas, vel
                             # /go2/guardian_estado: deriva, no_gira
```

Que mirar la primera vez: con el perro parado `quieto: true` y `zupt` subiendo; empujalo y tiene que volver a
`quieto` en ~1 s con la pose firme (`go2v2 deriva 20`). `imu_l1_vs_cuerpo` dice el atraso real y la rotacion real
entre la IMU del L1 y la del cuerpo (con el tiempo alineado): mandamelo.

(30/10 noche: hecho: la velocidad de las patas caminando y la localizacion en un mapa guardado, arriba.) Gazebo no sirve para ver el mapa del perro real (es un simulador, no un visor): el mapa se ve en
RViz, display **Mapa** (ahora opaco, 5 cm, color por altura).


La v2 cambia el corazón de la navegación por el **autonomy stack de CMU para el Go2**
([jizhang-cmu/autonomy_stack_go2](https://github.com/jizhang-cmu/autonomy_stack_go2)). Es el de los
videos donde alguien se le cruza al perro y este lo esquiva en diagonal sin detenerse.

| | v1 (Nav2 propio) | v2 (CMU) |
|---|---|---|
| Odometría | patas × 1.839 (escala corregida a mano) | **FAST-LIO2** con la IMU del cuerpo + patas (30/10; antes Point-LIO) |
| Evasión | MPPI a 15 Hz + costmaps + collision_monitor | **planificador local con cientos de trayectorias precalculadas, a ~100 Hz**: elige otra en el acto, sin replanificar |
| Rutas largas | SmacPlanner2D + BT de Nav2 | **FAR planner** (grafo de visibilidad que se arma mientras camina) |
| Movimiento | gira y avanza | avanza, gira **y se desliza de lado** cerca de los obstáculos (omnidireccional) |
| Le habla al perro | driver (Python) | **go2_guardian**: Move a 50 Hz y StopMove si deja de recibir órdenes por 0.25 s |
| ROS | Jazzy, en tu PC | **Humble, dentro de Docker** (igual que en la Jetson de la mochila) |

La v1 queda intacta: sigue en `~/go2nav_ws` (comando `go2`) y en la rama `claude/v1-checkpoint` del
repo. **No corras las dos a la vez**: las dos le mandarían órdenes al perro, así que `go2v2` se niega
a arrancar si ve la v1 corriendo.

## Qué agrega go2_v2 encima de CMU

- **go2_sensores**: hace la misma cuenta que el `transform_everything.py` de CMU (probada número
  por número contra la original en `pruebas/prueba_transformacion.py`), pero vectorizada. Tarda
  ~1–2 ms por nube; la original iba punto por punto en Python y es la "demora de más de 1 s" que
  CMU reporta en laptops. Además, la IMU no arranca hasta conocer el desfase de relojes.
- **go2_guardian**: es el único nodo que le habla al perro. Hace esto:
  - Pone límites duros de velocidad.
  - Tiene un watchdog: si el planificador se cae, StopMove en 0.25 s.
  - **Frena si Point-LIO o el mapa de terreno dejan de llegar.** El seguidor de CMU sigue mandando
    la última velocidad aunque Point-LIO se caiga, y el perro caminaría a ciegas.
  - No camina mientras se está parando o echando.
  - Maneja los estados acostar, levantar, bloquear, pausa y recuperar, desde el PS4 o por comando.
  - Apaga la evasión de obstáculos de Unitree, que frenaba al perro.
  - Manda un StopMove final al cerrarse con Ctrl+C.
- **Comandos** `go2v2 ir / guardar / puntos / parar / estado`.
- **Pruebas sin ROS** en `pruebas/`: la matemática contra la original de CMU, la lógica del
  guardián, y los tres nodos corriendo con un ROS simulado.

## Instalar (una vez)

```bash
cd ~/go2v2                 # esta carpeta
./go2v2 instalar           # construye la imagen (15-25 min la primera vez) y deja el comando 'go2v2'
go2v2 red                  # buffer de red grande para las nubes del L1 (pide sudo)
go2v2 calibrar             # IMU del L1: perro DE PIE y con 1 m libre (pasitos, quieto, gira 20 s)
```

Si `docker` pide sudo: `sudo usermod -aG docker $USER` y cierra sesión (o reinicia).

## Usar

```bash
go2v2 lanzar               # SLAM + evasión + rutas + RViz
go2v2 lanzar velocidad:=0.6 ruta:=false
```

En RViz, el botón **Goalpoint** manda al perro a donde hagas clic. Si alguien se cruza, lo esquiva.
También desde otra terminal:

```bash
go2v2 ir 3 1.5             # metros desde donde arrancó el perro (x adelante, y izquierda)
go2v2 guardar cocina ; go2v2 ir cocina
go2v2 parar                # deja de navegar
go2v2 pausa                # freno de emergencia (otra vez para seguir)
go2v2 estado               # demora, Hz, pose, estado del guardián
```

**Control PS4** (por defecto SIN evasión: manejas tú; OPTIONS cambia a CON evasión):

| Botón | Qué hace |
|---|---|
| Stick izquierdo | Moverse: adelante / atrás / derecha / izquierda (de lado) |
| Stick derecho | Girar |
| CRUZ | Acostar |
| TRIÁNGULO | Levantar |
| CÍRCULO | Pausa (freno de emergencia; otra vez para seguir) |
| OPTIONS | Sin evasión ↔ con evasión (mismos sticks; CMU esquiva solo) |
| L2 sostenido | Modo autónomo (sigue la meta) |
| R1 | Borra el mapa de terreno |
| L1 | Borra el grafo de rutas de FAR (lo de CMU) |
| SHARE + CUADRADO | Bloquear / desbloquear |
| SHARE + CÍRCULO | Recuperar (RecoveryStand: se cayó o quedó raro) |
| PS | Ir al puesto docking (aruco 0) y acostarse; otra vez = cancelar (01/11) |
| CUADRADO | Ir al puesto escalera (aruco 1) y sentarse; otra vez = cancelar (01/11) |

**Llegada a la meta** (no hace falta exactitud): de frente la da por llegada a 50 cm del centro (~15 cm de
la nariz); si queda al costado o atrás, a 70 cm, sin girar en el sitio. Desde 1.5 m frena en rampa y al llegar se queda quieto hasta otra
meta (o hasta que muevas el control). Ajustes en `config/guardian.yaml` (`llegada_suave`, `frenar_desde`...).

## Manejar con el teclado y armar el mapa

Con `go2v2 lanzar` corriendo, en otra terminal:

```bash
go2v2 manejar              # WASD: W/Q/E con evasion, A/D girar, S atras, Z/C de lado, ESPACIO frena
go2v2 mapa                 # guarda el mapa armado en ~/.go2_v2/mapas/mapa_FECHA.pcd (o G en el teclado)
go2v2 mapa-borrar          # empezar el mapa de cero
```

Mantener la tecla = camina; soltarla = frena. El mapa se ve en RViz (display **Mapa**, color por altura).
El .pcd se abre con CloudCompare u Open3D. Todavia es solo para verlo: la navegacion no lo recarga.

## Armar el mapa solo (exploracion)

```bash
go2v2 explorar             # va solo a los bordes de lo que no conoce; al terminar guarda y vuelve al inicio
go2v2 explorar parar       # cortar (tambien go2v2 parar o una meta en RViz)
```

En RViz, **Fronteras** (naranja): los bordes candidatos; la meta que eligio aparece como goal. `go2v2 estado`
muestra bordes, visitados, salteados y minutos. Reglas (go2_v2/explorar.py):
- solo cuenta un borde que da a algo GRANDE sin conocer (los huequitos del piso ralo del L1 no)
- de los mejores 8 elige el de CAMINO mas corto (A*), no el mas cerca en linea recta
- si en 20 s no se acerca (puerta cerrada, trabado, el freno de cercania), lo saltea
- pausa (CIRCULO), acostado o frenado por el guardian: espera, no lo cuenta como trabado
- si lo manejas con el control, se pausa; al soltarlo 3 s, retoma solo
- termina cuando no quedan bordes o a los 15 min; guarda el mapa, vuelve a donde empezo y lo guarda otra vez
  (para usarlo: el perro en ese mismo lugar y mirando igual, `go2v2 lanzar mapa:=ultimo`)

## Esquivar (26/10: a veces se iba de frente contra una persona)

Tres cosas, ninguna es "subir o bajar la resolucion" del lidar:

- **Pisadas solo con fantasmas confirmados**: antes, por donde el perro ya habia caminado se borraba todo
  lo bajo (< 70 cm) PARA SIEMPRE: si una persona se paraba ahi, sus piernas desaparecian. Ahora solo se
  borra una celda si el cuerpo del perro estuvo encima MIENTRAS el mapa decia que habia algo (eso prueba
  que era un fantasma). Lo que aparece despues (una persona) se ve normal.
- **Zona ciega del lidar 0.5 -> 0.3 m** (`ciego:=0.5` vuelve a CMU): Point-LIO tiraba todo lo que estaba a
  menos de medio metro del L1 (va en la nariz); el mapa recordaba a la persona 2 s y despues el perro
  avanzaba. La caja que borra las propias patas ahora llega a +5 cm delante del L1 (`caja_adelante`).
- **Freno de cercania** en el guardian (config/guardian.yaml, `freno_*`): si hay algo a menos de ~30 cm
  (+40 cm por m/s) de la nariz, la cola o el costado hacia donde se mueve, no se mueve hacia ahi (girar y
  alejarse si). Es aparte del planificador. No aplica manejando sin evasion. `go2v2 estado`: "freno".
- Al girar en el sitio revisa que la cola/cabeza no barra nada (`revisar_giro:=false` vuelve a CMU).

## Fantasmas del lidar

**Calibrar el filtro** (una vez por lugar/perro, queda guardado en `~/.go2_v2/fantasmas.yaml`):

```bash
go2v2 calibrar-fantasmas          # con 'go2v2 lanzar' corriendo: se para, da UNA vuelta despacio (~20 s)
go2v2 lanzar calibrar_fantasmas:=true   # o que lo haga solo al lanzar
```

Separa lo real (aparece en muchas nubes) del ruido (puntos sueltos) y elige `min_puntos` y `ventana`: el
que mas ruido saca guardando >= 97 % de lo real. Deja ~1 m libre alrededor; mejor cerca de paredes y muebles.


El L1 tira puntos sueltos que el planificador toma como obstaculos. Dos reglas:

- **go2_fantasmas**: un punto cerca del perro se queda solo si tiene compañía en las últimas nubes (0.5 s)
  en su vecindario de 30 cm. 28/10: **suave por defecto** (`fantasmas_min_puntos` 2: solo se va un punto
  sin NADA alrededor). Los fantasmas venían sobre todo del domo del L1 sucio; con el domo limpio, un
  filtro fuerte se comía paredes ralas. Si vuelven: limpia el domo; `fantasmas_min_puntos:=4` filtra
  más; `fantasmas_calibrado:=true` usa lo de `go2v2 calibrar-fantasmas`; `filtro:=false` lo apaga.
- **Paredes por "sin datos"** (la causa de que GIRARA sin parar): CMU pone una pared en cada cuadro de
  20 cm entre 0.3 y 1.8 m delante del perro con menos de 10 puntos. Esa zona va pegada al perro: si
  gira, la pared gira con el y vuelve a quedar delante. Aca solo cuenta un cuadro SIN ningun punto y
  hasta 1 m (`terreno_min_puntos:=10 terreno_sin_datos_hasta:=1.8` vuelve a CMU). Un hueco real o
  un piso 0.6 m mas abajo siguen frenando.
- **Anti-giro** (guardian): si gira en el sitio mas de 6 s sin avanzar, se queda quieto y avisa
  (`parado_por` en `go2v2 estado`). En manual (A/D del teclado, R2) no aplica.

## Pasar por lugares angostos

CMU revisa choques en un radio de 0.55 m x la escala del camino: con su escala minima (0.5) el perro
necesita ~0.55 m libres. Aca baja hasta 0.45 (~0.5 m) en pasos de 0.1, solo si no hay camino mas ancho
(`escala_min:=0.5` = CMU). FAR (rutas largas) usa un perro de 0.45 m en vez de 0.6
(`ancho_ruta:=0.6` = CMU).

Si igual queda basura: R en el teclado o R1 en el PS4 borra el mapa de terreno.

## Metas, SLAM y protecciones (26/10)

- **go2_metas**: metas a menos de 3 m y con la linea recta libre van DIRECTO al planificador local; el
  resto con FAR, y al acercarse pasa a directo para llegar a la meta exacta. Si FAR pasa 4 s sin dar
  ruta (meta en la escalera, otro piso, detras de algo cerrado) el perro se queda quieto y avisa.
  `directo_max:=0` = todo con FAR, como CMU.
- **`go2v2 slam-reset`**: reinicia Point-LIO (y FAR, terreno y mapa) sin relanzar todo. El perro PARADO
  y quieto. El origen pasa a ser donde esta el perro: los puntos guardados dejan de valer.
- El guardian frena (y dice por que en `go2v2 estado` -> `parado_por`) si:
  - deja de llegar la nube del lidar (0.5 s) o el mapa de terreno;
  - el SLAM salta (se mueve mas rapido de lo que el perro puede);
  - el SLAM no coincide con el perro: girando en el sitio, el centro de giro debe quedar detras del
    lidar (sano ~0.2 m). Si no, el mapa quedo corrido -> `go2v2 slam-reset`;
  - el perro se acosto o se cayo: acostado el L1 mira al piso y el SLAM se pierde -> `slam-reset`;
  - gira en el sitio mas de 6 s, o da vueltas 8 s sin alejarse 0.5 m (hasta una orden nueva).
  En manual (teclado A/D/S/Z/C, R2 del PS4) igual se puede mover.
- **`go2v2 diagnostico 60`**: graba lo que decide la navegacion en `~/go2v2/diagnostico` (ya achicado)
  para revisarlo.
- **`go2v2 deriva 20`**: con el perro quieto, cuanto se corre el SLAM.
- Obstaculos desde 20 cm de alto (CMU: 30; el R1 acostado era invisible): `altura_obstaculo:=0.3`.

## Escaleras, pisos y mapa nivelado (28/10)

Lo que se encontró con la grabación `crudo_2` (subió y bajó la escalera 2 veces):

- **La IMU del L1 está girada ~57° respecto del cuerpo** tal como la interpreta CMU. El eje vertical
  coincide (por eso `go2v2 calibrar`, que gira en el piso, no lo ve), pero cabeceo y rolido quedan
  mezclados: en la escalera Point-LIO giraba la pose para el lado equivocado (hasta 20–28°) y el mapa
  salía chueco y los escalones "embarrados". **go2_sensores ahora mide esa rotación solo**, comparando el
  giroscopio del L1 con el del cuerpo del Go2 mientras camina, y la guarda en `~/.go2_v2/imu_rot.yaml`
  (se usa desde el lanzamiento siguiente; ya viene medida para tu perro). Si cambia, avisa en el log.
- **El sesgo del giroscopio del L1** (lo que mide quieto) cambia de un día a otro: con la rotación ya bien,
  lo que quedaba sin corregir inclinaba el mapa ~0.15°/s. Ahora se mide cada vez que el perro está quieto
  (la IMU del cuerpo dice que no gira) y se resta. Por eso al lanzar: **perro PARADO y quieto ~2 s**.
- **Mapa nivelado con la gravedad de verdad**: Point-LIO recibe todo el tiempo la vertical de la IMU del
  cuerpo del Go2 (`nivelar:=gravedad`; `go2v2 lanzar` lo elige solo cuando ya está medida la rotación). Si
  todavía no está medida: `nivelar:=inicio` (arranca nivelado y después como CMU). `nivelar:=false` = CMU.
  `go2v2 estado` → `nivel.mapa_inclinado` (pocos grados) y `nivel.sesgo_giro`. Si el log avisa que el mapa
  se inclinó: con el perro PARADO y quieto, `go2v2 slam-reset` (lo vuelve a nivelar).
- **Terreno nuevo (go2_terreno)** en lugar del de CMU: los escalones de 8–22 cm se pisan, un desnivel
  mayor es borde (obstáculo), y detecta la escalera que tiene delante: subida o bajada, distancia,
  dirección y altura del escalón (`go2v2 escalera`). Para que cuente como escalera: dos o más escalones
  parecidos de 12–22 cm, huellas de 18–45 cm, 40+ cm de ancho, y vista en 3 de los últimos 5 cálculos (con el
  ruido del L1 aparecían "escaleras" de 9 cm parado en el piso). Un piso inclinado no cuenta.
  `go2v2 lanzar terreno_cmu:=true` vuelve al de CMU.
- **Subir**: de frente. Si el planificador va hacia una subida, el perro se alinea perpendicular a los
  escalones y sube recto, hasta quedar horizontal arriba.
- **Bajar**: el planificador nunca se tira de frente escalera abajo (la bajada es obstáculo para él).
  Cuando la meta está del otro lado o más abajo (o con `go2v2 bajar-escalera`), **go2_escaleras** se
  acerca de frente hasta 60 cm del borde, **gira 180° y baja en reversa** a 0.2 m/s, recto y centrado,
  hasta quedar horizontal abajo. Después sigue el planificador.
  - Las palancas del control la cortan siempre; también `go2v2 escalera-cancelar`.
  - Se para y queda quieto si se inclina de costado más de 22°, cabecea más de 40°, tarda más de 90 s,
    recorre más de lo esperado o no encuentra los escalones (el log dice por qué).
  - `go2v2 lanzar v_baja:=0.15` más lento; `escaleras:=false` la apaga.
- **Mapa de rutas (A\*) que no borra paredes**: antes una sola nube "sin pared" borraba una pared vista
  100 veces (así "no veía ciertos muros"). Ahora cada celda acumula evidencia: una pared necesita ~1 s de
  nubes seguidas sin ella para borrarse; una persona que se va se limpia igual de rápido.
- **Una grilla por piso**: al subir o bajar más de 1.2 m cambia de grilla (el log dice `PISO: ...`), así
  los mapas de cada piso no se mezclan. En RViz la escalera se ve gris.

**Primera prueba en la escalera** (con alguien al lado del perro, listo para las palancas):

0. Una sola vez: `go2v2 instalar` (agrega los nodos nuevos a la imagen; tarda poco).
1. `go2v2 lanzar` con el perro parado y quieto en el piso de abajo; espera 10 s. En el log tiene que decir
   `NIVELADO (gravedad)` y `rotada 57 grados (medida contra la IMU del cuerpo)`.
2. Sube de frente: meta en RViz arriba de la escalera. Mira que se alinee y suba recto.
3. Arriba, `go2v2 bajar-escalera` y una meta abajo. Tiene que acercarse al borde, girar 180° y bajar en
   reversa. Si algo no te gusta: palancas (corta al instante).
4. `go2v2 escalera` muestra lo que ve (tipo, distancia, escalones) y el estado de la maniobra.

## Simulador (sin el perro)

Usa el entorno 3D de CMU (Unity) con un robot simulado. Corre la misma navegación y el mismo
guardián, y queda aislado del perro: usa otro dominio DDS, el 42.

1. Baja el entorno de Unity de CMU: [carpeta de CMU en Google Drive](https://drive.google.com/drive/folders/1CeAA5aeXCk8Sh3ZuJR7UME6sQZFuaorf).
2. Descomprímelo para que quede `~/.go2_v2/unity/environment/Model.x86_64`, con `map.ply` y el
   resto al lado.
3. Lánzalo:
   ```bash
   go2v2 sim                  # o: go2v2 sim ruta:=false velocidad:=0.8
   ```

Desde otra terminal funcionan `go2v2 ir / guardar / parar / pausa / estado`. El PS4 y los botones
de RViz también.

| Se prueba en el simulador | No se prueba (necesita el perro) |
|---|---|
| Evasión de obstáculos, rutas con FAR, modos del PS4 | Point-LIO y la nube real del L1 |
| `go2v2 ir / guardar / puntos / parar / estado` | go2_sensores y la calibración de la IMU |
| Guardián: pausa, acostar y bloquear frenan al robot simulado | Las posturas reales (echarse, pararse) |

## Si algo no anda

- **`go2v2 estado`**:
  - `demora_ms` debería ser < 150. Si es mucho mayor, se están perdiendo nubes: corre `go2v2 red`.
  - Si `pose` dice que no llega, Point-LIO no arrancó: revisa que haya nube (`nubes` > 0) y IMU.
  - `parado_por` del guardián dice por qué no camina, por ejemplo "la odometría tiene 1.2 s de
    atraso" o "no llega el mapa de terreno".
- **"el reloj del perro SALTÓ"**: el perro se reinició con la v2 andando. Relánzala con
  `go2v2 detener` y después `go2v2 lanzar`.
- **El perro se va torcido o el mapa se dobla**: recalibra la IMU (`go2v2 calibrar`) y espera
  10–20 s quieto al arrancar (CMU avisa que al inicio puede haber demora).
- **"el MAPA está inclinado X grados"** (go2_sensores): con el perro PARADO y quieto, `go2v2 slam-reset`.
- **El SLAM se desarma ("salto del SLAM" en el guardián) más de una vez**: prueba sin la gravedad continua,
  `go2v2 lanzar nivelar:=inicio`, y mándame una grabación (`go2v2 grabar 60`). En las pruebas con tu
  grabación, darle MÁS fuerza a la gravedad (`cov_gravedad:=0.1`) lo desarmaba; con 1.0 y 3.0 anduvo bien
  (3.0 es el valor por defecto: el mismo resultado con más margen).
- **"la IMU del L1 está girada X grados... RELANZA"**: go2_sensores midió una rotación distinta de la que
  usa y la guardó; relanza para usarla.
- **"la imagen es de antes de los nodos nuevos"**: `go2v2 instalar` (tarda poco: solo recompila go2_v2).
- **Obstáculos bajos**: el L1 es ruidoso y CMU no ve lo que mide menos de ~30 cm. Para cosas más
  bajas hace falta otro sensor (la mochila con Mid-360 es la mejora oficial).
- **`go2v2 log`** muestra los últimos mensajes.
- **`go2v2 grabar 60`** graba los datos crudos para revisarlos sin el perro.

## Cambiar la v2

El código de go2_v2 (`ros_ws/src/go2_v2`) se monta dentro del Docker: un cambio en Python vale con
solo volver a `go2v2 lanzar`, sin reconstruir. Un nodo NUEVO (otro ejecutable en `setup.py`) sí
necesita `go2v2 instalar`. Los parámetros del guardián están en
`ros_ws/src/go2_v2/config/guardian.yaml`.
