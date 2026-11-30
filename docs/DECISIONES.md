# Decisiones del TFG

Registro de las decisiones de diseño, con su justificación y sus limitaciones,
para recogerlas después en la memoria final.

## 1. Criterio de vecindad: radio de corte relativo (25/11/2026)

**Decisión.** Para calcular los parámetros de orden se usa el radio de corte
relativo rc = 1,3 · d1 (d1 = distancia media a la vecina más próxima en cada frame),
en lugar de un número fijo de vecinas.

**Justificación** (medido en el último frame de los 103 ficheros):
- Da automáticamente el número de vecinas correcto en cada estructura cristalina,
  sin tener que fijarlo de antemano:

  | Estructura | Vecinas (media) | Partículas con ese número |
  |---|---|---|
  | SQ | 4,00 | 99,7 % con 4 |
  | H | 4,99 | 98,3 % con 5 |
  | SIGMA | 5,00 | 99,7 % con 5 |
  | HEX | 6,00 | 100 % con 6 |

  Con un número fijo de vecinas habría que elegir un único Nj para todas, y
  ninguno es correcto a la vez para SQ (4), H y SIGMA (5) y HEX (6).
- Al ser relativo a d1, se adapta a la densidad de cada frame (las simulaciones
  son a presión constante y la caja cambia de tamaño).
- Las listas de celdas (CPU y kernel de GPU, que el cotutor pidió priorizar)
  necesitan un radio de corte, así que encaja directamente con la versión paralela.

**Limitaciones:**
- En el fluido el número de vecinas varía mucho (media 3,97, de 0 a 7):
  22,5 % con 3, 6,0 % con 2, 0,7 % con 1 y 0,01 % sin ninguna.
- Con 1 sola vecina |psi_k| = 1 siempre, y con 2 sale artificialmente alto:
  en esas partículas psi_k no mide orden de verdad.
- Si una partícula no tiene vecinas, psi_k no está definido (NaN) y se excluye
  de la media de la configuración.
- El factor 1,3 es una elección: validado con g(r), ver abajo.
- d1 es una media: si en un mismo frame hay zonas más densas que otras,
  el mismo rc puede quedarse corto o largo según la zona.

**Comprobación con g(r)** (30/11/2026; todos los frames, scripts/g_r.py):
- En las clases ordenadas 1,3 cae en el hueco entre la primera y la segunda capa: g(1,3) media
  de 0,013 en SQ, 0,017 en H, 0,009 en SIGMA y 0,000 en HEX (interpolando entre los dos intervalos
  vecinos, porque 1,3 cae justo en el borde entre ellos).
- % de partículas con las vecinas esperadas (SQ 4, H y SIGMA 5, HEX 6), media de los frames:

  | Factor | SQ | H | SIGMA | HEX |
  |---|---|---|---|---|
  | 1,25 | 99,9 | 98,9 | 99,9 | 100 |
  | 1,30 | 99,8 | 99,0 | 99,8 | 100 |
  | 1,35 | 98,2 | 98,0 | 99,0 | 100 |
  | 1,40 | 75,2 | 87,7 | 91,0 | 100 |

  1,25 y 1,30 son casi iguales; 1,40 ya falla (menos en HEX).
- En 24 de los 176 frames de H no hay hueco limpio (g > 0,02 en el mínimo), y tampoco en 10 de los
  176 de SIGMA y 7 de los 88 de SQ. En H y SIGMA son casi todos de T = 0,25 (H-p10, H-p12 y
  SIG-p12). El peor frame es uno de H-p10-T0.25, con un 83,7 % de partículas con 5 vecinas.
- En el fluido no hay hueco en ninguno de los 198 frames: el primer mínimo está hacia 1,31 · d1,
  con g ≈ 0,56 de media. Ahí 1,3 es un convenio.
- Los umbrales con los que se informa (g(1,3) ≤ 0,05 y como mucho un punto menos que el mejor
  factor) se fijaron después de ver los datos. Usar la etiqueta para saber las vecinas esperadas
  es validación estructural, no acierto del clasificador.
- Parámetros de g(r) (distribucion_radial.py): distancias hasta 3 · d1, intervalos de 0,01 · d1 y
  filtro gaussiano de 1,5 intervalos. El primer mínimo se busca entre el primer pico (antes de
  1,25 · d1) y el segundo (entre 1,35 y 1,65 · d1). Su posición es la mediana de los puntos a menos
  de 0,005 del mínimo. Se considera hueco limpio si g ≤ 0,02.

**Comparación con nj fijas** (media de los frames; ruido de 0,02 · d1 por coordenada, semilla 0;
al mover las partículas, rc se recalcula con el nuevo d1):
- Con el nj correcto de cada clase (4, 5 y 6) los resultados son casi los del radio. Con otro nj
  se cuela o falta una parte de la segunda capa y, al mover las partículas un poco, cambian de
  vecinas entre el 18 y el 66 % de ellas. Con el radio cambian menos del 0,3 % (clases ordenadas).
- En el fluido ningún criterio destaca: cambian el 9,8 % con el radio y entre el 8 y el 11 %
  con nj fijas.

**Pendiente:** decidir si las partículas con menos de 2 o 3 vecinas se excluyen del promedio.

## 2. Imagen del parche para los momentos de Hu (30/11/2026)

**Decisión.** Para cada partícula se toma el parche de radio R = 2,5 · d1 y se dibuja
como una imagen de P x P píxeles (P = 32), colocando una gaussiana de anchura
σg = 0,35 · d1 en la posición de cada partícula del parche (carta del cotutor del
10/11/2026, apartado 3.3). La imagen cubre la ventana [-(R + 3σg), R + 3σg] en cada eje.
El parche sigue siendo de radio R: solo se amplía la imagen. La partícula central
también se dibuja en su parche (está a distancia 0, menor que R).

**Justificación:**
- Con un histograma cada partícula cuenta en un solo píxel, y un movimiento pequeño
  puede cambiarla de píxel. Con la gaussiana la imagen cambia de forma suave.
- Con la ventana [-R, R] de la carta, las gaussianas cercanas a R quedan cortadas en
  los lados del cuadrado pero no en las esquinas, y phi_2 a phi_7 dejan de ser
  invariantes a rotación. No mejora al aumentar P a 64.

  Error relativo mediano por partícula al girar el parche 0,4 rad (P = 32, último frame
  de H-p8-T0.1):

  | Imagen | phi_1 | phi_2 | phi_3 | phi_4 | phi_5 a phi_7 |
  |---|---|---|---|---|---|
  | [-R, R] | 0,6 % | 49 % | 33 % | 133 % | 228-347 % |
  | [-R, R] recortada en disco | 0,005 % | 4,4 % | 1,4 % | 1,3 % | 3-5 % |
  | [-(R + 3σg), R + 3σg] | 0,005 % | 0,07 % | 0,1 % | 0,7 % | 1-2 % |

  En las cinco clases, el peor valor con la ventana ampliada es 2,2 % (phi_7 en SIGMA).

**Limitaciones:**
- La ventana es distinta de la de la carta: hay que comunicarlo al cotutor.
- R, P y σg son valores de partida: falta explorar R = 1,5; 2,5; 3,5 (por d1) y
  P = 16, 32, 64.
- La Memoria de Seguimiento (v9) describe un histograma 2D suavizado: hay que
  actualizar ese apartado en la memoria final.

**Para la memoria.** En φ5–φ7 el signo cambia con facilidad de una partícula a otra y por
eso su desviación es grande.


## 3. Cálculo de los momentos de Hu (30/11/2026)

**Decisión.**
- Logaritmo con signo, por partícula y antes de resumir: -signo(h) · log10(|h| + ε),
  con ε = 1e-30.
- Los momentos centrales µ se calculan de forma directa, con las coordenadas ya centradas
  en el centroide, y no a partir de los momentos sin centrar.

**Justificación** (un frame por clase, mismos parches, ventana ampliada):
- |φ5| es del orden de 4e-15 en HEX y 3e-13 en SQ. No es redondeo: el error de float64
  frente a longdouble es de unos 3e-27 en HEX. Con ε = 1e-30 no se recorta ningún valor del
  conjunto medido (el menor |φ| es 1e-21) y ε también se puede representar en float32.
- Error absoluto de float32 frente a float64 (percentil 99, momentos centrales directos y
  posiciones en float32):

  | Clase | | φ3 | φ4 | φ5 | φ6 | φ7 |
  |---|---|---|---|---|---|---|
  | SQ | mediana de abs(φ) | 5e-6 | 4e-7 | 3e-13 | 8e-10 | 3e-13 |
  | SQ | error de float32 | 3e-10 | 2e-10 | 1e-15 | 1e-12 | 1e-15 |
  | HEX | mediana de abs(φ) | 6e-7 | 5e-8 | 4e-15 | 5e-11 | 4e-15 |
  | HEX | error de float32 | 3e-10 | 6e-11 | 4e-17 | 2e-13 | 4e-17 |

- Las características (media y desviación) de float32 y float64 se diferencian como mucho
  en 0,015 y 0,0026. La diferencia viene de las pocas partículas que cambian de signo
  (0,05 % como mucho con el cálculo directo), porque ahí el logaritmo salta.
- Con los momentos sin centrar, el error de float32 es bastante mayor (hasta 0,3 % de
  partículas cambian de signo). Importa para la versión en GPU.

**Limitaciones:**
- En redes perfectas φ3–φ7 son solo redondeo, en cualquier precisión: ahí no tiene sentido
  comparar el logaritmo.
- Al girar el parche, entre el 0 y el 1,14 % de las partículas cambian de signo en φ5–φ7.
  Por eso el test de rotación de φ5–φ7 no compara partícula a partícula.
- El signo de φ7 es el contrario al de skimage con la misma imagen, porque skimage usa
  (fila, columna) y aquí se usa (x, y). Se comprueba trasponiendo la imagen en el test.


## 4. Estructura CPU/GPU del código (30/11/2026)

**Decisión.**
- Un solo código para CPU y GPU en los módulos compartidos: las funciones reciben el módulo
  (xp = numpy o cupy).
- Todos los módulos van en src/estructuras2d/, sin subcarpetas. Lo que solo existe en GPU va
  en ficheros con el prefijo gpu_ (solo esos importan cupy).
- Las salidas que dependen de la versión van en resultados/cpu y resultados/gpu. Las que no (el
  inventario y la figura de las redes) van en resultados/, y las de análisis (g_r.py, ver_matriz.py)
  en resultados/analisis/. Las de GPU empiezan por gpu_ (por ejemplo
  gpu_matriz.csv y gpu_matriz_tiempos.csv), igual que los módulos. Las de CPU se quedan como están.

**Justificación.** Así la comparación de tiempos es entre el mismo algoritmo en psi y Hu. La
búsqueda de vecinas es distinta en cada versión y se compara con las cuatro líneas base (bucles,
fuerza bruta, listas de celdas y cKDTree) en el banco de pruebas. La matriz en CPU usa cKDTree con
1 hilo, así que t_d1, t_vecinos_psi y t_vecinos_parche no son del mismo algoritmo que en GPU.
Lo valoró el
cotutor en la carta del 10/11/2026 (apartado 1, "Valoración general": "mismo código
NumPy/CuPy para CPU y GPU") y en la del 12/11/2026 (apartado 2.1: "la función recibe el
módulo, numpy o cupy, como parámetro" y "garantiza una comparación equitativa").

**Pendiente para la GPU:**
- Adaptar periodicidad y parametros_orden a xp cuando empiece la GPU. De momento solo
  momentos_hu lo está.
- imagenes_parche admite distancias hasta un 1e-5 relativo por encima de R: en el borde, el
  redondeo puede dar una distancia algo mayor, sobre todo en float32.
- Las imágenes de los parches ocupan unos 16 GB con 2·10⁶ partículas (P = 32, float64):
  habrá que trabajar por lotes.


## 5. Dónde se buscan las vecinas de psi y las del parche (30/11/2026)

**Problema.** psi_k y los momentos de Hu necesitan vecinas buscadas con radios distintos
(1,3 · d1 y 2,5 · d1). Si a imagenes_parche se le pasan las de psi, no da ningún error: el
resultado es otro. La comprobación que tiene solo detecta vecinas demasiado lejanas.

**Opciones:**
- A. Que Vecinos guarde el radio e imagenes_parche exija el suyo. Lo detecta siempre, pero
  hay que cambiar Vecinos y todas las búsquedas.
- B. Que resumir_hu busque las vecinas por dentro. Evita el error, pero ata momentos_hu a
  cKDTree y deja de ser compartido con la GPU.
- C. Que matriz.py haga las dos búsquedas en un solo sitio, con los nombres vecinos_psi y
  vecinos_parche.

**Decisión: C.** No cambia lo que ya funciona, momentos_hu sigue siendo compartido y las dos
búsquedas quedan en un único punto, que se comprueba con un test.

**Limitación.** Si se llama a imagenes_parche fuera de matriz.py, hay que pasarle las vecinas
correctas (está en su docstring).


## 6. Equipo de las medidas en CPU (30/11/2026)

Las medidas locales se hacen en un portátil con un i7-1255U: 10 núcleos físicos (2 P + 8 E) y
12 hilos. Desde WSL se ven 6 núcleos, así que de la CPU solo se guardan en
matriz_parametros.json el modelo y los hilos lógicos. También se guardan las variables
OMP_NUM_THREADS y OPENBLAS_NUM_THREADS.


## 7. Columnas de la matriz (30/11/2026)

Una fila por frame (1133) y 33 columnas:
- 7 de información, que no entran al clasificador: fichero, frame, etiqueta, serie, presion,
  temperatura y n_particulas.
- 12 de psi: media y desviación de |psi_k| y psi_k global (módulo de la media) para k = 4, 5, 6 y 12.
- 14 de Hu: media y desviación de los 7 invariantes, tras el logaritmo con signo.

N, la densidad, la caja y d1 no se usan como características, porque serían un atajo para el
clasificador.


## Pendiente para el final de la parte de CPU

- scripts/ver_matriz.py: figuras de la matriz para la memoria (dispersión por clase y separación
  de cada característica). Salidas en resultados/analisis/, como las de g_r.py.
- Scripts que generen las tablas de las decisiones 1 (vecinas por clase en el último frame), 2 (errores
  al girar) y 3 (float32, float64 y longdouble), que salieron de prototipos. Por ejemplo
  scripts/validar_hu.py. Así la memoria es reproducible.
