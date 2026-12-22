# Decisiones del TFG

Registro de las decisiones de diseño, con su justificación y sus limitaciones,
para recogerlas después en la memoria final.

## 1. Criterio de vecindad: radio de corte relativo (25/11/2026)

**Decisión.** Para calcular los parámetros de orden se usa el radio de corte
relativo rc = 1,3 · d1 (d1 = distancia media a la vecina más próxima en cada frame),
en lugar de un número fijo de vecinas.

**Justificación** (medido en el último frame de los 103 ficheros; tabla y cifras del fluido generadas con
scripts/validacion/validar_vecinas.py, en resultados/validacion/validar_vecinas.txt):
- Da automáticamente el número de vecinas correcto en cada estructura cristalina,
  sin tener que fijarlo de antemano:

  | Estructura | Vecinas (media) | Partículas con ese número |
  | ---------- | --------------- | ------------------------- |
  | SQ         | 4,00            | 99,7 % con 4              |
  | H          | 4,99            | 98,3 % con 5              |
  | SIGMA      | 5,00            | 99,7 % con 5              |
  | HEX        | 6,00            | 100 % con 6               |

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

**Comprobación con g(r)** (30/11/2026; todos los frames, scripts/validacion/g_r.py):
- En las clases ordenadas 1,3 cae en el hueco entre la primera y la segunda capa: g(1,3) media
  de 0,013 en SQ, 0,017 en H, 0,009 en SIGMA y 0,000 en HEX (interpolando entre los dos intervalos
  vecinos, porque 1,3 cae justo en el borde entre ellos).
- % de partículas con las vecinas esperadas (SQ 4, H y SIGMA 5, HEX 6), media de los frames:

  | Factor | SQ   | H    | SIGMA | HEX |
  | ------ | ---- | ---- | ----- | --- |
  | 1,25   | 99,9 | 98,9 | 99,9  | 100 |
  | 1,30   | 99,8 | 99,0 | 99,8  | 100 |
  | 1,35   | 98,2 | 98,0 | 99,0  | 100 |
  | 1,40   | 75,2 | 87,7 | 91,0  | 100 |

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

**Partículas con pocas vecinas** (respuesta del cotutor, 01/12/2026): no se excluyen del promedio. Se comenta
como limitación.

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
  de H-p8-T0.1; generado con scripts/validacion/validar_hu.py, en resultados/validacion/validar_hu.txt):

  | Imagen                     | phi_1   | phi_2  | phi_3 | phi_4 | phi_5 a phi_7 |
  | -------------------------- | ------- | ------ | ----- | ----- | ------------- |
  | [-R, R]                    | 0,6 %   | 49 %   | 33 %  | 133 % | 228-347 %     |
  | [-R, R] recortada en disco | 0,005 % | 4,4 %  | 1,4 % | 1,3 % | 3-5 %         |
  | [-(R + 3σg), R + 3σg]      | 0,005 % | 0,07 % | 0,1 % | 0,7 % | 1-2 %         |

  En las cinco clases, el peor valor con la ventana ampliada es 2,2 % (phi_7 en SIGMA).

**Limitaciones:**
- La ventana es distinta de la de la carta. El cotutor la ha aprobado (01/12/2026).
- σg es un valor de partida y no se ha explorado. R y P, sí (abajo).
- La Memoria de Seguimiento (v7) describe un histograma 2D suavizado: hay que
  actualizar ese apartado en la memoria final. Hecho (14/12/2026): la memoria final describe las gaussianas y la
  ventana ampliada.

**Para la memoria.** En φ5–φ7 el signo cambia con facilidad de una partícula a otra y por
eso su desviación es grande. Figuras: resultados/validacion/parches_por_clase.png (un parche por clase) y
parches_ventana.png (ventana [-R, R] frente a la ampliada), de scripts/validacion/figura_parches.py.

**Sensibilidad a R y P** (14/12/2026; carta del 10/11, apartado 3.3). R = 1,5; 2,5; 3,5 (por d1) y P = 16, 32, 64, con
σg = 0,35·d1 y la ventana ampliada; los 1133 frames. Generado con scripts/validacion/sensibilidad_hu.py, en
resultados/validacion/sensibilidad_hu.txt. La combinación de referencia (2,5; 32) da exactamente las columnas de Hu de
matriz.csv y los mismos fallos que clasificar.py. Cambio: abs(x − x_ref) / desviación de x_ref entre frames, mediana
entre frames, peor de las 14 características. Giro: como arriba (0,4 rad), peor clase e invariante. Fallos de 1133
solo con Hu (kNN / RF / SVM / MLP).

  | R/d1 | P  | σg/Δx | Cambio | Giro   | Fallos          | Tiempo Hu |
  | ---- | -- | ----- | ------ | ------ | --------------- | --------- |
  | 1,5  | 16 | 1,10  | 0,87   | 5,5 %  | 3 / 0 / 1 / 1   | 32 s      |
  | 1,5  | 32 | 2,20  | 0,86   | 6,7 %  | 3 / 0 / 1 / 1   | 63 s      |
  | 1,5  | 64 | 4,39  | 0,86   | 7,0 %  | 3 / 0 / 1 / 1   | 163 s     |
  | 2,5  | 16 | 0,79  | 0,05   | 1,7 %  | 1 / 27 / 1 / 1  | 59 s      |
  | 2,5  | 32 | 1,58  | 0      | 2,2 %  | 1 / 15 / 1 / 1  | 111 s     |
  | 2,5  | 64 | 3,15  | 0,00   | 2,4 %  | 1 / 15 / 1 / 1  | 283 s     |
  | 3,5  | 16 | 0,62  | 1,41   | 12,8 % | 3 / 2 / 2 / 12  | 115 s     |
  | 3,5  | 32 | 1,23  | 1,42   | 2,4 %  | 3 / 3 / 3 / 8   | 191 s     |
  | 3,5  | 64 | 2,46  | 1,42   | 2,9 %  | 3 / 3 / 3 / 8   | 459 s     |

- σg/Δx = 0,35·P / (2(R/d1 + 1,05)) no depende de d1 (momentos_hu.sigma_en_pixeles). Baja de un píxel con P = 16 y
  R = 2,5 o 3,5. El aliasing que avisó el cotutor solo se ve con 0,62 (R = 3,5, P = 16): el error al girar pasa a
  12,8 % (φ5 en H), frente a 2,4 % con P = 32. Con 0,79 (R = 2,5, P = 16) el error al girar no sube (1,7 %); la
  diferencia (1,7 % frente a 2,2 %) es pequeña y la prueba de giro usa un solo frame por clase y un solo ángulo, así
  que no se considera significativa.
- P casi no cambia las características: con R = 2,5, como mucho 0,05 desviaciones (mediana) con P = 16 y 0,00 con
  P = 64. Pasar de 32 a 64 multiplica el tiempo por ~2,5 sin cambiar nada. Con P = 16 RF falla 27 frames en vez de 15.
- R sí las cambia (0,9 desviaciones con 1,5 y 1,4 con 3,5; hasta 12 en algún frame): son otros descriptores, no ruido.
  Con R = 1,5 el error al girar sube a 5,5–7 % (φ7 en SIGMA).
- Clasificación: con R = 1,5 RF no falla ningún frame (15 con R = 2,5); con R = 3,5 fallan los cuatro (2–12, MLP el
  que más). kNN, SVM y MLP con R ≤ 2,5 se quedan en 1–3 fallos. Son diferencias de pocos frames, con 21 series y una
  semilla, y elegir R por estos resultados sería elegirlo mirando la prueba: los parámetros no se cambian
  (R = 2,5·d1, P = 32) salvo que lo decida el cotutor.


## 3. Cálculo de los momentos de Hu (30/11/2026)

**Decisión.**
- Logaritmo con signo, por partícula y antes de resumir: -signo(h) · log10(|h| + ε),
  con ε = 1e-30.
- Los momentos centrales µ se calculan de forma directa, con las coordenadas ya centradas
  en el centroide, y no a partir de los momentos sin centrar.

**Justificación** (último frame de un fichero por clase, los de tests/test_parametros_orden.py; mismos parches,
ventana ampliada; tabla y cifras generadas con scripts/validacion/validar_hu.py, en resultados/validacion/validar_hu.txt. Los
momentos sin centrar se calculan con una función del script que es la alternativa descartada). Las cifras son las
del script, que es la referencia: las del prototipo eran 0,015 (diferencia de las medias) y 0,3 % (sin centrar).
- |φ5| es del orden de 4e-15 en HEX y 3e-13 en SQ. No es redondeo: el error de float64
  frente a longdouble es de unos 3e-27 en HEX (mediana; el percentil 99 es 6e-26). Con ε = 1e-30 no se recorta ningún valor del
  conjunto medido (el menor |φ| es 1e-21) y ε también se puede representar en float32.
- Error absoluto de float32 frente a float64 (percentil 99, momentos centrales directos y
  posiciones en float32):

  | Clase |                   | φ3    | φ4    | φ5    | φ6    | φ7    |
  | ----- | ----------------- | ----- | ----- | ----- | ----- | ----- |
  | SQ    | mediana de abs(φ) | 5e-6  | 4e-7  | 3e-13 | 8e-10 | 3e-13 |
  | SQ    | error de float32  | 3e-10 | 2e-10 | 1e-15 | 1e-12 | 1e-15 |
  | HEX   | mediana de abs(φ) | 6e-7  | 5e-8  | 4e-15 | 5e-11 | 4e-15 |
  | HEX   | error de float32  | 3e-10 | 6e-11 | 4e-17 | 2e-13 | 4e-17 |

- Las características (media y desviación) de float32 y float64 se diferencian como mucho
  en 0,013 y 0,0026. La diferencia viene de las pocas partículas que cambian de signo
  (0,05 % como mucho con el cálculo directo), porque ahí el logaritmo salta.
- Con los momentos sin centrar, el error de float32 es bastante mayor (hasta 0,26 % de
  partículas cambian de signo). Importa para la versión en GPU.

**Limitaciones:**
- En redes perfectas φ3–φ7 son solo redondeo, en cualquier precisión: ahí no tiene sentido
  comparar el logaritmo.
- Al girar el parche (0,4, 0,8 y 1,3 rad), entre el 0 y el 1,14 % de las partículas cambian de signo en φ5–φ7.
  Por eso el test de rotación de φ5–φ7 no compara partícula a partícula.
- Un parche con 0 vecinas es isótropo, y uno con 1 vecina tiene simetría central: φ2–φ7 (o φ3–φ7) son solo redondeo
  y el logaritmo los amplifica. El resumen depende entonces del orden de suma de las matmul (OpenBLAS o cuBLAS):
  8,4e-7 en hu2_media y hasta 0,15 en hu5 y hu6 por los cambios de signo (15/12/2026). En los datos no pasa (en los
  1133 frames hay como mínimo 10 vecinas en el parche, en FLUIDO), pero sí en el fluido uniforme de los tests
  (17 de 400 partículas).
- El signo de φ7 es el contrario al de skimage con la misma imagen, porque skimage usa
  (fila, columna) y aquí se usa (x, y). Se comprueba trasponiendo la imagen en el test.


## 4. Estructura CPU/GPU del código (30/11/2026)

**Decisión.**
- Un solo código para CPU y GPU en los módulos compartidos (periodicidad, parametros_orden y momentos_hu):
  las funciones reciben el módulo (xp = numpy o cupy).
- Todos los módulos van en src/estructuras2d/, sin subcarpetas. Lo que solo existe en GPU va
  en ficheros con el prefijo gpu_ (solo esos importan cupy).
- Los scripts y las salidas se organizan por etapa (ver la nota del 04/12/2026, al final de este apartado).
  Solo la matriz depende de la versión: resultados/matriz/cpu y resultados/matriz/gpu. Las salidas de GPU
  empiezan por gpu_ (por ejemplo gpu_matriz.csv y gpu_matriz_tiempos.csv), igual que los módulos. Las de CPU
  se quedan como están.

**Justificación.** Así la comparación de tiempos es entre el mismo algoritmo en psi y Hu. La
búsqueda de vecinas es distinta en cada versión y se compara con las cuatro líneas base (bucles,
fuerza bruta, listas de celdas y cKDTree) en el banco de pruebas. La matriz en CPU usa cKDTree con
1 hilo (por defecto y en resultados/matriz/cpu; para las medidas de tiempo, también 16), así que t_arbol,
t_d1, t_vecinos_psi y t_vecinos_parche no son del mismo algoritmo que en GPU.
Lo valoró el
cotutor en la carta del 10/11/2026 (apartado 1, "Valoración general": "mismo código
NumPy/CuPy para CPU y GPU") y en la del 12/11/2026 (apartado 2.1: "la función recibe el
módulo, numpy o cupy, como parámetro" y "garantiza una comparación equitativa").

**Pendiente para la GPU (resuelto):**
- Probar los módulos compartidos con CuPy en el clúster: hasta ahora solo se han ejecutado con NumPy (01/12/2026;
  las funciones que usan existen en CuPy 14.2). En concreto, falta comprobar nanmean con números complejos, que
  usan psi_global y resumir. Hecho (15/12/2026): lo cubren los tests de GPU en Ladón (74 de 74, NumPy frente a
  CuPy en float64 y float32; ver los resultados en Ladón, más abajo).
- imagenes_parche admite distancias hasta un 1e-5 relativo por encima de R: en el borde, el
  redondeo puede dar una distancia algo mayor, sobre todo en float32.
- Las imágenes de los parches ocupan unos 16 GB con 2·10⁶ partículas (P = 32, float64):
  habrá que trabajar por lotes. Hecho (08/12/2026): valores_hu y resumir_hu reciben lote (nº de partículas por
  lote; None = todas). El tamaño para la matriz de GPU se decidirá con gpu_generar_matriz.py.
- float32 en parametros_orden.py: en psi_k, 1j * k * theta pasa un theta en float32 a complex128, porque el literal
  1j es de doble precisión (cotutor, 04/12/2026). Hecho (08/12/2026): la causa real era otra. Con NumPy 2 el exp ya
  daba complex64 (el escalar 1j no fija el tipo); la subida a complex128 venía de dividir entre n_vecinas (int64).
  Ahora el complejo, el divisor y el NaN de las partículas sin vecinas siguen el tipo de entrada.
- Parametrizar HILOS en matriz.py (ahora vale 1) para las medidas de CPU con 16 núcleos. Hecho (09/12/2026):
  calcular_fila recibe hilos (>= 1, por defecto HILOS = 1), generar_matriz.py tiene --hilos y el JSON lo anota.


**Correcciones de la revisión del cotutor** (carta del 01/12/2026; matriz.csv sale idéntica):
- El árbol k-d se construye una sola vez por frame (antes, tres: d1, vecinos_psi y vecinos_parche), para no
  penalizar la línea base de CPU. Se reutiliza el árbol en lugar de filtrar las vecinas de psi a partir de las
  del parche: así no cambia el orden de las vecinas ni, por tanto, el redondeo de las sumas. Su tiempo va en t_arbol.
- Los resúmenes de psi y de Hu pasan los valores a la CPU una sola vez por configuración, y la comprobación de
  imagenes_parche se puede desactivar (comprobar=False) para medir tiempos, porque obliga a esperar a la GPU.
- Los parámetros de psi y de Hu son argumentos opcionales de calcular_fila, con los valores de estas decisiones por
  defecto. Al usar otro método de búsqueda cambia el orden de las vecinas y el resultado solo coincide salvo redondeo.


**Organización por etapa** (04/12/2026):
- scripts/ y resultados/ se dividen por etapa del TFG: datos, validacion, matriz, clasificacion y tiempos (y
  scripts/entorno/ para la comprobación del clúster). Cada script de scripts/<etapa>/ escribe en resultados/<etapa>/.
  La clasificación se separa en sin_pesos/, balanced/ y fallos/.
- CPU y GPU solo se separan en la matriz (resultados/matriz/cpu y resultados/matriz/gpu), porque es lo único que se
  calcula dos veces. La validación, la clasificación y los análisis se hacen una vez, a partir de la matriz.
- Los scripts de GPU van en la carpeta de su etapa con el prefijo gpu_ (por ejemplo
  scripts/matriz/gpu_generar_matriz.py), como los módulos de src/.
- Antes, resultados/cpu/ mezclaba matriz, clasificación, fallos y tiempos, y scripts/ era una lista plana.


**Fase de GPU** (respuesta del cotutor al Progreso v2, 04/12/2026):
- Escalabilidad: mosaico periódico de m × m réplicas, con m = 1, 2, 4, 8, 16, 24 y 32, sobre un mismo frame real de
  SIGMA (N = 2048, de ~2k a ~2,1M partículas). Los tiempos van en una gráfica log–log. Hay que comprobar que psi_k y
  los momentos de Hu coinciden con los del frame original salvo redondeo.
- d1 en GPU con las propias listas de celdas, con un radio de búsqueda inicial estimado con la densidad (por ejemplo
  2/√ρ) y la distancia mínima de cada partícula. Si d1 se sigue calculando en CPU con cKDTree, limita la aceleración.
- Opcional: repetir el tamaño grande con un frame de FLUIDO, para ver si la variabilidad del número de vecinas
  penaliza al kernel (divergencia de warps). Hecho (15/12/2026): en el total no se ve penalización (ver los
  resultados en Ladón, más abajo).
- Referencias de CPU: 1 núcleo y 16 núcleos.
  - 1 núcleo: OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1 y hilos=1 en cKDTree.
  - 16 núcleos: --cpus-per-task=16, las dos variables a 16 e hilos=16.
  - Nunca hilos=-1: podría lanzar tantos hilos como núcleos tenga el nodo, no los 16 que asigna Slurm.
  - Comprobar el modelo de CPU de los nodos de gpu_v4_short. Si no es el Xeon Gold 5320 de ladon_v4_short, se anotan
    los dos en la memoria. Hecho (15/12/2026): es un Xeon Gold 6548Y+, y ladon_v4_short tampoco es homogénea
    (apartado 6).
- Prioridad: primero el kernel de listas de celdas con psi_k y los momentos de Hu por lotes en CuPy. La fuerza bruta
  por teselas en GPU, solo si hay tiempo.
- Implementación de gpu_vecinos.py (08/12/2026; el código CUDA va dentro del propio fichero):
  - d1 en GPU necesita al menos 3 celdas de lado >= 2/√ρ: falla con cajas muy pequeñas (menos de ~36 partículas),
    cosa que no pasa con cKDTree en CPU. No afecta a los datos (N = 2048).
  - Las tablas de vecinas (desplazamientos y distancias) van en el tipo de las posiciones (float32 o float64); en CPU
    son siempre float64.
  - El kernel se compila con --fmad=false (sin multiplicación-suma fusionada), para redondear como NumPy.
  - Si alguna partícula no tiene ninguna vecina a menos de r0, se dobla r0 para todas y se repite la búsqueda.
- Matriz en GPU, gpu_matriz.py y scripts/matriz/gpu_generar_matriz.py (09/12/2026):
  - Salidas en resultados/matriz/gpu/ con el tipo en el nombre: gpu_matriz_float64.csv y gpu_matriz_float32.csv
    (y lo mismo para tiempos, parámetros y resumen), en lugar de un solo gpu_matriz.csv.
  - Tiempos: se sincroniza la GPU antes de tomar cada tiempo. En lugar de t_arbol de la CPU está t_copia (copiar las
    posiciones a la GPU). Con lotes, t_imagenes, t_momentos y t_resumen_hu suman los de todos los lotes, y la
    comprobación del radio se hace en cada lote, dentro de t_imagenes (en CPU también entra en t_imagenes).
  - Antes de medir se calcula una vez el primer frame sin guardarlo (calentamiento), para que la compilación de los
    kernels y el arranque de cuBLAS no entren en los tiempos. Queda anotado en el JSON de parámetros.
- Comparación CPU frente a GPU, comparacion.py y scripts/matriz/comparar_cpu_gpu.py (09/12/2026; trabajo aparte,
  slurm/comparar_cpu_gpu.slurm en ladon_v4_short, porque la clasificación no usa la GPU):
  - Por característica: diferencia absoluta y relativa (máxima y mediana) de cada matriz de GPU frente a matriz.csv.
    Un valor está fuera de tolerancia si |gpu − cpu| > atol + rtol·|cpu|. Las tolerancias (comparacion.TOLERANCIAS,
    las mismas de tests/test_gpu_matriz.py) se midieron en local con la GPU emulada (solo cambiaba el orden de las
    vecinas, no el orden de suma; ver la primera ejecución en Ladón, más abajo), con margen: float64, 1e-9 en psi
    y Hu; float32, rtol 1e-4 y atol 1e-5 en psi, y rtol 1e-3 y atol 5e-3 en Hu. Con atol, los valores casi nulos
    (como psi_global) no dan falsas alarmas por el error relativo. En Ladón (15/12/2026), la diferencia máxima real
    en float64 es de 8,9e-10 en Hu (hu5_std): dentro de tolerancia, pero mayor que los 2e-11 de la emulación.
  - En float32 pueden salir frames de Hu fuera de tolerancia por los cambios de signo de φ5–φ7 (apartado 3: hasta
    0,013 en las medias). No se amplía la tolerancia: es un resultado que se quiere ver. En Ladón se salen solo
    hu5_media, hu6_media y hu7_media (119, 81 y 107 de los 1133 frames).
  - Clasificación: la misma validación que clasificar.py (sin pesos, semilla 0) con cada matriz de GPU, comparando la
    exactitud balanceada y las predicciones de cada frame con las de CPU.
- Medidas de tiempo CPU frente a GPU, tiempos.py y scripts/tiempos/comparar_tiempos.py (09/12/2026):
  - CPU: slurm/cpu_tiempos.slurm, lanzado con 1 y con 16 núcleos (primero en ladon_v4_short y, desde el 17/12/2026, en
    los nodos de la Blackwell, sin pedir GPU; apartado 6). OMP_NUM_THREADS,
    OPENBLAS_NUM_THREADS y los hilos de cKDTree, iguales al número de núcleos. Escribe la matriz completa en
    resultados/tiempos/cpu_hilos_N/ (no toca resultados/matriz/cpu/).
  - Con varios hilos, OpenBLAS puede sumar en otro orden: la matriz se compara con resultados/matriz/cpu/matriz.csv
    (cpu_matriz.slurm: cKDTree con 1 hilo y BLAS con 4, o la calculada en local) con tolerancia (rtol y
    atol 1e-9) y se anota la diferencia máxima (comprobar_matriz.txt), en lugar de exigir que sea idéntica.
  - Por etapa: media y mediana por frame, total y aceleración (total de la CPU / total de la GPU) de cada GPU
    frente a cada CPU. t_arbol y t_copia no tienen aceleración propia, pero entran en el total. La lectura de los
    ficheros va aparte.
- Escalabilidad por mosaico, escalabilidad.py y scripts/tiempos/ (10/12/2026):
  - Frame: el último del fichero de SIGMA con menor presión y temperatura, sin los de compresión
    (movie-l1.40-SIG-p10-T0.1.nc, N = 2048; el mismo criterio que psi_un_frame.py). FLUIDO, opcional (--clase).
  - Mosaico: m x m copias desplazadas (a·Lx, b·Ly) en una caja m·L, con m = 1, 2, 4, 8, 16, 24 y 32.
  - Para cada m, un cálculo de calentamiento sin medir y 3 repeticiones. Se resume con la mediana por frame, y la
    aceleración es el cociente de medianas (tiempos.aceleraciones con campo = "mediana_ms").
  - Hu por lotes también en CPU (matriz.calcular_fila recibe lote; None = todas, y matriz.csv no cambia), con el
    mismo lote que en GPU (65 536). Sin lotes, con 2,1M partículas ocuparían ~84 GB: las imágenes son ~16 GB
    (8 kB por partícula), pero imagenes_parche crea además dx, dy, gx y gy (~40 kB por partícula en total). La función de lote
    es una sola, momentos_hu.filas_lote (antes _lote, y una copia _filas en gpu_matriz).
  - Memoria en CPU (pico del proceso, medido en local): 3,1 GB con m = 16; la búsqueda de vecinas ocupa ~3,5 kB por
    partícula y el lote de Hu ~2,5 GB, así que con m = 32 se esperan ~10 GB. cpu_escalabilidad.slurm pide 24G.
    En GPU (32 GB) caben las tablas de vecinas (~2 GB con m = 32) y el lote; el nodo pide 16G de RAM. La columna
    gpu_memoria_pool_mb es la memoria que tiene reservada el memory pool de CuPy al terminar cada repetición: como
    el pool guarda los bloques liberados, es aproximadamente el máximo usado hasta entonces (no el instante).
  - Memoria medida en Ladón (SIGMA, 17/12/2026; escalabilidad_SIGMA_*_resumen.txt y gpu_escalabilidad_SIGMA_<tipo>.csv, en
    resultados/ladon/tiempos/escalabilidad/). Son dos medidas distintas:
    - memoria_max_mb ("memoria máx. (MB)" en los resúmenes) es el pico de RAM del proceso en la CPU
      (escalabilidad.memoria_max_mb, con ru_maxrss). En CPU, con m = 32: 8378 MB con 16 núcleos y 7758 MB con 1
      (se esperaban ~10 GB). En el trabajo de GPU vale ~800 MB ya con m = 1 y ~1 GB con m = 32 (974 MB en float64, 999 en
      float32): incluye el contexto de CUDA y CuPy, y no es memoria de la GPU.
    - gpu_memoria_pool_mb (gpu_matriz.memoria_gpu) es la memoria de la GPU reservada por el pool: con m = 32,
      9066 MB en float64 y 7042 MB en float32 (84 y 42 MB con m = 1). La estimación de ~2 GB solo contaba las
      tablas de vecinas; aun así cabe de sobra en los 32 GB, y los 16G de RAM del nodo también sobran.
  - El tiempo de Hu en CPU depende del lote (con m = 16, 25,5 s con 65 536 y 20,8 s con 8 192, en local): se usa
    el mismo en CPU y GPU.
  - Comprobación (informativa): diferencia de las características de cada m con las de m = 1, y valores por encima
    de comparacion.TOLERANCIAS. En float64 sale ~1e-13 (en local, hasta m = 16). En float32 se espera que la
    diferencia crezca con m: las coordenadas llegan a ~m·L (~32 veces la caja) y las distancias pierden precisión.
    No se trata como fallo: se muestra por m para ver cómo crece.
- Primera ejecución de los tests en la GPU real (Ladón, RTX PRO 4500 Blackwell, 14/12/2026): pasan 73 de 74.
  - Falla tests/test_gpu_hu.py::test_resumen_del_fluido_en_float64: hu2_media cambia 8,4e-7, con tolerancia 1e-9.
    Viene de las partículas del fluido uniforme con 0 o 1 vecinas en el parche (apartado 3): sus φ son solo redondeo.
  - Comprobado en local (15/12/2026): con las vecinas en otro orden el resumen apenas cambia (≤ 6e-13), pero si las
    matmul suman en otro orden (einsum en lugar de OpenBLAS) hu2_media cambia 8,360976639920636e-7, exactamente lo
    mismo que en Ladón. Con ese cambio se salen también hu3–hu7 (hasta 0,15), así que ampliar la tolerancia no sirve.
  - Solución: el test resume solo las partículas con al menos 2 vecinas en el parche (383 de 400). Con la misma
    emulación (y un exp con 1 ulp de diferencia), la diferencia máxima es de 1,4e-12. La tolerancia no cambia.
  - comparacion.TOLERANCIAS tampoco cambia: con la misma emulación, en el último frame de los 103 ficheros la diferencia
    máxima es de 2e-11 (hu7_std) y ningún valor se sale. En Ladón pasó también test_gpu_matriz con un frame de H.
- Resultados en Ladón (15/12/2026; copiados en resultados/ladon/). Todos los trabajos terminaron (COMPLETED):
  - Tests de GPU: 74 de 74, con la corrección anterior. El mantenimiento del 14/12 cambió el driver (620.70.10,
    CUDA 13.5; antes 580.95.05 y CUDA 13.0); CuPy sigue con el runtime 12.9.
  - Matriz de GPU frente a la de CPU (1133 frames):
    - float64: ningún valor fuera de tolerancia. psi hasta 5,6e-16, Hu 1–4 hasta 5,3e-13 y Hu 5–7 hasta 8,9e-10
      (hu5_std).
    - float32: psi hasta 3,9e-7. Solo se salen hu5_media, hu6_media y hu7_media (119, 81 y 107 frames, hasta 0,034).
    - Clasificación: la misma exactitud balanceada en todas las combinaciones y 0 predicciones distintas, en las dos
      precisiones.
  - Las matrices de cpu_tiempos (1 y 16 núcleos) son idénticas a la de cpu_matriz (comprobar_matriz.txt).
  - **Tiempos del 15/12/2026 (histórico, solo como referencia).** La CPU era un Gold 5320 (ladon_v4_short) y la GPU estaba en
    un nodo con un Gold 6548Y+. No se usan para comparar CPU y GPU: valen los del 17/12/2026, más abajo. Ficheros en
    resultados/ladon/tiempos_gold5320/.
    - Matriz (1133 frames, total sin la lectura; comparar_tiempos.txt): 96,7 s con 1 núcleo y 74,6 s con 16.
    - Mosaico con m = 32, mediana por frame (escalabilidad_<clase>.txt): SIGMA, 78,1 s con 1 núcleo y 61,4 s con 16; FLUIDO,
      76,6 y 57,7 s.
- **Tiempos en nodos idénticos (17/12/2026).** Todas las comparaciones CPU–GPU son con el mismo hardware: CPU en ladon28 (Xeon
  Gold 6548Y+, 1 y 16 núcleos) y GPU en ladon27 (RTX PRO 4500 Blackwell, en un nodo con la misma CPU). Nodos y trabajos, en
  el apartado 6. Los ficheros que se citan están en resultados/ladon/tiempos/; «calculado» indica un cociente o una resta
  hechos a partir del fichero citado.
  - **Matriz de 1133 frames** (total en s, sin la lectura; comparar_tiempos.txt):

    | Etapa            | CPU 1 núcleo | CPU 16 núcleos | GPU float64 | GPU float32 |
    | ---------------- | ------------ | -------------- | ----------- | ----------- |
    | t_arbol          | 0,50         | 0,50           | —           | —           |
    | t_copia          | —            | —              | 0,06        | 0,06        |
    | t_d1             | 1,98         | 3,62           | 0,59        | 0,55        |
    | t_vecinos_psi    | 5,67         | 6,51           | 0,51        | 0,44        |
    | t_psi            | 2,32         | 2,39           | 1,67        | 1,73        |
    | t_vecinos_parche | 12,21        | 12,21          | 0,72        | 0,50        |
    | t_imagenes       | 30,35        | 30,56          | 0,69        | 0,39        |
    | t_momentos       | 10,28        | 10,17          | 0,85        | 0,93        |
    | t_resumen_hu     | 0,33         | 0,33           | 0,24        | 0,26        |
    | total            | 63,65        | 66,28          | 5,32        | 4,86        |

    - Mediana por frame: 53,5 ms con 1 núcleo, 56,5 ms con 16, 4,72 ms en float64 y 4,12 ms en float32
      (comparar_tiempos.txt).
    - Aceleración del total, frente a 1 y a 16 núcleos: 11,95 y 12,45 en float64; 13,10 y 13,64 en float32. Por etapa, la mayor
      es la de t_imagenes (44,1 y 44,4 en float64; 78,7 y 79,2 en float32) y después t_vecinos_parche (17,0 en float64 y 24,2
      en float32, con 1 y con 16). t_psi se queda en 1,3–1,4 (comparar_tiempos.txt).
    - t_psi es la etapa más lenta en GPU: el 31 % del total en float64 y el 36 % en float32 (calculado, comparar_tiempos.csv).
    - float32 tarda un 9 % menos que float64 en el total (calculado, comparar_tiempos.csv). Con N = 2048 la precisión influye
      poco. El frame más lento en float32 tarda 47 ms (el 0 de HEX-p100-T0.1) y los demás, menos de 6
      (gpu_matriz/gpu_matriz_tiempos_float32.csv).
    - Las características son las mismas: las matrices de CPU con 1 y 16 núcleos son idénticas a la de referencia
      (cpu_hilos_1/comprobar_matriz.txt y cpu_hilos_16/comprobar_matriz.txt), y las de GPU (gpu_matriz/) lo son, byte a byte,
      a las del 15/12/2026. Por eso sigue valiendo la comparación de arriba (resultados/ladon/matriz/analisis/comparar_cpu_gpu.txt).
  - **Por qué la matriz tarda algo más con 16 núcleos que con 1:**
    - Medido: 2,63 s más (un 4 %). Son casi todo de las dos etapas con las consultas más cortas de cKDTree: t_d1, 1,63 s más, y
      t_vecinos_psi, 0,84 s más, el 94 % de la diferencia. Las demás cambian 0,21 s como mucho (calculado, comparar_tiempos.csv).
    - Medido: t_d1 tarda más con 16 núcleos en los 1133 frames, y el total, en 1103 (calculado,
      cpu_hilos_1/matriz_tiempos.csv y cpu_hilos_16/matriz_tiempos.csv).
    - Explicación: en este código solo usan varios hilos las consultas de cKDTree. Con ~2000 partículas, t_d1 dura 1,6 ms por
      frame con 1 núcleo (mediana, comparar_tiempos.txt) y repartirla entre 16 hilos cuesta más de lo que ahorra. La búsqueda
      del parche, más larga, también los usa, pero se queda igual (12,21 s), y las demás etapas no los usan: nada lo compensa.
    - Medido: al crecer N se invierte. En SIGMA, el cociente 1 núcleo / 16 del total es 0,95 con m = 1, 1,06 con m = 2 y 1,14 con
      m = 32, y el de t_d1 pasa de 0,50 a 4,26 (calculado, escalabilidad/escalabilidad_SIGMA.csv).
    - No medido: el coste de lanzar y coordinar los hilos (no se ha usado un perfilador), ni por qué t_d1 vuelve a ir peor con
      16 en m = 4 (0,65 en SIGMA y 0,60 en FLUIDO) después de ir mejor en m = 2 (1,44 y 1,37) (calculado,
      escalabilidad/escalabilidad_<clase>.csv).
  - **Escalabilidad por mosaico** (mediana por frame; escalabilidad/escalabilidad_SIGMA.txt y escalabilidad_FLUIDO.txt):

    | Clase y mosaico | N         | CPU 1 núcleo | CPU 16 núcleos | GPU float64 | GPU float32 |
    | --------------- | --------- | ------------ | -------------- | ----------- | ----------- |
    | SIGMA, m = 1    | 2048      | 53,05 ms     | 55,61 ms       | 4,97 ms     | 4,17 ms     |
    | SIGMA, m = 8    | 131 072   | 3,75 s       | 3,40 s         | 57,35 ms    | 22,20 ms    |
    | SIGMA, m = 32   | 2 097 152 | 61,56 s      | 54,12 s        | 922,02 ms   | 342,13 ms   |
    | FLUIDO, m = 1   | 2024      | 46,23 ms     | 47,85 ms       | 4,66 ms     | 4,16 ms     |
    | FLUIDO, m = 8   | 129 536   | 3,51 s       | 3,16 s         | 55,91 ms    | 21,66 ms    |
    | FLUIDO, m = 32  | 2 072 576 | 57,75 s      | 51,60 s        | 896,29 ms   | 337,52 ms   |

    Aceleración del total (mismos ficheros):

    | Clase y mosaico     | float64 / 1 núcleo | float64 / 16 núcleos | float32 / 1 núcleo | float32 / 16 núcleos |
    | ------------------- | ------------------ | -------------------- | ------------------ | -------------------- |
    | SIGMA, m = 1        | 10,7               | 11,2                 | 12,7               | 13,4                 |
    | SIGMA, m = 8        | 65,5               | 59,3                 | 169,2              | 153,2                |
    | SIGMA, m = 16 a 32  | 66,8–67,4          | 58,7–60,7            | 179,0–180,5        | 158,2–162,4          |
    | FLUIDO, m = 1       | 9,9                | 10,3                 | 11,1               | 11,5                 |
    | FLUIDO, m = 8       | 62,7               | 56,6                 | 161,9              | 146,1                |
    | FLUIDO, m = 16 a 32 | 64,4–64,9          | 57,6–58,0            | 171,1–171,7        | 152,9–154,0          |

    - La aceleración se estabiliza desde m = 8 en float64 y desde m = 16 en float32.
    - Comprobación frente a m = 1, diferencia máxima (mismos ficheros). SIGMA: float64 2,1e-13, CPU (1 y 16 núcleos) 7,0e-12 y
      float32 1,07e-2 (1 valor por encima de tolerancia desde m = 16). FLUIDO: float64 1,3e-13, CPU 3,5e-12 y float32
      5,7e-3 (1 valor, solo con m = 32). En float32 se esperaba.
    - Memoria de FLUIDO con m = 32: RAM del proceso en CPU 6716 MB (1 núcleo) y 6923 MB (16)
      (escalabilidad/escalabilidad_FLUIDO_cpu_hilos_<N>_resumen.txt); pool de la GPU 10178 MB en float64 y 7804 MB en
      float32 (escalabilidad/gpu_escalabilidad_FLUIDO_<tipo>.csv). La de SIGMA está más arriba.
  - **FLUIDO frente a SIGMA con m = 32** (divergencia de warps, prueba de la carta del 04/12; calculado,
    escalabilidad/escalabilidad_SIGMA.csv y escalabilidad_FLUIDO.csv). FLUIDO es el último frame de
    movie-l1.40-FLU-p5-T0.2.nc (N = 2024):
    - Total de la GPU: 896 frente a 922 ms en float64 (−3 %) y 338 frente a 342 ms en float32 (−1 %), con un 1,2 %
      menos de partículas. En el total no se ve penalización.
    - Por etapa, en float32 las del kernel tardan más: t_vecinos_psi 13,0 frente a 9,5 ms (+36 %), t_d1 5,5 frente a
      4,4 (+25 %) y t_vecinos_parche 17,3 frente a 16,1 (+7 %). En float64 cambian menos de un 5 %. t_psi sube un
      11 % (float64) y un 30 % (float32). Son etapas de milisegundos: el total lo marcan t_imagenes y t_momentos
      (~750 de los ~900 ms en float64).
    - El pool de la GPU es un 11–12 % mayor en FLUIDO (10178 frente a 9066 MB en float64;
      escalabilidad/gpu_escalabilidad_<clase>_<tipo>.csv). Probablemente porque las tablas (N, M) se rellenan hasta el máximo
      de vecinas, que en el fluido es mayor; no se ha comprobado.
    - Limitaciones: un solo frame de cada clase. FLUIDO tiene además menos vecinas de media (3,97 frente a 5 con
      rc = 1,3·d1), así que la comparación mezcla la variabilidad y el número de vecinas. La divergencia no se mide
      directamente (sin perfilador): solo se ve su efecto en los tiempos.
  - **Uso de los hilos en la CPU.** Con 16 núcleos la CPU va como mucho ~1,14 veces más rápido que con 1, y con los 1133 frames
    algo más lento. Cociente de tiempos (1 núcleo / 16) por etapa (calculado, comparar_tiempos.csv y
    escalabilidad/escalabilidad_<clase>.csv; la última columna es el histórico del Gold 5320,
    ../tiempos_gold5320/comparar_tiempos.csv):

    | Etapa            | Matriz (1133 frames) | SIGMA, m = 32 | FLUIDO, m = 32 | Matriz, Gold 5320 (histórico) |
    | ---------------- | -------------------- | ------------- | -------------- | ----------------------------- |
    | t_arbol          | 0,99                 | 1,00          | 0,99           | 1,08                          |
    | t_d1             | 0,55                 | 4,26          | 4,19           | 1,11                          |
    | t_vecinos_psi    | 0,87                 | 1,57          | 1,69           | 1,30                          |
    | t_psi            | 0,97                 | 0,97          | 1,00           | 1,06                          |
    | t_vecinos_parche | 1,00                 | 1,34          | 1,36           | 1,36                          |
    | t_imagenes       | 0,99                 | 1,01          | 0,99           | 1,28                          |
    | t_momentos       | 1,01                 | 1,03          | 0,99           | 1,41                          |
    | total            | 0,96                 | 1,14          | 1,12           | 1,30                          |

    - Solo usan varios hilos las consultas de cKDTree: query en d1 (vecinos.fijas_kdtree) y query_ball_point en las
      dos búsquedas (vecinos.radio_kdtree), con workers = hilos. Por eso t_d1 llega a ~4 con m = 32.
    - No usan hilos:
      - La construcción del árbol (cKDTree no tiene workers): t_arbol.
      - Lo que se hace después de cada consulta: contar las listas (map(len)), concatenarlas, la imagen mínima y
        _desde_parejas (argsort y asignación). Por eso las búsquedas se quedan en 1,3–1,7.
      - Las operaciones elemento a elemento de NumPy (exp en psi y en las imágenes, logaritmo y resúmenes): NumPy no
        las reparte en hilos y OMP_NUM_THREADS no les afecta.
      - Los matmul de imagenes_parche (32×M · M×32 por partícula) y momentos_hu (4×32 · 32×32): son muchas matrices
        demasiado pequeñas para que les compense tener más hilos de OpenBLAS. Con varios hilos no ganan, y en local
        incluso tardan más. OPENBLAS_NUM_THREADS solo ayuda con matrices grandes.
    - Comprobado en local (15/12/2026; i7-1255U desde WSL, OpenBLAS 0.3.34, 1 frente a 6 hilos):
      - El matmul por lotes de 65 536 matrices 32×25 · 25×32 tarda 0,25 s con 1 hilo y 0,38 s con 6: más hilos lo
        hacen más lento, no más rápido.
      - El exp del mismo tamaño tarda 0,46 y 0,53 s. Como no usa hilos, esa diferencia da una idea del ruido de la
        medida.
      - Un matmul grande (4096×1024 · 1024×1024) baja de 0,23 a 0,12 s: OpenBLAS sí aprovecha los hilos, pero no con
        las matrices pequeñas de este código.
      - No se ha medido por qué el matmul pequeño tarda más con 6 hilos.
    - En el Gold 5320 t_imagenes y t_momentos iban 1,1–1,4 veces más rápido con 16 núcleos, aunque no usan hilos. En el 6548Y+
      esa diferencia no aparece (0,99–1,03). No se ha medido de dónde salía.
    - Limitación de la referencia de CPU: con 16 núcleos es el mismo código NumPy, con solo las consultas del árbol
      en paralelo. No es una CPU paralelizada a fondo (por ejemplo, repartiendo los lotes entre procesos). La
      aceleración frente a 16 núcleos es frente a esta implementación, el mismo algoritmo que en GPU (decisión de
      este apartado); no se ha cambiado el código.
- Cambios pedidos por el cotutor (carta del 16/12/2026):
  - Tests de GPU sin GPU: con CuPy instalado y sin GPU (un nodo de CPU de Ladón) fallaban 73 de 74 en lugar de
    saltarse, porque el importorskip solo mira si CuPy se puede importar. Ahora tests/conftest.py
    (pytest_collection_modifyitems) pregunta a CuPy cuántas GPU hay y, si no hay ninguna o CUDA da error, salta los
    tests de los ficheros test_gpu_*.py con el motivo «CuPy está instalado, pero no hay ninguna GPU disponible» (se ve
    con -rs). Comprobado en local con un CuPy falso sin GPU: antes, 73 fallos y 1 pasa; ahora, 74 saltados.
  - Consecuencia en Ladón: si slurm/tests_gpu.slurm cayera en un nodo donde CuPy no ve la GPU, los tests se
    saltarían y el trabajo acabaría sin error, así que con --dependency=afterok seguiría la cadena (matriz y
    escalabilidad en GPU). Por eso tests_gpu.slurm comprueba antes de pytest que cupy.cuda.runtime.getDeviceCount()
    es mayor que 0 y, si no (o si CUDA da error), termina con error y no se lanza lo que depende de él.
  - Versiones del entorno de Ladón: requirements-ladon.txt es la salida de pip freeze del entorno tfg (Python 3.12.16,
    módulo CUDA/12.9.1), sin la línea del propio paquete y con packaging fijado a mano (26.4). Las diferencias con el
    portátil (Python 3.12.14 y algunas dependencias indirectas) están en docs/ENTORNO_LADON.md, apartado 2.

## 5. Dónde se buscan las vecinas de psi y las del parche (30/11/2026)

**Problema.** psi_k y los momentos de Hu necesitan vecinas buscadas con radios distintos
(1,3 · d1 y 2,5 · d1). Si a imagenes_parche se le pasan las de psi, no da ningún error: el
resultado es otro. La comprobación que tiene solo detecta vecinas demasiado lejanas.

**Opciones:**
- A. Que Vecinos guarde el radio e imagenes_parche exija el suyo. Lo detecta siempre, pero
  hay que cambiar Vecinos y todas las búsquedas.
- B. Que resumir_hu busque las vecinas por dentro. Evita el error, pero ata momentos_hu a
  cKDTree y deja de ser compartido con la GPU.
- C. Que matriz.py haga las dos búsquedas en un solo sitio.

**Decisión: C.** El único punto son las funciones buscar_vecinos_psi y buscar_vecinos_parche de
matriz.py, que usan calcular_fila y los transformadores de scikit-learn (01/12/2026; matriz.csv sale
idéntica). No cambia lo que ya funciona, momentos_hu sigue siendo compartido y se comprueba con un test.

**Limitación.** Si se llama a imagenes_parche fuera de matriz.py, hay que pasarle las vecinas
correctas (está en su docstring).

**En GPU** (09/12/2026). gpu_matriz.py tiene sus propias buscar_vecinos_psi y buscar_vecinos_parche, con los mismos
nombres y radios, pero con gpu_vecinos.radio_celdas: es el único punto de la GPU donde se buscan las dos.


## 6. Equipo de las medidas en CPU (30/11/2026)

Las medidas locales se hacen en un portátil con un i7-1255U: 10 núcleos físicos (2 P + 8 E) y
12 hilos. Desde WSL se ven 6 núcleos, así que de la CPU solo se guardan en
matriz_parametros.json el modelo y los hilos lógicos. También se guardan las variables
OMP_NUM_THREADS y OPENBLAS_NUM_THREADS.

En Ladón (09/12/2026), las medidas de CPU van en ladon_v4_short (hasta el 17/12/2026, ver el cambio
de abajo) y el modelo queda en el JSON de parámetros y en
lscpu.txt de cada medida (resultados/tiempos/cpu_hilos_N/). El del nodo de GPU queda en
resultados/matriz/gpu/gpu_lscpu.txt (gpu_matriz.slurm), para anotar los dos si no coinciden (apartado 4).

**Modelos medidos en Ladón** (15/12/2026; lscpu.txt de cada medida y, en cpu_matriz, que no lo guarda, matriz_parametros.json; en resultados/ladon/). No coinciden, y
ladon_v4_short no es homogénea:

| Nodo                                       | Modelo de CPU            | Núcleos | Frecuencia (base / máx.) | L3      |
| ------------------------------------------ | ------------------------ | ------- | ------------------------ | ------- |
| ladon_v4_short: 1 y 16 núcleos (histórico) | Intel Xeon Gold 5320     | 2 × 26  | 2,2 / 3,4 GHz            | 78 MB   |
| ladon_v4_short: cpu_matriz                 | Intel Xeon Silver 4210R  | 2 × 10  | 2,4 / 3,2 GHz            | 27,5 MB |
| gpu_v4_short: GPU y, desde el 17/12, CPU   | Intel Xeon Gold 6548Y+   | 2 × 32  | — / 4,1 GHz              | 120 MB  |

- En las medidas de GPU la CPU solo lee los ficheros y hace los resúmenes, así que su modelo influye poco;
  se anotan los tres en la memoria, como pidió el cotutor.
- Las medidas de 1 y de 16 núcleos tienen que ir en el mismo modelo para que su cociente solo dependa de los hilos.
  Decisión: cpu_tiempos.slurm y cpu_escalabilidad.slurm fijan el Gold 5320 y se repiten las de 1 núcleo. Hecho
  (15/12/2026, por la tarde): todas las medidas de tiempo de CPU del apartado 4 son ya del Gold 5320
  (sustituidas el 17/12/2026: ver el cambio de abajo).
  - Nodos de ladon_v4_short (sinfo): ladon01-04 (40 CPU), ladon09-12 (20 CPU, Silver 4210R) y ladon17-20 (52 CPU,
    Gold 5320). No tienen features, así que no vale --constraint, y --nodelist pediría todos los nodos de la lista:
    se usa --exclude=ladon[01-04],ladon[09-12].
  - Ni los JSON ni lscpu.txt guardan el nombre del nodo. Según sacct (NodeList):
    - Matriz: cpu_matriz (108653) en ladon11; cpu_tiempos con 16 núcleos (108658) y con 1 (108879) en ladon17.
    - Escalabilidad de SIGMA: 16 núcleos (108660) en ladon17 y 1 (108880) en ladon19.
    - Escalabilidad de FLUIDO: 1 y 16 núcleos (108881 y 108882) en ladon17.
    - Medidas descartadas de 1 núcleo en el Silver 4210R: cpu_tiempos (108657) en ladon11 y cpu_escalabilidad
      (108659) en ladon12.
  - La medida descartada muestra cuánto pesa el modelo: la matriz con 1 núcleo tardó 121,2 s en el Silver 4210R y
    96,7 s en el Gold 5320.
  cpu_matriz.slurm no se fija: su matriz es la referencia de la comparación y no entra en los tiempos.

**Cambio (17/12/2026): las medidas de CPU pasan a los nodos de la Blackwell.** Lo pide el cotutor: cada comparación, con la
misma CPU y la misma GPU, sin mezclar equipos.
- Nodos ladon27, 28 y 29 de gpu_v4_short: Xeon Gold 6548Y+ (64 CPU) y RTX PRO 4500 Blackwell. cpu_tiempos.slurm,
  cpu_escalabilidad.slurm y cpu_grandes.slurm van ahí sin pedir GPU, con --exclude=ladon25,ladon301,ladon[30502-30503] (los
  nodos de la partición con otras GPU). Guardan el nodo en lscpu.txt y paran si el modelo no es el 6548Y+.
- Se repiten cpu_tiempos (1 y 16 núcleos), cpu_escalabilidad (SIGMA y FLUIDO, 1 y 16), gpu_matriz (en
  resultados/tiempos/gpu_matriz/, sin tocar resultados/matriz/gpu/) y gpu_escalabilidad (SIGMA y FLUIDO). Motivo de repetir
  gpu_matriz: en float32 un solo frame tardó 1,27 s y subía la media a 6,1 ms (mediana 4,8). En la nueva, la media es 4,29 ms
  y la mediana 4,12 (comparar_tiempos.txt).
- **Hecho (17/12/2026): CPU en ladon28 y GPU en ladon27**, todos los trabajos COMPLETED y con los .err vacíos. Los dos nodos son
  iguales: Xeon Gold 6548Y+ (lscpu.txt de cada medida). Salidas en resultados/ladon/salidas/:
  - GPU, en ladon27: gpu_grandes de nvt (109583) y del bloque 2 (109584), gpu_matriz (109585) y gpu_escalabilidad de SIGMA
    (109623) y de FLUIDO (109624). En estos dos últimos el nodo está en el nombre de la salida y
    en sacct_gpu_escalabilidad.txt; desde ahora lo escribe el propio gpu_escalabilidad.slurm (gpu_lscpu_<clase>.txt) y para si
    la CPU no es el 6548Y+.
  - CPU, en ladon28, con 1 núcleo y con 16: cpu_tiempos (109586 y 109591), cpu_escalabilidad de SIGMA (109587 y 109592) y de
    FLUIDO (109588 y 109593), y cpu_grandes de nvt (109589 y 109594) y del bloque 2 (109590 y 109595).
- **Regla:** CPU y GPU se comparan siempre con estas medidas (resultados/ladon/tiempos/). Las del Gold 5320 no se borran, pero
  quedan solo como referencia histórica (resultados/ladon/tiempos_gold5320/) y no se usan para ninguna aceleración.
- Limitación: con el límite de 16 CPU no se puede reservar un nodo entero, y otros trabajos pueden meter ruido. Se usa la
  mediana por frame.

Por qué 16 núcleos apenas mejoran a 1, y con los 1133 frames tardan algo más: apartado 4, "Por qué la matriz tarda algo más con
16 núcleos que con 1" y "Uso de los hilos en la CPU".


## 7. Columnas de la matriz (30/11/2026)

Una fila por frame (1133) y 33 columnas:
- 7 de información, que no entran al clasificador: fichero, frame, etiqueta, serie, presion,
  temperatura y n_particulas.
- 12 de psi: media y desviación de |psi_k| y psi_k global (módulo de la media) para k = 4, 5, 6 y 12.
- 14 de Hu: media y desviación de los 7 invariantes, tras el logaritmo con signo.

N, la densidad, la caja y d1 no se usan como características, porque serían un atajo para el
clasificador.

El histograma de |psi6| no entra en esta matriz: va al conjunto ampliado (cotutor, 01/12/2026). Hecho (14/12/2026):
está en el conjunto ampliado de la decisión 9.


## 8. Clasificación con scikit-learn (01/12/2026)

**Decisión.**
- Los transformadores no aprenden y dan exactamente lo mismo que matriz.csv (comparar_caminos.py: 0 valores
  distintos). Los experimentos usan la matriz.
- kNN, random forest, SVM (RBF) y perceptrón multicapa, con tres conjuntos: psi, Hu y psi + Hu.
- Validación externa LeaveOneGroupOut por series (21 particiones; HEX-p40 va con HEX-p60, ver abajo): no depende de una
  semilla y siempre se entrena con al menos 2 series de cada clase. Cada prueba tiene una sola clase, así que las
  métricas se calculan con las 1133 predicciones juntas, y aparte por serie.
- Hiperparámetros con StratifiedGroupKFold(3) sobre las series de entrenamiento y exactitud balanceada. La
  estandarización va dentro del Pipeline. En 6 de las 63 particiones internas falta una clase en la validación,
  nunca en el entrenamiento.
- Las rejillas (en clasificacion_parametros.json) se fijaron antes de ver los resultados. En un empate se queda la
  primera combinación, y el orden no siempre va de más simple a más complejo (en SVM, gamma scale va antes que 0,01 y es
  mayor). El MLP va sin early_stopping, que mezclaría frames de una misma serie. Semilla 0.
- Sin pesos de clase en los resultados principales, para que los cuatro estén en las mismas condiciones (kNN y MLP
  no tienen class_weight). Como la memoria menciona la ponderación, class_weight='balanced' en RF y SVM queda como
  experimento complementario.

**Resultados** (fallos de 1133; entre paréntesis, con 'balanced'):

  |               | psi   | Hu     | psi + Hu |
  | ------------- | ----- | ------ | -------- |
  | kNN           | 1     | 1      | 1        |
  | Random forest | 0 (0) | 15 (1) | 0 (0)    |
  | SVM           | 1 (0) | 1 (0)  | 11 (6)   |
  | MLP           | 1     | 1      | 1        |

Ningún MLP llega a max_iter (0 de 1701 ajustes internos y 0 de 63 finales). Diferencias de un frame no
permiten ordenar los clasificadores.

**Limitaciones** (analizar_fallos.py):
- Validación interna saturada: en SVM con psi + Hu hay entre 3 y 10 combinaciones de 12 empatadas en cada partición.
  En FLUIDO-p5 empataron 10 y se eligió la primera (C = 0,1, gamma = 0,1), que falla 11 frames. No se cambia el
  desempate, porque sería elegirlo mirando la prueba.
- Extrapolación a presiones no vistas con Hu: los 12 frames de SQ-p10 que falla random forest salen del rango de SQ-p6
  y SQ-p8 en 8 de las 14 columnas, hacia los valores de HEX. Son los 11 de T = 0,1 y la copia del último de
  ellos que abre T = 0,15.
- El frame 10 de H-p10-T0.25 está en la frontera con el fluido: psi6 global 0,38 (0,57 en H-p10 con T ≤ 0,2 y 0,03
  en FLUIDO-p10 a T = 0,3) y 83,7 % de partículas con 5 vecinas. Está más desordenado, pero no es un fluido. Es el
  único fallo de las 8 combinaciones con un fallo. Random forest con Hu falla 3 frames de ese fichero (7, 9 y 10),
  pero como SIGMA.
- Frames repetidos (simulaciones encadenadas): 79 parejas de frames casi iguales dentro de una misma serie (distancia
  menor que 0,01 en las columnas estandarizadas): el último de un fichero y el primero del siguiente. En las clases
  ordenadas es calentamiento encadenado (64 parejas) y en el fluido, enfriamiento (15). La validación por series lo cubre,
  pero los 1133 frames no son independientes.
- HEX-p50 arranca con la caja de p = 60: el frame 0 de HEX-p50-T0.1 es idéntico al de HEX-p60-T0.1 (misma caja y mismas
  posiciones, densidad 1,5649), sin equilibrar. Desde el frame 1 la caja se expande y se equilibra en p = 50 (densidad
  ~1,522). Es la única pareja repetida entre series distintas, y entre clases no hay ninguna: 1 de los 99 frames de
  HEX-p50, una fuga de un frame en cada una de las dos particiones. No se ve en los resultados, porque HEX se acierta
  siempre, y se deja como está (cotutor, 03/12/2026).
- Solo hay 21 series (3 de SQ, 3 de FLUIDO y 4 de HEX) y una semilla.

**HEX-p40 se simuló a p = 60** (comprobación del grupo del cotutor, 03/12/2026):
- Densidad: la de HEX-p40 coincide con la de HEX-p60 en las 9 temperaturas (de 1,565 a 1,549). En las demás series HEX
  crece con la presión como debe (p = 50, 60, 80 y 100: 1,522, 1,565, 1,634 y 1,690 a T = 0,1), y también en FLUIDO, SQ,
  H y SIGMA.
- Causa: error de etiquetado en la simulación original. No son ficheros duplicados: las trayectorias son distintas.
- Qué se ha hecho: la matriz no se recalcula (son cristales HEX válidos y las características son intensivas). HEX-p40
  pasa a la serie HEX-p60 en info_fichero (SERIES_CORREGIDAS en lectura.py), para que sus frames no se repartan entre
  entrenamiento y prueba. La presión sigue siendo la del nombre del fichero (40); la corrección se explica en un
  comentario. Al volver a generar matriz.csv, las 26 características salen idénticas como texto y solo cambia la serie
  de las 99 filas de HEX-p40.
- Efecto en la clasificación (22 series frente a 21; los resultados con 22 se guardan fuera del repositorio): las 1133
  predicciones de cada una de las 18 combinaciones (12 sin pesos y 6 con 'balanced') son idénticas, y por tanto la
  exactitud balanceada y los fallos de la tabla de arriba también. analizar_fallos.py da lo mismo.

**average=None en las métricas por clase** (carta del cotutor del 16/12/2026): metricas_por_clase llama a
precision_recall_fscore_support con average=None explícito, porque el cotutor vio un aviso de que el valor por defecto
cambiará en scikit-learn 1.12. Lo vio en local, con Python 3.13 y scikit-learn 1.10; con scikit-learn 1.9.1 (la del
portátil y la de Ladón) ese aviso no aparece. average=None ya es el valor por defecto, así que los resultados no
cambian. Comprobado (16/12/2026): recalculando las métricas por clase a partir de las predicciones guardadas, los 360
valores (12 combinaciones sin pesos y 6 con 'balanced') son idénticos como texto a los de clasificacion_clases.csv y
clasificacion_balanced_clases.csv.


## 9. Conjunto ampliado y selección de características (14/12/2026)

Objetivo 8; cartas del cotutor del 12/11 (apartados 2.2 y 2.3) y del 01/12 (punto 2). La matriz base (26 columnas) y
matriz.csv no cambian.

**Conjunto ampliado** (ampliada.py; scripts/matriz/generar_matriz_ampliada.py, en resultados/matriz/ampliada/):
349 candidatas por frame.
- psi_k con rc = 1,25, 1,3 y 1,4 · d1 (los factores de la comprobación con g(r), decisión 1) y k = 3, 4, 5, 6, 7, 8,
  10 y 12. De |psi_k(j)|: media, desviación, global y percentiles 10, 25, 50, 75 y 90 (192 columnas).
- Hu con R = 1,5, 2,5 y 3,5 · d1 y P = 32 (P casi no cambia nada, decisión 2). De cada invariante tras el logaritmo
  con signo: media, desviación y los mismos percentiles (147).
- Histograma de |psi6| con rc = 1,3 · d1: fracción de partículas (con vecinas) en 10 tramos iguales de [0, 1] (10).
  Es intensivo: no depende de N.
- Ningún NaN ni infinito y ninguna columna constante en los 1133 frames. Las 26 columnas comunes con la matriz base
  son idénticas (diferencia 0). Unos 8 minutos.

**Selección** (seleccion.py; scripts/clasificacion/seleccionar.py, en resultados/clasificacion/seleccion/):
- Selectores de scikit-learn tal cual, como pasos del Pipeline VarianceThreshold → StandardScaler → selector →
  clasificador. Todo se ajusta solo con las series de entrenamiento de cada partición (carta del 12/11), con la misma
  validación que la decisión 8: LeaveOneGroupOut por series y, dentro, StratifiedGroupKFold(3) con exactitud
  balanceada. El número de columnas (5, 10, 20 o 40) se elige en la validación interna junto con los
  hiperparámetros del clasificador. "completo" usa todas las columnas que no son constantes en el entrenamiento.
  - Filtro: SelectKBest(f_classif).
  - Envolvente: RFE con regresión logística (quita el 10 % de las columnas de partida en cada paso).
  - Integrado: SelectFromModel con random forest (300 árboles, semilla 0), las más importantes.
- VarianceThreshold va dentro del Pipeline en vez de quitar antes las columnas constantes, para que también eso se
  decida solo con el entrenamiento.
- **Por qué no SequentialFeatureSelector**: su validación interna no recibe las series sin activar el metadata routing
  de scikit-learn, así que mezclaría frames de una misma serie entre entrenamiento y validación y premiaría columnas
  que reconocen series. Además, con 349 candidatas prueba cada columna en cada paso: unas 4 horas con kNN y mucho más
  con SVM o MLP. RFE no tiene validación interna propia (no hay fuga) y con regresión logística es rápido; con random
  forest repetiría el criterio del integrado.
- Pipeline con caché (memory) para no reajustar el selector con cada combinación de hiperparámetros del clasificador.
  36 minutos en total (estimado antes: unos 40).

**Resultados** (fallos de 1133; entre paréntesis, columnas usadas, media por partición):

  |               | base (26) | completo (349) | filtro    | envolvente | integrado  |
  | ------------- | --------- | -------------- | --------- | ---------- | ---------- |
  | kNN           | 1         | 0              | 0 (6,0)   | 1 (14,3)   | 0 (7,6)    |
  | Random forest | 0         | 0              | 0 (10,2)  | 0 (11,2)   | 0 (9,8)    |
  | SVM           | 11        | 0              | 0 (12,1)  | 6 (9,8)    | 0 (11,4)   |
  | MLP           | 1         | 1              | 0 (6,2)   | 3 (10,0)   | 0 (12,4)   |

- Con 6–12 columnas elegidas por el filtro o el integrado se aciertan los 1133 frames con los cuatro clasificadores:
  como con las 349 (que fallan 1 con MLP). El envolvente (con regresión logística, que no es el clasificador final) es el peor.
- El completo frente a la base: solo cambian kNN (1 → 0) y SVM (11 → 0; los 11 fallos de la base venían de un empate en la
  validación interna, decisión 8). Son diferencias de pocos frames: no permiten decir que el ampliado clasifique mejor.

**Estabilidad** (veces que se elige cada columna en las 21 particiones; seleccion.txt y seleccion_frecuencias.png):
- Filtro: muy estable. psi6 global con los tres rc y la fracción de partículas con |psi6| ≥ 0,9 (último tramo del
  histograma) en 20–21 de 21 con los cuatro clasificadores, y psi4 global (rc = 1,25) en 17–20. De 4 a 6 columnas en
  al menos el 90 % de las particiones, de 20 a 43 distintas.
- Envolvente: los tramos del histograma (03 y 06 en 18–20 de 21; 05, 01 y 02 algo menos) y la desviación de φ2 con
  R = 1,5 (17–18). Solo 1 o 2 columnas en al menos el 90 %, de 34 a 50 distintas.
- Integrado: psi6 con rc = 1,4 (p90, media, global y p75, en 14–18 de 21) y psi8 con rc = 1,25 (p50 y p90). Casi
  ninguna llega al 90 % (0 o 1), de 23 a 44 distintas.
- Por descriptor (no por columna), en al menos el 90 % de las particiones: psi6 y el histograma siempre en el filtro
  (y psi4 con random forest y SVM), el histograma en el envolvente, y psi6 en el integrado (y psi8 con SVM y MLP). El
  resto varía: de 4 a 6 descriptores distintos en el filtro, de 7 a 10 en el integrado y de 11 a 14 en el envolvente.
- Una causa probable de que cambien las columnas del envolvente y el integrado es que hay muchas casi iguales (el mismo
  descriptor con tres rc, o la media y los percentiles). No se ha medido la correlación entre ellas.

**Sentido físico** (mediana por clase en los 1133 frames; FLUIDO / SQ / H / SIGMA / HEX):
- psi6 global (rc = 1,3): 0,02 / 0,00 / 0,58 / 0,00 / 0,98. Separa HEX, y también H de SIGMA, que
  tienen las dos 5 vecinas: en H los psi6 de las partículas tienen una orientación común (el global es alto) y en SIGMA se
  cancelan.
- Fracción con |psi6| ≥ 0,9 (tramo 09): 0,08 / 0 / 0 / 0 / 1,00. Es HEX.
- psi4 global (rc = 1,25): 0,02 / 0,98 / 0,40 / 0,22 / 0,00. Es SQ, y gradúa H y SIGMA.
- Con estas tres el filtro, que mira cada columna por separado, ya tiene los parámetros de orden de cada red.
- Tramos del histograma que elige el envolvente: el 06 (|psi6| entre 0,6 y 0,7) es sobre todo H (0,33), pero
  también aparece en el fluido (0,10; 0 en las demás), y el 03 (entre 0,3 y 0,4) está en el fluido (0,14) y en SIGMA (0,10). Es la forma de la distribución de |psi6|.
- psi8 con rc = 1,25 (p50, integrado): 0,42 / 0,95 / 0,38 / 0,18 / 0,06. En la red cuadrada, con 4 vecinas a 90°,
  psi8 vale 1 igual que psi4 (8 · 90° = 720°), como pasa con psi12: es otra forma de medir el orden cuadrado.
- psi6 con rc = 1,4 (p90, integrado): 0,81 / 0,29 / 0,62 / 0,33 / 1,00. Separa HEX y H de SQ y SIGMA, aunque con el
  fluido alto.
- Hu: el filtro no lo elige nunca, y aun así no falla ningún frame, así que psi y el histograma bastan. En el
  integrado es entre el 4 y el 13 % de las columnas elegidas. En el envolvente, en torno a la cuarta parte (sobre todo
  φ2 y φ3 con R = 1,5 y φ6 con R = 3,5), en 18–19 de las 21 particiones.

**Limitaciones:**
- La clasificación ya está saturada con la base y con el completo: la selección no puede mejorar la exactitud; lo
  que muestra es que bastan 5–12 columnas y cuáles.
- En un empate, GridSearchCV se queda con la primera combinación y el número de columnas va de menor a mayor
  (5, 10, 20, 40): con la validación interna saturada tiende a quedarse con 5. Es una consecuencia del desempate,
  no una prueba de que 5 sea el óptimo.
- La frecuencia de cada columna depende de qué otras columnas casi iguales haya en el conjunto: hay que leerla por
  descriptor además de por columna.
- El envolvente usa regresión logística para ordenar las columnas, no el clasificador final.
- 21 series y una semilla, como en la decisión 8.


## 10. Predicción del conjunto nuevo, HSSS_2D_nuevo (17/12/2026)

Carta del cotutor del 16/12/2026 (la del dataset) y LEEME del conjunto. Es solo para predecir. Código: prediccion.py,
scripts/clasificacion/predecir.py, slurm/cpu_prediccion.slurm y slurm/gpu_prediccion.slurm.

**Qué se usa:**
- Bloque 1 (bloque1_prueba; 128 ficheros, 15 series a presiones que no están en HSSS_2D): acierto, matriz de
  confusión y clase predicha frente a T.
- Bloque 3 (bloque3_fusion; 67 ficheros, SQ-p8, H-p10, SIGMA-p12 y HEX-p60): clase predicha y probabilidad frente a T.
- El bloque 2 (unas 520 000 partículas) y la validación nvt (2,1 millones) se usan para los tiempos y la dependencia con N,
  no para predecir (apartado 11).
- Cada bloque se procesa por separado y nunca junto con HSSS_2D: hay series y ficheros que se llaman igual.

**Entrenamiento:**
- Con HSSS_2D completa, los 1133 frames, y su HEX-p40 en la serie HEX-p60 (decisión 8), como dice la carta (apartado
  3.1). El LEEME (8.1) propone sustituir esa HEX-p40 o quitarla: no se hace, para que los resultados anteriores sigan
  valiendo.
- Un modelo final por clasificador y conjunto: la misma búsqueda que en cada partición de la decisión 8 (mismas
  rejillas, StratifiedGroupKFold(3) por series, exactitud balanceada, semilla 0, sin pesos), ahora con las 21 series.
  Los hiperparámetros los elige esa búsqueda, así que pueden no ser los de una partición concreta.
- El frame 0 se usa en el entrenamiento, como hasta ahora, y se descarta en la predicción, como pide la carta. Es una
  asimetría: en los dos conjuntos el frame 0 es el final de la temperatura anterior o la configuración de partida.

**Etiqueta independiente** (etiquetas/etiquetas_bloque1.csv y etiquetas_bloque3.csv):
- La clase del nombre es solo la estructura de partida. La etiqueta se calcula sin ningún clasificador (desplazamiento
  cuadrático medio y red de vecinas), es una por fichero y vale para los frames 1 a 10.
- Se cruza por el nombre del fichero, que no se repite dentro de cada bloque. Da error si falta o sobra algún fichero, si
  la carpeta no es la del bloque o si no coincide la temperatura.
- El acierto solo cuenta los frames con una de las cinco clases: 1040 en el bloque 1 (104 ficheros) y 640 en el 3 (64).
  Los de transformado (21 y 2 ficheros) e indeterminado (3 y 1) se predicen y se guardan en el mismo CSV con
  cuenta = 0, para discutirlos.

**HEX-p40 del bloque 1**: está simulada de verdad a p = 40, así que no va a la serie HEX-p60. La corrección de series
(SERIES_CORREGIDAS) solo se aplica si la carpeta de datos es datos/HSSS_2D; en cualquier otra, no. Comprobado
(17/12/2026): sin opciones y con --datos datos/HSSS_2D, matriz.csv sale idéntica a la anterior.

**Matriz en CPU y en GPU.** La predicción se hace con la matriz de CPU. La de GPU (float64 y float32) se calcula también
para los dos bloques y se compara con la de CPU (comparar_cpu_gpu.py, mismas tolerancias que en el apartado 4), para
comprobar que coinciden con datos nuevos. La comparación va al final del trabajo de GPU, porque sin clasificación son
segundos.

**Salidas:** resultados/matriz/nuevo/<bloque>/ (cpu/, gpu/ y analisis/) y resultados/clasificacion/prediccion/<bloque>/.

**Probabilidades:**
- kNN, random forest y MLP: predict_proba. En las figuras, la media de los frames 1 a 10.
- SVM: CalibratedClassifierCV (sigmoide, ensemble=False) con los mismos pliegues por series que la búsqueda interna. No
  se usa SVC(probability=True) por dos motivos:
  - Su calibración interna no conoce las series y mezclaría frames de una misma serie.
  - Está obsoleto. Comprobado en el entorno tfg (17/12/2026), con scikit-learn 1.9.1: da un FutureWarning (obsoleto
    desde la 1.9, se elimina en la 1.11). CalibratedClassifierCV no da ningún aviso.
- La clase predicha de la SVM es la de SVC.predict, y en algún frame puede no ser la más probable tras calibrar.
  prediccion_resumen.csv guarda en cuántos pasa (probabilidad_distinta). En los demás clasificadores solo puede pasar si
  hay un empate de probabilidad.

**Limitaciones:**
- Fuera del rango de temperaturas del entrenamiento: SQ llega a T = 0,2, H y SIGMA a 0,25 y HEX y FLUIDO a 0,5. No es
  solo HEX-p60 por encima de 0,5: también los sólidos de SQ y SIGMA que aguantan a T mayor (SQ-p7, SQ-p9 y SQ-p8 a 0,25;
  SIGMA-p12 a 0,275).
- Una transición a mitad de un fichero queda como indeterminado: la etiqueta no dice en qué frame ocurre.
- De los transformados solo se sabe z (cerca de 6), no la estructura final.
- Cada serie parte del último frame de un fichero de HSSS_2D, y los frames de un fichero no son independientes.
- Una sola semilla.

**Resultados en Ladón** (17/12/2026; trabajos 109551 a 109554, todos COMPLETED; copiados en resultados/ladon/). 1408 y
737 filas, sin ningún NaN.

Acierto (exactitud, %) en los frames que cuentan (1040 en el bloque 1 y 640 en el 3):

| Clasificador  | B1, psi | B1, Hu | B1, psi + Hu | B3, psi | B3, Hu | B3, psi + Hu |
| ------------- | ------- | ------ | ------------ | ------- | ------ | ------------ |
| kNN           | 100,0   | 99,9   | 100,0        | 93,4    | 86,1   | 95,2         |
| Random forest | 99,9    | 93,8   | 99,1         | 99,7    | 76,3   | 99,8         |
| SVM           | 100,0   | 99,9   | 100,0        | 94,4    | 90,5   | 92,3         |
| MLP           | 100,0   | 99,1   | 100,0        | 94,1    | 86,1   | 91,9         |

- Bloque 1: con psi hay como mucho 1 fallo de 1040. Los fallos de Hu están sobre todo en random forest (64).
- Bloque 3: los estados intermedios están puestos a propósito para que unos clasificadores fallen más que otros (cotutor).
  Sumando las 12 combinaciones hay 642 fallos:
  - 611 (95 %) son de HEX-p60, todos por encima de T = 0,5, la T máxima de HEX en el entrenamiento. A T = 0,5 no falla
    ninguno. Con psi y con psi + Hu empiezan entre T = 1,5 y 1,7 (HEX se predice como H y, en MLP con psi + Hu, también
    como FLUIDO). Con Hu empiezan antes: en random forest falla casi todo desde T = 0,7 (lo predice como SQ).
  - 23 son de SQ-p8 a T = 0,275, en los frames 1 a 3, la primera temperatura ya etiquetada como FLUIDO.
  - 8 son de SIGMA-p12 a T = 0,375 (FLUIDO predicho como SIGMA, random forest con Hu), también la primera con FLUIDO.
  - Random forest con psi y con psi + Hu acierta los 160 frames de HEX-p60, pero con una probabilidad media de HEX que
    baja a 0,62 y 0,46 a T = 2.

Matriz de GPU frente a la de CPU (mismas tolerancias que en el apartado 4, sin cambiarlas):
- float64, bloque 1: ningún valor fuera de tolerancia.
- float64, bloque 3: 1 valor fuera, hu7_media en el frame 9 de movie-l1.40-SQ-p8-T0.25.nc (SQ, T = 0,25): CPU
  0,227763561296 y GPU 0,227763559066 (abs 2,2e-9, con un umbral de 1,2e-9). hu7_std cambia 3,9e-9, dentro de tolerancia.
  - Las otras 24 características de ese frame coinciden hasta 5e-13, así que las vecinas son las mismas.
  - Explicación: cancelación en φ7 = w·a − u·b. Si el cambio es de una sola partícula, los de la media y la desviación
    dan para ella |φ7| ≈ 1,6e-20 y un cambio de φ7 de 1,6e-25. Como φ7 es casi nulo, es un error relativo de 1e-5, y
    el logaritmo lo convierte en ≈ 4,5e-6 (2,2e-9 en la media de 2024 partículas).
  - El tamaño es el esperable: en los 1133 frames de HSSS_2D, al invertir el orden de las vecinas, el error de φ7 en las
    partículas más sensibles es de 1e-13 a 2e-12 veces √(φ3·φ4³), la escala de los términos que se restan (del orden de
    5e-13 en SQ, con las medianas del apartado 3).
  - Medido en Ladón (17/12/2026, en CPU): hay una partícula así, la 1051, con |φ7| = 1,56e-20 (−19,8081 con el logaritmo), y
    en ese frame ninguna pareja cambia de lado del corte de psi en float32 (la más cercana, a 1,05e-4 de rc).
    Al invertir el orden de las vecinas, también en CPU, su valor cambia 4,8e-8.
  - No medido: los ≈ 4,5e-6 de la GPU están deducidos del cambio de la media, no leídos de la partícula en la GPU. Los
    dos cambios se entienden como redondeo en un φ7 casi nulo, y que el de la GPU sea mayor se atribuye a que allí es
    distinto el orden de las operaciones, no solo el de las vecinas.
- float32: en cada bloque, las psi que se salen lo hacen todas en un único frame, el mismo para todas: el 5 de
  movie-l1.40-SQ-p9-T0.35.nc en el bloque 1 (11 de las 12) y el 3 de movie-l1.40-HEX-p60-T2.nc en el 3 (7 de las 12).
  Cambian hasta 2,9e-4 y 3,2e-4; en los demás frames, 4,3e-7 como mucho.
  - Causa: una pareja justo por encima de rc que en float32 cae dentro del corte. Confirmado en Ladón (17/12/2026)
    contando las vecinas en float64 y en float32 (en CPU, con el mismo criterio que el kernel). Cambia una sola pareja
    en cada frame:
    - SQ-p9-T0.35, frame 5: partículas 1482 y 1668, con r/rc − 1 = 5,04e-8; pasan de 4 a 5 vecinas.
    - HEX-p60-T2, frame 3: partículas 66 y 2657, con r/rc − 1 = 1,37e-6; pasan de 5 a 6 vecinas.
  - El tamaño cuadra: en 10 frames de HSSS_2D (fluido o T > 0,3), cambiar a mano la pareja más cercana a rc mueve las
    medias de psi de 2e-5 a 2e-4 (medianas, según k), y 4e-4 como mucho.
  - hu5, hu6 y hu7_media se salen en 122, 86 y 118 frames (bloque 1) y en 39, 25 y 42 (bloque 3), por los cambios de
    signo, como en HSSS_2D (apartado 4).

## 11. Sistemas grandes reales: bloque 2 y validación nvt (17/12/2026)

Código: grandes.py, scripts/tiempos/comparar_grandes.py, slurm/cpu_grandes.slurm y slurm/gpu_grandes.slurm.

**Qué se mide.** Tiempo por frame en CPU (1 y 16 núcleos) y en GPU (float64 y float32), aceleración y escalado con N, con
sistemas reales en lugar del mosaico:
- Bloque 2 (HSSS_2D_nuevo/bloque2_grande): 21 ficheros, uno por serie, de 518 144 a 540 672 partículas.
- Validación nvt (complementos/validacion_protocolo/nvt): HEX-p60 con 2 107 392 partículas.
- La predicción del bloque 2 queda fuera: el foco son los tiempos.

**Cómo.** El método del apartado 4: etapas por separado, mediana por frame, sin contar la lectura y con Hu por lotes de
65 536 partículas en CPU y en GPU (generar_matriz.py --lote; por defecto, sin lotes, como hasta ahora). Todo en los nodos
de la Blackwell (apartado 6).
- El frame 0 es la réplica exacta de la configuración de partida. Se calcula, pero no entra en los tiempos: hace de
  calentamiento de cada fichero. Quedan los frames 1 a 10: 210 en el bloque 2 y 10 en nvt.
- No hay repeticiones de un mismo frame: la mediana es sobre frames distintos.

**¿Dependen de N las características?** Solo se mira en el bloque 2, comparando con el último frame del fichero de HSSS_2D
con el mismo nombre, que es la configuración de partida antes de replicar (16 × 16, o 14 × 14 en HEX):
- Origen del bloque 2: en los 21 ficheros la densidad (inventario.csv del conjunto, 5 decimales) coincide con la del último
  frame del fichero de HSSS_2D y con la de ningún otro. Las posiciones no se han comparado una a una; si el origen no
  fuera ese, se vería en las diferencias del frame 0.
- nvt no se compara. Según el LEEME son 28 × 28 réplicas de conf_inicial.lammps, y su densidad (1,56453) no es la de ningún
  frame de HEX-p60-T0.1 de HSSS_2D (la del último es 1,56413). No parte de esa configuración, así que la comparación no
  separaría el efecto de N del cambio de configuración. Sus tiempos sí se usan.
- Frame 0: solo cambia N, así que la diferencia es numérica. No se espera la de float64: los .nc guardan las coordenadas
  en float32, y con una caja mayor pierden precisión. En local, con réplicas de 6 × 6 y 12 × 12 guardadas en float32, la
  diferencia llega a 5e-7 en psi y a 1,4e-2 en Hu (los cambios de signo de φ5–φ7, apartado 3).
- Frames 1 a 10: el sistema ya ha evolucionado. Se compara su media con el origen y, como referencia, se da la fluctuación
  entre los frames 1 a 10 del origen.
- psi_global va aparte: es el módulo de la media de psi, y en un sistema desordenado baja como 1/√N. En FLUIDO sí depende
  de N, y no es un error.
- H-p20 y SIGMA-p20 se transforman durante la simulación (LEEME del conjunto). Se dan aparte y solo con los frames que
  conservan la clase de partida (etiquetas_bloque2_por_frame.csv). En los tiempos entran todos los frames.

**Limitaciones:** las réplicas del bloque 2 salen de los mismos ficheros con los que se entrena, así que no es una prueba
independiente, y de 2,1 millones hay un solo estado (HEX-p60).

**Resultados en Ladón** (17/12/2026; CPU en ladon28 y GPU en ladon27, trabajos en el apartado 6). Los ficheros que se citan están
en resultados/ladon/tiempos/grandes/; «calculado», como en el apartado 4.

Tiempo por frame, mediana de los frames 1 a 10, sin la lectura (comparar_grandes.txt):

| Conjunto y clase | N               | Frames | CPU 1 núcleo | CPU 16 núcleos | GPU float64 | GPU float32 |
| ---------------- | --------------- | ------ | ------------ | -------------- | ----------- | ----------- |
| Bloque 2, todas  | 518 144–540 672 | 210    | 15,31 s      | 13,73 s        | 230,0 ms    | 85,8 ms     |
| Bloque 2, FLUIDO | 518 144         | 30     | 15,26 s      | 13,65 s        | 233,4 ms    | 88,5 ms     |
| Bloque 2, SQ     | 518 144         | 30     | 14,92 s      | 13,44 s        | 226,3 ms    | 84,4 ms     |
| Bloque 2, H      | 540 672         | 50     | 16,17 s      | 14,56 s        | 243,0 ms    | 91,0 ms     |
| Bloque 2, SIGMA  | 524 288         | 60     | 15,34 s      | 13,79 s        | 230,0 ms    | 85,8 ms     |
| Bloque 2, HEX    | 526 848         | 40     | 14,73 s      | 13,19 s        | 220,6 ms    | 81,5 ms     |
| nvt (HEX)        | 2 107 392       | 10     | 59,73 s      | 52,92 s        | 886,4 ms    | 324,9 ms    |

Aceleración del total y tiempo por partícula (comparar_grandes.txt):

| Conjunto        | float64 / 1 núcleo | float64 / 16 núcleos | float32 / 1 núcleo | float32 / 16 núcleos | µs por partícula (CPU 1, CPU 16, float64, float32) |
| --------------- | ------------------ | -------------------- | ------------------ | -------------------- | -------------------------------------------------- |
| Bloque 2, todas | 66,6               | 59,7                 | 178,5              | 160,0                | 29,2; 26,2; 0,439; 0,164                           |
| nvt             | 67,4               | 59,7                 | 183,8              | 162,9                | 28,3; 25,1; 0,421; 0,154                           |

Por etapa, mediana por frame en ms (comparar_grandes.txt):

| Etapa            | B2, CPU 1 | B2, CPU 16 | B2, float64 | B2, float32 | nvt, CPU 1 | nvt, CPU 16 | nvt, float64 | nvt, float32 |
| ---------------- | --------- | ---------- | ----------- | ----------- | ---------- | ----------- | ------------ | ------------ |
| t_arbol          | 96,1      | 96,2       | —           | —           | 432,5      | 426,6       | —            | —            |
| t_copia          | —         | —          | 1,38        | 1,12        | —          | —           | 5,57         | 4,80         |
| t_d1             | 445,0     | 105,3      | 3,33        | 1,15        | 1876,7     | 450,8       | 13,35        | 4,52         |
| t_vecinos_psi    | 1325,2    | 895,3      | 3,94        | 2,05        | 6413,4     | 4263,3      | 16,16        | 9,40         |
| t_psi            | 464,8     | 436,1      | 15,85       | 2,43        | 1718,2     | 1775,3      | 60,50        | 9,00         |
| t_vecinos_parche | 3369,5    | 2660,0     | 7,75        | 3,83        | 13300,9    | 10083,0     | 26,87        | 13,12        |
| t_imagenes       | 6854,8    | 6883,3     | 152,03      | 53,97       | 25346,1    | 25231,4     | 572,73       | 198,36       |
| t_momentos       | 2676,8    | 2659,2     | 41,91       | 17,95       | 10459,2    | 10391,6     | 167,96       | 72,09        |
| t_resumen_hu     | 46,8      | 46,8       | 3,82        | 3,33        | 181,2      | 211,8       | 23,15        | 13,67        |
| total            | 15312,3   | 13728,1    | 230,01      | 85,80       | 59733,6    | 52922,4     | 886,41       | 324,94       |

- Medido: el tiempo crece en proporción a N. De HEX del bloque 2 a nvt, N se multiplica por 4,00 y el tiempo por 4,05 (1 núcleo),
  4,01 (16), 4,02 (float64) y 3,99 (float32) (calculado, comparar_grandes.txt).
- Medido: la aceleración es la del mosaico. Con el mismo N (m = 16), los tiempos de SIGMA difieren como mucho un 1 % de los del
  mosaico, y los de FLUIDO son entre un 5 y un 7 % mayores (calculado, comparar_grandes.txt y
  ../escalabilidad/escalabilidad_<clase>.txt).
- Medido: con estos N, 16 núcleos sí ganan a 1, pero solo 1,12 veces en el bloque 2 y 1,13 en nvt (calculado, comparar_grandes.txt).
  t_imagenes y t_momentos, que no usan hilos, son más de la mitad del tiempo (apartado 4).
- Medido: en GPU manda t_imagenes: el 66 % del total en float64 y el 63 % en float32 en el bloque 2 (calculado,
  comparar_grandes.txt).
- Medido: pool de la GPU, 5652 MB (float64) y 3365 MB (float32) en el bloque 2, y 7939 y 5331 MB en nvt
  (<conjunto>/gpu/gpu_matriz_parametros_<tipo>.json).
- No medido: por qué FLUIDO tarda más que su mosaico. El bloque 2 tiene tres presiones y frames distintos, y el mosaico repite un
  solo frame.

Características de GPU frente a las de CPU (bloque2_grande/analisis/comparar_cpu_gpu.txt, 231 frames, y
nvt/analisis/comparar_cpu_gpu.txt, 11; con el frame 0 y las tolerancias del apartado 4):

| Conjunto | Tipo    | Fuera de tolerancia | Máx. en psi | Máx. en Hu          |
| -------- | ------- | ------------------- | ----------- | ------------------- |
| Bloque 2 | float64 | 0 de 26             | 4,4e-16     | 1,2e-10 (hu7_std)   |
| Bloque 2 | float32 | 0 de 26             | 1,1e-6      | 2,1e-3 (hu7_media)  |
| nvt      | float64 | 0 de 26             | 2,2e-16     | 2,0e-11 (hu5_std)   |
| nvt      | float32 | 0 de 26             | 1,5e-7      | 1,2e-3 (hu7_media)  |

- Medido: en float32 no se sale ningún valor, y con los 1133 frames de N ~ 2000 se salían hu5, hu6 y hu7_media en 119, 81 y 107
  frames (../../matriz/analisis/comparar_cpu_gpu.txt).
- No medido: se atribuye a que el cambio de signo de una partícula (apartado 3) pesa 1/N en la media. No se han contado los
  cambios de signo.
- Las matrices de CPU con 1 y con 16 núcleos son idénticas byte a byte en los dos conjuntos (<conjunto>/cpu_hilos_1/matriz.csv y
  cpu_hilos_16/matriz.csv).

¿Dependen de N las características? (bloque 2; comparar_grandes.txt)
- Medido, frame 0 (solo cambia N): hasta 1,0e-6 en psi y 1,8e-2 en Hu. Es lo que se esperaba por las coordenadas en float32.
- Medido, frames 1 a 10: la diferencia mediana con el origen no pasa de la fluctuación mediana del origen, salvo en psi_global
  de FLUIDO (1,16e-2 frente a 8,58e-3) y, por muy poco, en Hu de H (1,85e-2 frente a 1,79e-2). El máximo sí la supera en varios
  grupos: por ejemplo, 0,64 frente a 0,38 en Hu de H.
- Medido, psi_global en FLUIDO: su media en los frames 1 a 10 es entre 0,03 y 0,08 veces la del origen. Con 256 veces más
  partículas, 1/√N da 0,06 (calculado, bloque2_grande/cpu_hilos_1/matriz.csv y ../../matriz/cpu/matriz.csv).
- Medido, los que se transforman: en psi (media y desviación) la diferencia mediana es 3,3e-2 en H-p20 (2 frames válidos) y
  6,2e-3 en SIGMA-p20 (8), frente a fluctuaciones de 1,7e-3 y 1,5e-3. Cambian ya antes de perder la etiqueta (frames válidos,
  en comparar_grandes_caracteristicas.csv).
- No medido: qué parte de los máximos de los frames 1 a 10 viene de N y cuál de que la simulación ha seguido. Solo el frame 0
  separa las dos cosas.

## 12. Formato de las figuras (17/12/2026)

**Decisión.** Todas las figuras van a 300 dpi y con coma decimal en todos los números (ejes, barras de color, leyendas, títulos y
anotaciones). El formato está en un solo sitio, figuras.py, y todos los scripts de figuras guardan con guardar_figura.
- La coma de los ejes la pone un formato propio y no el idioma del sistema, que puede no estar instalado. Los ejes logarítmicos
  (potencias de 10) no tienen decimales y no cambian.
- guardar_figura avisa si queda algún número con punto. Los CSV, TXT y JSON y los nombres de las columnas siguen con punto; en
  seleccion_frecuencias.png los nombres llevan coma solo en el dibujo (psi6_rc1,30_media).

**Volver a dibujar sin recalcular** (opción --solo-figuras: no escribe ningún CSV, TXT ni JSON):
- De los CSV guardados: sensibilidad_hu.py, clasificar.py (con y sin --balanced), seleccionar.py, predecir.py, ver_matriz.py,
  comparar_tiempos.py, comparar_escalabilidad.py, comparar_grandes.py y comparar_cpu_gpu.py (sin clasificar).
- g_r.py no puede: las curvas no se guardan. Las calcula otra vez (~3 minutos), sin tocar sus tablas. figura_parches.py lee cinco
  frames de los .nc y dibujar_redes.py usa redes sintéticas: segundos, y solo escriben figuras.

**Figuras de Ladón.** Se redibujan en el portátil con lo traído a resultados/ladon/ y se guardan en resultados/figuras_ladon/, con
las mismas subcarpetas (comandos en docs/ENTORNO_LADON.md, apartado 5). La memoria usa las de figuras_ladon/. La regla de no
escribir en resultados/ladon/ la comprueba ahora figuras.comprobar_salida, que da error.

**Comprobado** (17/12/2026), comparando con una copia anterior de resultados/: los 397 CSV, TXT y JSON (con las predicciones) son
idénticos byte a byte, y resultados/ladon/ entera también; solo cambian los .png. En las de predecir.py, que ya tenían este
formato, solo cambian las marcas enteras de algunos ejes («1» pasa a «1,0», como en las demás).

**g_r.csv** (resultados/validacion/) es del 30/11/2026, anterior a agrupar HEX-p40 con HEX-p60 (decisión 8). Al repetir g_r.py solo
cambia la serie de esas 9 filas; los números y g_r.txt salen idénticos.

## 13. Escalado fuerte de la CPU y energía de la GPU (20/12/2026; energía de la CPU corregida el 22/12/2026)

Origen: carta del cotutor del 20/12/2026 (revisión de la memoria, sección 3). La estimación de la energía de la CPU se corrigió
con la carta del 21/12/2026 (revisión de la memoria v8). Código: scripts/tiempos/comparar_hilos.py, scripts/tiempos/energia.py
y slurm/gpu_energia.slurm. El código de cálculo no cambia.

**Escalado fuerte.** El bloque 2 entero con 1, 2, 4, 8 y 16 núcleos, con slurm/cpu_grandes.slurm sin cambios.
- La carta propone unos pocos frames de un fichero. Se usa el bloque entero para aprovechar las medidas de 1 y 16 núcleos del
  17/12/2026 (apartado 11) y que todas sean iguales: mismos frames, mismo lote y mismo nodo (ladon28).
- Mediana por frame de los frames 1 a 10, sin la lectura: S(p) = T1/Tp y E(p) = S(p)/p, en el total y por etapa.
- Ley de Amdahl, S(p) = 1/(f + (1 − f)/p), ajustada por mínimos cuadrados a la aceleración del total. La incertidumbre de f es
  el error típico del ajuste. Solo entran los p > 1: S(1) = 1 por definición y contarlo bajaría el error sin dar información.

**Energía de la GPU (medida).** nvidia-smi lee la potencia de la tarjeta cada 100 ms y se integra por trapecios entre el inicio y
el fin de cada cálculo.
- 60 s en reposo antes de calcular, para separar la energía por encima del reposo.
- Ventanas largas, como pide la carta: el bloque 2 entero en float64 y en float32, y el conjunto original 5 veces en cada una.
- Energía por configuración (J) y configuraciones por kWh, entre todos los frames calculados (231 y 5 × 1133, con el frame 0).
- La ventana es el proceso entero: arranque, compilación de los kernels, lectura, cálculo y escritura. Separar el cálculo
  obligaría a cambiar los scripts de cálculo. La tabla da también los segundos de cálculo y de lectura.

**Energía de la CPU (estimación).** Los contadores del procesador (RAPL) solo los lee el administrador. Se estima con el TDP del
Gold 6548Y+, 250 W por procesador de 32 núcleos, por el tiempo de cálculo y lectura ya medido del bloque 2 y del conjunto
original. Se presenta como estimación, no como medida, y así queda escrito en la tabla y en la figura. La carta del 20/12/2026
pedía presentarla como cota superior; la del 21/12/2026 acepta llamarla solo «estimación» (desde el 22/12/2026).
- Método (desde el 22/12/2026): 250/32 W × núcleos ocupados de media × tiempo de cálculo y lectura. Los núcleos ocupados de
  media son TotalCPU/Elapsed de sacct, del trabajo de Slurm que midió cada tiempo: cpu_tiempos para el conjunto original y
  cpu_grandes para el bloque 2. Fichero: resultados/ladon/salidas/sacct_cpu_energia.txt; energia.py lo lee con `--sacct` y,
  sin él, avisa y no da filas de la CPU.
- Por qué: la carta del 21/12/2026 señala que la primera estimación, proporcional a los núcleos asignados (7,8 W con 1 y
  125 W con 16), está inflada con 16 núcleos. Con este código solo trabajan unos pocos: solo las consultas a cKDTree van en
  varios hilos (escalado fuerte, más arriba).
- Núcleos ocupados de media (TotalCPU/Elapsed):

| Trabajo | Conjunto | Asignados | Elapsed  | TotalCPU  | Ocupados |
| ------- | -------- | --------- | -------- | --------- | -------- |
| 109586  | Original | 1         | 00:01:09 | 01:06.725 | 0,97     |
| 109591  | Original | 16        | 00:01:12 | 01:25.809 | 1,19     |
| 109590  | Bloque 2 | 1         | 00:59:33 | 59:07.430 | 0,99     |
| 109595  | Bloque 2 | 16        | 00:53:17 | 02:23:26  | 2,69     |

  Los trabajos del bloque 2 con 2, 4 y 8 núcleos (109820 a 109822) ocupan 1,15, 1,40 y 1,84 de media. Están en el fichero, pero
  la tabla de energía solo tiene 1 y 16 núcleos.
- Potencia estimada: 7,8 W (bloque 2) y 7,6 W (original) con 1 núcleo; con 16, 21,0 W y 9,3 W, en lugar de 125 W.
- El fichero resultados/ladon/tiempos/energia/energia.txt (y su .csv y su .png) es el ANTIGUO, calculado en Ladón el
  20/12/2026 con los núcleos asignados (método inflado). No se sobrescribe: en el portátil no se escribe en resultados/ladon/.
  Las tablas y la figura nuevas están en resultados/figuras_ladon/tiempos/energia/.

**Limitaciones:**
- Con 1 núcleo, la estimación de la CPU puede quedarse corta: un núcleo solo, con turbo, y la parte común del procesador
  (caché L3 y controladores de memoria) pueden gastar más que 1/32 del TDP. No está medido.
- Los núcleos ocupados son la media de todo el trabajo de Slurm (arranque, lectura, cálculo, escritura y, en cpu_tiempos, la
  comprobación de la matriz), y se aplican al tiempo de cálculo y lectura. TotalCPU cuenta el tiempo de usuario y de sistema
  de los procesos del trabajo, no la espera.
- nvidia-smi mide solo la tarjeta: no cuenta la CPU que la acompaña. El TDP tampoco cuenta la memoria RAM.
- Las bases no son idénticas: la ventana de la GPU incluye el arranque del proceso y la de la CPU no, porque no está medido. Pesa
  más en el conjunto original, con unos 5 s de cálculo por lanzamiento, y perjudica a la GPU.
- En las GPU recientes, power.draw es, según la documentación de nvidia-smi, la media del último segundo. Las ventanas cortas
  salen suavizadas.
- Con el límite de 16 CPU no se reserva el nodo entero: otros trabajos pueden meter ruido en los tiempos.

**Resultados** (resultados/tiempos/grandes/bloque2_grande/hilos/comparar_hilos.txt; la energía, en
resultados/figuras_ladon/tiempos/energia/energia.txt, con el método del 22/12/2026):

Escalado fuerte, bloque 2 en ladon28, mediana por frame del total (sin la lectura):

| Núcleos p | Total (ms) | S(p)  | E(p)  |
| --------- | ---------- | ----- | ----- |
| 1         | 15312      | 1,000 | 1,000 |
| 2         | 14465      | 1,059 | 0,529 |
| 4         | 13973      | 1,096 | 0,274 |
| 8         | 13602      | 1,126 | 0,141 |
| 16        | 13728      | 1,115 | 0,070 |

- Ley de Amdahl (4 puntos, p > 1): f = 0,883 ± 0,004 y aceleración máxima 1/f = 1,133.
- Con 16 núcleos solo aceleran las etapas con consultas a cKDTree en varios hilos: d1, 4,22; vecinas de psi, 1,48; vecinas del
  parche, 1,27. Las demás se quedan en torno a 1, y las imágenes del parche (unos 6,9 s de los 13,7 s por frame) no cambian.
- De 8 a 16 núcleos el total no mejora (1,126 y 1,115).

Energía. La medida válida es la del trabajo 109861 (20/12/2026, ladon27). Potencia de la GPU en reposo: 8,0 W.

| Conjunto | Configuración  | Origen     | Núcleos ocupados | J/configuración | Configuraciones/kWh |
| -------- | -------------- | ---------- | ---------------- | --------------- | ------------------- |
| Bloque 2 | CPU 1 núcleo   | estimación | 0,99             | 119,79          | 30 052              |
| Bloque 2 | CPU 16 núcleos | estimación | 2,69             | 290,52          | 12 392              |
| Bloque 2 | GPU float64    | medida     | -                | 40,685          | 88 485              |
| Bloque 2 | GPU float32    | medida     | -                | 19,156          | 187 933             |
| Original | CPU 1 núcleo   | estimación | 0,97             | 0,427           | 8 438 826           |
| Original | CPU 16 núcleos | estimación | 1,19             | 0,547           | 6 577 145           |
| Original | GPU float64    | medida     | -                | 0,372           | 9 686 462           |
| Original | GPU float32    | medida     | -                | 0,292           | 12 346 361          |

- Energía total por configuración; por encima del reposo, la GPU da 38,529 y 18,175 J en el bloque 2 y 0,323 y 0,247 J en el
  original (float64 y float32). Las cifras de la GPU no cambian.
- Con el método antiguo (núcleos asignados) la CPU daba 120,66 y 1726,76 J en el bloque 2 y 0,441 y 7,348 J en el original (1 y
  16 núcleos). Con 16 núcleos la estimación baja unas 6 veces en el bloque 2 y unas 13 en el original; con 1 núcleo apenas cambia.
- En el bloque 2 la GPU gasta menos por configuración que la estimación de la CPU con 1 núcleo: unas 3 veces menos en float64 y
  unas 6 en float32. Con 16 núcleos la CPU gasta unas 2,4 veces más que con 1 para ir 1,12 veces más rápido (antes, unas 14).
- En el conjunto original las cifras de la GPU y de la CPU son del mismo orden (0,37 y 0,29 J frente a 0,43 J con 1 núcleo y
  0,55 J con 16), con el arranque del proceso incluido solo en la GPU y la reserva sobre la estimación con 1 núcleo (limitaciones).
