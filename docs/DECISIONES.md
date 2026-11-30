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
- El factor 1,3 es una elección: falta validarlo con la función de distribución
  radial g(r) (hueco entre la primera y la segunda capa de vecinas).
- d1 es una media: si en un mismo frame hay zonas más densas que otras,
  el mismo rc puede quedarse corto o largo según la zona.

**Pendiente:** comprobar 1,3 con g(r) por estructura y temperatura, y decidir si
las partículas con menos de 2 o 3 vecinas se excluyen del promedio.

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

**Para la memoria.** En SQ, HEX, H y el fluido el signo de phi_5 y phi_7 cambia de una
partícula a otra (cerca de la mitad son positivos), por el ruido térmico. Con el
logaritmo con signo la media sale cercana a 0 y la desviación es de unos 10-15: la
desviación refleja sobre todo el orden de magnitud de phi. Son valores pequeños, pero
por encima del redondeo de float64.

**Pendiente:** valor de ε en el logaritmo.
