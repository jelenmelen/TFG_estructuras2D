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