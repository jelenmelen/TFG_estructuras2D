"""
estructuras2d: reconocimiento y clasificación de estructuras bidimensionales

Módulos (los gpu_* son solo de GPU; periodicidad, parametros_orden y momentos_hu valen para CPU y GPU; el resto, CPU):
  lectura             -> lectura de los ficheros .nc y de su información
  periodicidad        -> condiciones periódicas e imagen mínima
  vecinos             -> búsqueda de vecinos (bucles, fuerza bruta, listas de celdas y árbol k-d)
  gpu_vecinos         -> búsqueda de vecinos en GPU (listas de celdas con un kernel de CUDA)
  parametros_orden    -> parámetros de orden psi_k
  momentos_hu         -> momentos de Hu de un parche alrededor de cada partícula
  matriz              -> matriz de características (una fila por frame, en CPU)
  gpu_matriz          -> matriz de características en GPU (float64 o float32)
  comparacion         -> matriz de CPU frente a las de GPU
  tiempos             -> tiempos por etapa y aceleraciones de CPU frente a GPU
  escalabilidad       -> mosaico m x m de un frame para medir la escalabilidad
  grandes             -> sistemas grandes reales: tiempos por clase y características frente al origen
  distribucion_radial -> g(r) y comprobación del radio de corte
  transformadores     -> transformadores de scikit-learn (psi y Hu)
  clasificacion       -> clasificadores, validación por series y métricas
  prediccion          -> entrenamiento con HSSS_2D y predicción de los bloques de HSSS_2D_nuevo
  ampliada            -> conjunto ampliado de características (candidatas para la selección)
  seleccion           -> selectores de scikit-learn y frecuencia de cada columna
  figuras             -> formato común de las figuras (300 dpi y coma decimal)
  redes               -> redes perfectas para las pruebas
"""
