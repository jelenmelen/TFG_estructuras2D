# Desarrollo de un Sistema de Reconocimiento y Clasificación de Estructuras Bidimensionales en GPU

Trabajo Fin de Grado   |   Grado en Ingeniería Informática   |   ETSIINF, Universidad Politécnica de Madrid

- Autora: Elena Gallego Alcázar
- Tutor: Nazario Félix González
- Cotutor: Antonio Díaz Pozuelo

A partir de simulaciones 2D de partículas core-corona se calculan descriptores de cada
configuración (parámetros de orden y momentos de Hu) y se clasifica su estructura: fluido, cuadrada
(SQ), H, sigma o hexagonal (HEX).

## Instalación

Se necesita Python 3.10 o posterior. Se recomienda instalarlo en un entorno aislado, por ejemplo con conda:

```bash
conda create -n tfg python=3.12
conda activate tfg
```

Después, desde la carpeta raíz:

```bash
pip install -r requirements.txt
pip install -e .
```

La versión en GPU usa CuPy (`requirements-gpu.txt`, CUDA 12.x).
Solo hace falta en el clúster o en un ordenador con GPU NVIDIA.

Las versiones exactas del entorno de Ladón (`pip freeze`, con CuPy) están en `requirements-ladon.txt`.
Sirven para reproducir los resultados del clúster; en el portátil basta `requirements.txt`.

La configuración del clúster Ladón está en [docs/ENTORNO_LADON.md](docs/ENTORNO_LADON.md).

## Datos

Los ficheros `.nc` no están en el repositorio. Hay que copiarlos en
`datos/HSSS_2D/`, con las carpetas `FLuid`, `H`, `HEX`, `SQ` y `Sigma`.

El segundo conjunto, `datos/HSSS_2D_nuevo/`, es solo para predecir (nunca se entrena con él) y está solo en Ladón. Se
usan `bloque1_prueba` (15 series a presiones nuevas) y `bloque3_fusion` (calentamiento fino), cada uno por separado y
sin mezclarlos con `HSSS_2D`, con las etiquetas independientes de `etiquetas/`
([docs/DECISIONES.md](docs/DECISIONES.md), apartado 10).
`bloque2_grande` y la configuración `nvt` (2,1 millones de partículas) se usan solo para los tiempos y para comparar
características, nunca para clasificar ([docs/DECISIONES.md](docs/DECISIONES.md), apartado 11).

## Uso

```bash
pytest                                            # pruebas (las que usan los datos se saltan si no están)
python scripts/datos/explorar_dataset.py          # inventario del conjunto de datos
python scripts/datos/dibujar_redes.py             # figura de las redes de prueba
python scripts/validacion/g_r.py                  # g(r) y comparación de criterios (unos 3 minutos)
python scripts/validacion/validar_vecinas.py      # vecinas por clase en el último frame (decisión 1)
python scripts/validacion/validar_hu.py           # giro del parche y precisión de los momentos de Hu (decisiones 2 y 3)
python scripts/validacion/sensibilidad_hu.py      # Hu con R = 1,5; 2,5; 3,5 (por d1) y P = 16, 32, 64 (decisión 2; ~1 h, --cada N)
python scripts/validacion/figura_parches.py       # figuras de un parche por clase y de la ventana de la imagen
python scripts/matriz/generar_matriz.py           # matriz de características (unos 2 minutos; --hilos N y --salida DIR)
python scripts/matriz/ver_matriz.py               # figuras de la matriz
python scripts/matriz/comparar_caminos.py         # transformadores frente a la matriz (unos 4 minutos)
python scripts/clasificacion/clasificar.py        # clasificación por series (unos 8 minutos; --balanced: con pesos de clase)
python scripts/clasificacion/analizar_fallos.py   # análisis de los fallos y de los frames repetidos
python scripts/matriz/generar_matriz_ampliada.py  # conjunto ampliado de candidatas (unos 10 minutos)
python scripts/clasificacion/seleccionar.py       # selección de características sobre el conjunto ampliado (--particiones N para estimar)
python scripts/matriz/generar_matriz.py --datos datos/HSSS_2D_nuevo/bloque1_prueba \
    --salida resultados/matriz/nuevo/bloque1_prueba/cpu                     # matriz de un bloque del conjunto nuevo
python scripts/clasificacion/predecir.py --bloque bloque1_prueba            # entrena con HSSS_2D y predice el bloque
python scripts/tiempos/psi_un_frame.py            # psi_k por clase y tiempos de la búsqueda de vecinas
python scripts/tiempos/escalabilidad.py           # escalabilidad por mosaico en CPU (--hilos, --clase, --m, --repeticiones)
```

Estos necesitan los resultados de los trabajos de Ladón (la matriz de GPU y los tiempos). Se ejecutan allí, al
terminar los trabajos, y sus salidas se traen al portátil en `resultados/ladon/`
([docs/ENTORNO_LADON.md](docs/ENTORNO_LADON.md#5-traer-los-resultados-al-portátil)). Para repetirlos en local con lo
traído, se les da la ruta (`--matriz-cpu` y `--carpeta-gpu`, `--cpu-1`, `--cpu-16`, `--gpu-float64`... o `--carpeta`) y otra
carpeta de salida con `--salida`, porque en `resultados/ladon/` no se escribe (da error):

```bash
python scripts/matriz/comparar_cpu_gpu.py         # matriz de CPU frente a las de GPU (--sin-clasificacion: segundos)
python scripts/tiempos/comparar_tiempos.py        # tiempos por etapa: CPU con 1 y 16 núcleos frente a GPU
python scripts/tiempos/comparar_escalabilidad.py  # tiempo frente a N (log–log) y comprobación frente a m = 1
python scripts/tiempos/comparar_grandes.py        # sistemas reales de 520 000 y 2,1 millones de partículas: tiempos y características
python scripts/tiempos/comparar_hilos.py          # bloque 2 en CPU con 1, 2, 4, 8 y 16 núcleos: aceleración, eficiencia y ley de Amdahl
python scripts/tiempos/energia.py --sacct <fichero>   # energía por configuración: GPU medida y CPU estimada (TDP y núcleos ocupados)
```

Todas las figuras van a 300 dpi y con coma decimal (`figuras.py`). Con `--solo-figuras`, los scripts que además guardan tablas solo
dibujan: a partir de los CSV ya guardados y sin recalcular, salvo `g_r.py`, que no guarda las curvas
([docs/DECISIONES.md](docs/DECISIONES.md), apartado 12). Las figuras de Ladón se redibujan en el portátil, en
`resultados/figuras_ladon/` ([docs/ENTORNO_LADON.md](docs/ENTORNO_LADON.md#5-traer-los-resultados-al-portátil)).

En Ladón, la matriz y la clasificación se lanzan desde la raíz del proyecto con `sbatch slurm/cpu_matriz.slurm`.
Los trabajos de GPU, tiempos y escalabilidad, y el orden en que se lanzan, están en
[docs/ENTORNO_LADON.md](docs/ENTORNO_LADON.md#3-trabajos-de-slurm).

Los scripts y las salidas se organizan por etapa: cada script de `scripts/<etapa>/` escribe en
`resultados/<etapa>/`. Solo la matriz se separa en `resultados/matriz/cpu/` y `resultados/matriz/gpu/`.

## Estructura

```text
TFG_estructuras2D/
├── src/estructuras2d/
│   ├── __init__.py                    lista de módulos
│   ├── lectura.py                     lee los ficheros .nc y su información
│   ├── periodicidad.py                condiciones periódicas e imagen mínima (compartido CPU/GPU, xp)
│   ├── vecinos.py                     búsqueda de vecinas (por radio y por número fijo)
│   ├── gpu_vecinos.py                 búsqueda de vecinas en GPU (listas de celdas con un kernel de CUDA)
│   ├── parametros_orden.py            parámetros de orden psi_k y su resumen (compartido CPU/GPU, xp)
│   ├── momentos_hu.py                 momentos de Hu de un parche por partícula (compartido CPU/GPU, xp)
│   ├── matriz.py                      matriz de características: una fila por frame
│   ├── gpu_matriz.py                  matriz de características en GPU (float64 o float32)
│   ├── comparacion.py                 matriz de CPU frente a las de GPU
│   ├── tiempos.py                     tiempos por etapa y aceleraciones de CPU frente a GPU
│   ├── escalabilidad.py               mosaico m x m de un frame para medir la escalabilidad
│   ├── grandes.py                     sistemas grandes reales: tiempos por clase y características frente al origen
│   ├── distribucion_radial.py         g(r) y comprobación del radio de corte
│   ├── transformadores.py             transformadores de scikit-learn (psi y Hu)
│   ├── clasificacion.py               clasificadores, validación por series y métricas
│   ├── prediccion.py                  entrenamiento con HSSS_2D y predicción de HSSS_2D_nuevo
│   ├── ampliada.py                    conjunto ampliado de características (candidatas para la selección)
│   ├── seleccion.py                   selectores de scikit-learn y frecuencia de cada columna
│   ├── figuras.py                     formato común de las figuras (300 dpi y coma decimal)
│   └── redes.py                       redes perfectas para las pruebas
├── tests/
│   ├── conftest.py                    dónde están los datos
│   ├── test_lectura.py                lectura de los datos
│   ├── test_periodicidad.py           condiciones periódicas
│   ├── test_vecinos.py                búsqueda de vecinas
│   ├── test_parametros_orden.py       psi_k y valores de referencia
│   ├── test_momentos_hu.py            momentos de Hu
│   ├── test_sensibilidad_hu.py        sigma en píxeles y funciones de sensibilidad_hu.py
│   ├── test_matriz.py                 matriz de características
│   ├── test_comparacion.py            comparación de matrices
│   ├── test_tiempos.py                tiempos por etapa y aceleraciones
│   ├── test_escalabilidad.py          mosaico y medidas de escalabilidad
│   ├── test_grandes.py                sistemas grandes: frame 0, tiempos, características y --lote
│   ├── test_comparar_hilos.py         escalado fuerte y ajuste de la ley de Amdahl
│   ├── test_energia.py                integral de la potencia y energía por configuración
│   ├── test_distribucion_radial.py    g(r) y comparación de criterios
│   ├── test_transformadores.py        transformadores
│   ├── test_clasificacion.py          validación por series y métricas
│   ├── test_prediccion.py             etiquetas independientes, probabilidades y métricas de la predicción
│   ├── test_ampliada.py               conjunto ampliado (histograma, percentiles y columnas comunes)
│   ├── test_seleccion.py              selectores con datos sintéticos
│   ├── test_figuras.py                formato de las figuras y --solo-figuras
│   ├── test_gpu_compartidos.py        NumPy frente a CuPy en los módulos compartidos (solo con GPU)
│   ├── test_gpu_vecinos.py            búsqueda de vecinas en GPU frente a CPU (solo con GPU)
│   ├── test_gpu_hu.py                 momentos de Hu en GPU frente a CPU (solo con GPU)
│   └── test_gpu_matriz.py             fila de la matriz en GPU frente a CPU (solo con GPU)
├── scripts/
│   ├── datos/
│   │   ├── explorar_dataset.py        inventario del conjunto de datos
│   │   └── dibujar_redes.py           figura de las redes de prueba
│   ├── validacion/
│   │   ├── g_r.py                     g(r) por clase y comparación de criterios
│   │   ├── validar_vecinas.py         vecinas por clase con el radio de corte (decisión 1)
│   │   ├── validar_hu.py              giro del parche y precisión de Hu (decisiones 2 y 3)
│   │   ├── sensibilidad_hu.py         sensibilidad de Hu a R y P (decisión 2)
│   │   └── figura_parches.py          un parche por clase y ventana de la imagen
│   ├── matriz/
│   │   ├── generar_matriz.py          matriz de características, tiempos y parámetros
│   │   ├── generar_matriz_ampliada.py conjunto ampliado de candidatas
│   │   ├── gpu_generar_matriz.py      lo mismo en GPU (float64 y float32)
│   │   ├── comparar_cpu_gpu.py        matriz de CPU frente a las de GPU (diferencias y clasificación)
│   │   ├── ver_matriz.py              figuras de la matriz por clase
│   │   └── comparar_caminos.py        transformadores frente a la matriz
│   ├── clasificacion/
│   │   ├── clasificar.py              clasificación y métricas
│   │   ├── predecir.py                entrena con HSSS_2D y predice un bloque de HSSS_2D_nuevo
│   │   ├── analizar_fallos.py         análisis de los fallos y de los frames repetidos
│   │   └── seleccionar.py             selección de características (filtro, envolvente e integrado)
│   ├── tiempos/
│   │   ├── psi_un_frame.py            psi_k por clase y tiempos de la búsqueda de vecinas
│   │   ├── comprobar_matriz_hilos.py  matriz con N núcleos frente a la de CPU (con tolerancia)
│   │   ├── comparar_tiempos.py        tiempos por etapa: CPU con 1 y 16 núcleos frente a GPU
│   │   ├── escalabilidad.py           escalabilidad por mosaico en CPU
│   │   ├── gpu_escalabilidad.py       escalabilidad por mosaico en GPU
│   │   ├── comparar_escalabilidad.py  tiempo frente a N (log–log) y comprobación frente a m = 1
│   │   ├── comparar_grandes.py        sistemas grandes reales: tiempos y, en el bloque 2, características frente al origen
│   │   ├── comparar_hilos.py          escalado fuerte de la CPU (1 a 16 núcleos) y ley de Amdahl
│   │   └── energia.py                 energía por configuración en GPU (medida) y en CPU (estimación)
│   └── entorno/
│       └── comprobar_entorno_gpu.py   comprueba el entorno de GPU (CuPy, matmul y RawKernel)
├── slurm/
│   ├── cpu_matriz.slurm               matriz y clasificación en un nodo de CPU de Ladón
│   ├── comprobar_entorno_gpu.slurm    comprobación del entorno en un nodo de GPU de Ladón
│   ├── tests_gpu.slurm                tests de GPU (NumPy/CPU frente a CuPy)
│   ├── gpu_matriz.slurm               matriz en GPU, float64 y float32
│   ├── comparar_cpu_gpu.slurm         matriz de CPU frente a las de GPU (sin GPU)
│   ├── cpu_prediccion.slurm           matriz de un bloque de HSSS_2D_nuevo en CPU y predicción
│   ├── gpu_prediccion.slurm           la misma matriz en GPU y comparación con la de CPU
│   ├── cpu_tiempos.slurm              tiempos de la matriz en CPU (1 o 16 núcleos)
│   ├── cpu_escalabilidad.slurm        escalabilidad por mosaico en CPU (1 o 16 núcleos)
│   ├── gpu_escalabilidad.slurm        escalabilidad por mosaico en GPU, float64 y float32
│   ├── cpu_grandes.slurm              sistemas grandes reales en CPU (de 1 a 16 núcleos)
│   ├── gpu_grandes.slurm              sistemas grandes reales en GPU, float64 y float32
│   ├── gpu_energia.slurm              potencia de la GPU en reposo y durante el cálculo
│   └── salidas/                       salidas de los trabajos (no se suben al repositorio)
├── docs/
│   ├── DECISIONES.md                  decisiones de diseño y su justificación
│   └── ENTORNO_LADON.md               configuración del clúster Ladón y trabajos de Slurm
├── datos/                             ficheros .nc (no se suben al repositorio)
├── resultados/                        salidas generadas (no se suben al repositorio)
│   ├── datos/                         inventario
│   ├── validacion/                    g(r), redes, tablas de las decisiones 1 a 3, sensibilidad de Hu y parches
│   ├── matriz/
│   │   ├── cpu/                       matriz, tiempos y parámetros en CPU
│   │   ├── gpu/                       lo mismo en GPU (float64 y float32)
│   │   ├── nuevo/<bloque>/            matriz de cada bloque de HSSS_2D_nuevo (cpu/, gpu/ y analisis/)
│   │   ├── ampliada/                  conjunto ampliado de candidatas
│   │   └── analisis/                  figuras de la matriz, comparación de caminos y CPU frente a GPU
│   ├── clasificacion/
│   │   ├── sin_pesos/                 resultados principales
│   │   ├── balanced/                  con class_weight='balanced'
│   │   ├── fallos/                    análisis de los fallos
│   │   ├── prediccion/<bloque>/       predicción de cada bloque de HSSS_2D_nuevo
│   │   └── seleccion/                 selección de características
│   ├── tiempos/                       psi en un frame y comparación de tiempos CPU frente a GPU
│   │   ├── cpu_hilos_1/               matriz con 1 núcleo (cpu_tiempos.slurm)
│   │   ├── cpu_hilos_16/              matriz con 16 núcleos
│   │   ├── gpu_matriz/                matriz en GPU repetida para los tiempos
│   │   ├── escalabilidad/             tablas y figuras de la escalabilidad por mosaico
│   │   ├── energia/                   potencia de la GPU y energía por configuración
│   │   └── grandes/                   sistemas grandes reales (bloque2_grande/, con hilos/, y nvt/)
│   ├── tiempos_gold5320/              histórico: medidas de CPU en los Gold 5320 (15/12/2026)
│   ├── figuras_ladon/                 figuras de ladon/ redibujadas en el portátil (las de la memoria)
│   └── ladon/                         resultados traídos de Ladón (misma estructura, y salidas/ de Slurm)
├── pyproject.toml                     configuración del paquete y de pytest
├── requirements.txt                   dependencias de la versión en CPU
├── requirements-gpu.txt               dependencias de la GPU (clúster)
└── requirements-ladon.txt             versiones exactas del entorno de Ladón (pip freeze)
```

## Resultados

Los resultados (clasificación por series, predicción de `HSSS_2D_nuevo`, tiempos y energía) se generan con los scripts de
[Uso](#uso) en `resultados/`, que no se sube al repositorio. Los tiempos y la energía de la GPU se midieron en Ladón con el mismo
hardware para CPU y GPU (CPU en ladon28 y GPU en ladon27, Xeon Gold 6548Y+ y RTX PRO 4500 Blackwell). Los valores, su fichero de
origen y las explicaciones están en [docs/DECISIONES.md](docs/DECISIONES.md), apartados 4, 6, 8 a 11 y 13.

## Estado

- [x] Lectura de los datos y condiciones periódicas
- [x] Búsqueda de vecinas en CPU (bucles, fuerza bruta, listas de celdas y árbol k-d)
- [x] Parámetros de orden en CPU
- [x] Momentos de Hu en CPU
- [x] Matriz de características en CPU
- [x] Validación del radio de corte con g(r) y comparación de criterios
- [x] Integración con scikit-learn
- [x] Versión en GPU (programada)
- [x] Validación en Ladón: CPU frente a GPU (15/12/2026)
- [x] Predicción de HSSS_2D_nuevo (programada)
- [x] Predicción de los bloques 1 y 3 en Ladón (17/12/2026)
- [x] Tiempos con sistemas grandes reales (programados)
- [x] Medidas de CPU y de GPU en nodos idénticos (Gold 6548Y+) y sistemas grandes en Ladón (17/12/2026)
- [x] Escalado fuerte de la CPU y energía de la GPU (programados)
- [x] Escalado fuerte de la CPU y energía de la GPU en Ladón (20/12/2026)
