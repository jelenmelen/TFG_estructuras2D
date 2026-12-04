# Desarrollo de un Sistema de Reconocimiento y Clasificación de Estructuras Bidimensionales en GPU

Trabajo Fin de Grado · Grado en Ingeniería Informática · ETSIINF, Universidad Politécnica de Madrid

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

La versión en GPU usará CuPy (`requirements-gpu.txt`, CUDA 12.x).
Solo hace falta en el clúster o en un ordenador con GPU NVIDIA.

La configuración del clúster Ladón está en [docs/ENTORNO_LADON.md](docs/ENTORNO_LADON.md).

## Datos

Los ficheros `.nc` no están en el repositorio. Hay que copiarlos en
`datos/HSSS_2D/`, con las carpetas `FLuid`, `H`, `HEX`, `SQ` y `Sigma`.

## Uso

```bash
pytest                               # pruebas (las que usan los datos se saltan si no están)
python scripts/explorar_dataset.py   # inventario del conjunto de datos
python scripts/dibujar_redes.py      # figura de las redes de prueba
python scripts/psi_un_frame.py       # psi_k por clase y tiempos de la búsqueda de vecinas
python scripts/generar_matriz.py     # matriz de características (unos 2 minutos)
python scripts/g_r.py                # g(r) y comparación de criterios (unos 3 minutos)
python scripts/ver_matriz.py         # figuras de la matriz
python scripts/comparar_caminos.py   # transformadores frente a la matriz (unos 4 minutos)
python scripts/clasificar.py         # clasificación por series (unos 8 minutos; --balanced: con pesos de clase)
python scripts/analizar_fallos.py    # análisis de los fallos y de los frames repetidos
python scripts/validar_vecinas.py    # vecinas por clase en el último frame (decisión 1)
python scripts/validar_hu.py         # giro del parche y precisión de los momentos de Hu (decisiones 2 y 3)
```

En Ladón, la matriz y la clasificación se lanzan desde la raíz del proyecto con `sbatch slurm/cpu_matriz.slurm`.

Las salidas se guardan en `resultados/`. Lo que depende de la versión va en
`resultados/cpu/` (y más adelante en `resultados/gpu/`).

## Estructura

```text
TFG_estructuras2D/
├── src/estructuras2d/
│   ├── __init__.py                 lista de módulos
│   ├── lectura.py                  lee los ficheros .nc y su información
│   ├── periodicidad.py             condiciones periódicas e imagen mínima (compartido CPU/GPU, xp)
│   ├── vecinos.py                  búsqueda de vecinas (por radio y por número fijo)
│   ├── parametros_orden.py         parámetros de orden psi_k y su resumen (compartido CPU/GPU, xp)
│   ├── momentos_hu.py              momentos de Hu de un parche por partícula (compartido CPU/GPU, xp)
│   ├── matriz.py                   matriz de características: una fila por frame
│   ├── distribucion_radial.py      g(r) y comprobación del radio de corte
│   ├── transformadores.py          transformadores de scikit-learn (psi y Hu)
│   ├── clasificacion.py            clasificadores, validación por series y métricas
│   └── redes.py                    redes perfectas para las pruebas
├── tests/
│   ├── conftest.py                 dónde están los datos
│   ├── test_lectura.py             lectura de los datos
│   ├── test_periodicidad.py        condiciones periódicas
│   ├── test_vecinos.py             búsqueda de vecinas
│   ├── test_parametros_orden.py    psi_k y valores de referencia
│   ├── test_momentos_hu.py         momentos de Hu
│   ├── test_matriz.py              matriz de características
│   ├── test_distribucion_radial.py g(r) y comparación de criterios
│   ├── test_transformadores.py     transformadores
│   └── test_clasificacion.py       validación por series y métricas
├── scripts/
│   ├── explorar_dataset.py         inventario del conjunto de datos
│   ├── dibujar_redes.py            figura de las redes de prueba
│   ├── psi_un_frame.py             psi_k por clase y tiempos de la búsqueda de vecinas
│   ├── generar_matriz.py           matriz de características, tiempos y parámetros
│   ├── g_r.py                      g(r) por clase y comparación de criterios
│   ├── ver_matriz.py               figuras de la matriz por clase
│   ├── comparar_caminos.py         transformadores frente a la matriz
│   ├── clasificar.py               clasificación y métricas
│   ├── analizar_fallos.py          análisis de los fallos y de los frames repetidos
│   ├── validar_vecinas.py          vecinas por clase con el radio de corte (decisión 1)
│   ├── validar_hu.py               giro del parche y precisión de Hu (decisiones 2 y 3)
│   └── comprobar_entorno_gpu.py    comprueba el entorno de GPU (CuPy, matmul y RawKernel)
├── slurm/
│   ├── cpu_matriz.slurm            matriz y clasificación en un nodo de CPU de Ladón
│   ├── comprobar_entorno_gpu.slurm comprobación del entorno en un nodo de GPU de Ladón
│   └── salidas/                    salidas de los trabajos (no se suben al repositorio)
├── docs/
│   ├── DECISIONES.md               decisiones de diseño y su justificación
│   └── ENTORNO_LADON.md            configuración del clúster Ladón
├── datos/                          ficheros .nc (no se suben al repositorio)
├── resultados/                     salidas generadas (no se suben al repositorio)
│   ├── analisis/                   g(r), figuras de análisis y tablas de las decisiones 1 a 3
│   └── cpu/                        lo que depende de la versión en CPU
├── pyproject.toml                  configuración del paquete y de pytest
├── requirements.txt                dependencias de la versión en CPU
└── requirements-gpu.txt            dependencias de la GPU (clúster)
```

## Estado

- [x] Lectura de los datos y condiciones periódicas
- [x] Búsqueda de vecinas en CPU (bucles, fuerza bruta, listas de celdas y árbol k-d)
- [x] Parámetros de orden en CPU
- [x] Momentos de Hu en CPU
- [x] Matriz de características en CPU
- [x] Validación del radio de corte con g(r) y comparación de criterios
- [x] Integración con scikit-learn
- [ ] Versión en GPU
