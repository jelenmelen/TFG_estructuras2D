# Reconocimiento y clasificación de estructuras bidimensionales

Trabajo Fin de Grado (ETSIINF, UPM). A partir de simulaciones 2D de partículas
core-corona se calculan descriptores de cada configuración (parámetros de orden
y, más adelante, momentos de Hu) y se clasifica su estructura: fluido, cuadrada
(SQ), H, sigma o hexagonal (HEX).

## Instalación

Con conda, desde la carpeta raíz:

```bash
conda create -n tfg python=3.12
conda activate tfg
pip install -r requirements.txt
pip install -e .
```

La versión en GPU usará CuPy (`requirements-gpu.txt`, CUDA 12.x). Solo hace falta
en el clúster o en un ordenador con GPU NVIDIA.

## Datos

Los ficheros `.nc` no están en el repositorio. Hay que copiarlos en
`datos/HSSS_2D/`, con las carpetas `FLuid`, `H`, `HEX`, `SQ` y `Sigma`.

## Uso

```bash
pytest                               # pruebas (las que usan los datos se saltan si no están)
python scripts/explorar_dataset.py   # inventario del conjunto de datos
python scripts/dibujar_redes.py      # figura de las redes de prueba
python scripts/psi_un_frame.py       # psi_k por clase y tiempos de la búsqueda de vecinas
```

Las salidas se guardan en `resultados/`. Lo que depende de la versión va en
`resultados/cpu/` (y más adelante en `resultados/gpu/`).

## Estructura

- `src/estructuras2d/`: lectura, condiciones periódicas, vecinos, parámetros de orden y redes de prueba
- `tests/`: pruebas
- `scripts/`: programas que generan los resultados
- `docs/DECISIONES.md`: decisiones de diseño y su justificación

## Estado

- [x] Lectura de los datos y condiciones periódicas
- [x] Búsqueda de vecinas en CPU (bucles, fuerza bruta, listas de celdas y árbol k-d)
- [x] Parámetros de orden en CPU
- [ ] Momentos de Hu
- [ ] Matriz de características
- [ ] Integración con scikit-learn
- [ ] Versión en GPU
