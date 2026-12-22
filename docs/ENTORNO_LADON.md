# Entorno de trabajo en el clúster Ladón

El usuario (`USUARIO`) y el servidor (`SERVIDOR`) los da el administrador del clúster.

Configuración del entorno en el HPC Ladón (IQF-CSIC) para la versión en GPU del TFG, según el manual de usuario
del clúster. Configurado y probado el 1 de diciembre de 2026.

## 1. Clúster

- **Acceso:** `ssh USUARIO@SERVIDOR`. No hay que equivocarse 3 veces con la contraseña, porque bloquean la IP 24 h.
- **Límites:** 16 CPU y 2 GPU a la vez. En los nodos de entrada, nada interactivo de más de 10 minutos.
- **Particiones (siempre v4):** `ladon_v4_short` para CPU y `gpu_v4_short` para GPU (3 días como máximo).
- **GPU de las medidas:** siempre la **RTX PRO 4500 Blackwell** (32 GB), la que tiene más unidades, para que los
  tiempos sean comparables: `#SBATCH --gres=gpu:nvidia_rtx_pro_4500_blackwell:1`.
- **CPU de los nodos v4:** `ladon_v4_short` tiene nodos con Intel Xeon Gold 5320 (2,20 GHz) y con Intel Xeon Silver
  4210R (2,40 GHz); los de `gpu_v4_short`, Intel Xeon Gold 6548Y+. Nodos de `ladon_v4_short`:
  ladon01-04 (40 CPU), ladon09-12 (20 CPU, Silver 4210R) y ladon17-20 (52 CPU, Gold 5320).
- **Nodos de las medidas de tiempo, en CPU y en GPU:** ladon27, 28 y 29 (`gpu_v4_short`), con 64 CPU (Xeon Gold 6548Y+)
  y 7 u 8 Blackwell cada uno (DECISIONES.md, apartado 6). Los trabajos solo de CPU entran en esa partición sin pedir GPU
  (sin `--gres`; comprobado el 17/12/2026 con el trabajo 109577). Se excluyen los demás nodos de la partición, que tienen
  otras GPU: `#SBATCH --exclude=ladon25,ladon301,ladon[30502-30503]`. No se usa `--nodelist` con
  varios nodos, porque los pide todos a la vez para el mismo trabajo. Con uno solo (por ejemplo, `--nodelist=ladon27`) sí
  sirve, y así se lanzó `gpu_escalabilidad` el 17/12/2026. Los slurm de CPU comprueban con `lscpu` que el modelo es el
  6548Y+ y, si no, paran con error. En las medidas del 17/12/2026, la CPU es siempre la de ladon28 y la GPU, la de ladon27.
- **Mantenimiento:** el del 14 de diciembre de 2026 ya pasó. Con él cambió el driver de la GPU (apartado 4).

## 2. Instalación (una sola vez)

En un nodo de cálculo (`srun -p ladon_v4_short -c 2 --mem=8G -t 01:00:00 --pty bash`):

```bash
module load Miniconda3/25.7.0-2
conda create -n tfg -c conda-forge --override-channels python=3.12 -y
eval "$(/usr/local/modules/x64_v4/software/Miniconda3/25.7.0-2/bin/conda shell.bash hook)"
conda activate tfg

cd ~
git clone https://github.com/jelenmelen/TFG_estructuras2D.git
cd TFG_estructuras2D
pip install -r requirements.txt
pip install -e .
pip install cupy-cuda12x
```

Datos copiados desde el portátil:
`scp -r datos/HSSS_2D USUARIO@SERVIDOR:~/TFG_estructuras2D/datos/`

El segundo conjunto, `datos/HSSS_2D_nuevo` (4,5 GB), está solo en Ladón.

Para actualizar el código: `git pull` en `~/TFG_estructuras2D`.

**Versiones:** Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, CuPy 14.2.0 (`cupy-cuda12x`),
con el módulo `CUDA/12.9.1`. La lista completa está en `requirements-ladon.txt` (salida de `pip freeze` del
16/12/2026, sin la línea del propio paquete y con `packaging` fijado a mano, porque `pip freeze` daba la ruta
local de conda-forge). Para reproducir el entorno: `pip install -r requirements-ladon.txt` y `pip install -e .`.

Comparación con el entorno `tfg` del portátil (`pip freeze`, 16/12/2026):

- Coinciden NumPy, SciPy, scikit-learn, scikit-image, matplotlib, netCDF4, cftime, pytest y el resto de
  librerías salvo las de abajo.
- Python: 3.12.14 en el portátil y 3.12.16 en Ladón (campo `python` de los JSON de parámetros de `resultados/`).
- Difieren solo dependencias indirectas o de instalación, que no intervienen en los cálculos:

| Paquete       | Portátil   | Ladón      |
| ------------- | ---------- | ---------- |
| certifi       | 2026.10.23 | 2026.11.20 |
| cloudpickle   | 3.1.2      | 3.1.3      |
| fonttools     | 4.68.0     | 4.69.1     |
| narwhals      | 2.29.0     | 2.30.0     |
| packaging     | 26.3       | 26.4       |
| setuptools    | 83.0.0     | 84.2.1     |
| wheel         | 0.47.0     | 0.48.0     |

- Solo en Ladón: `cupy-cuda12x` 14.2.0 y su dependencia `cuda-pathfinder` 1.9.1.

## 3. Trabajos de Slurm

Se lanzan desde la raíz del proyecto (`~/TFG_estructuras2D`). La salida de cada trabajo queda en
`slurm/salidas/<nombre>_N.out` (y los errores en `.err`), con N el número del trabajo.

| Script                        | Qué hace                                                                   | Partición        |
| ----------------------------- | -------------------------------------------------------------------------- | ---------------- |
| `cpu_matriz.slurm`            | Matriz de características y clasificación en CPU                           | `ladon_v4_short` |
| `comprobar_entorno_gpu.slurm` | Comprobación del entorno de GPU (CuPy, `matmul` y `RawKernel`)             | `gpu_v4_short`   |
| `tests_gpu.slurm`             | Tests de GPU: NumPy/CPU frente a CuPy, float64 y float32                   | `gpu_v4_short`   |
| `gpu_matriz.slurm`            | Matriz en GPU, float64 y float32                                           | `gpu_v4_short`   |
| `comparar_cpu_gpu.slurm`      | Matriz de CPU frente a las de GPU y clasificación (no usa la GPU)          | `ladon_v4_short` |
| `cpu_tiempos.slurm`           | Tiempos de la matriz en CPU con 1 o 16 núcleos y comprobación de la matriz | `gpu_v4_short`, sin GPU |
| `cpu_escalabilidad.slurm`     | Escalabilidad por mosaico en CPU con 1 o 16 núcleos                        | `gpu_v4_short`, sin GPU |
| `gpu_escalabilidad.slurm`     | Escalabilidad por mosaico en GPU, float64 y float32                        | `gpu_v4_short`   |
| `cpu_grandes.slurm`           | Sistemas grandes reales en CPU, de 1 a 16 núcleos                          | `gpu_v4_short`, sin GPU |
| `gpu_grandes.slurm`           | Sistemas grandes reales en GPU, float64 y float32                          | `gpu_v4_short`   |
| `gpu_energia.slurm`           | Potencia de la GPU en reposo y durante el cálculo (bloque 2 y conjunto original) | `gpu_v4_short` |
| `cpu_prediccion.slurm`        | Matriz de un bloque de `HSSS_2D_nuevo` en CPU y predicción                 | `ladon_v4_short` |
| `gpu_prediccion.slurm`        | La misma matriz en GPU, float64 y float32, y comparación con la de CPU     | `gpu_v4_short`   |

Los de GPU usan siempre la RTX PRO 4500 Blackwell y el módulo `CUDA/12.9.1`.

La cadena siguiente es la del 14 y el 15/12/2026 (histórica para los tiempos). Para medir tiempos vale la de «Medidas de tiempo
en los nodos de la Blackwell», más abajo.

Orden de lanzamiento de la parte de GPU. Con `--parsable`, `sbatch` escribe solo el número del trabajo, y se guarda
en una variable para encadenar los siguientes:

```bash
# 1. Tests de GPU
T=$(sbatch --parsable slurm/tests_gpu.slurm)
# 2. Matriz en GPU cuando pasen los tests, y comparación con la de CPU cuando termine la matriz
M=$(sbatch --parsable --dependency=afterok:$T slurm/gpu_matriz.slurm)
sbatch --dependency=afterok:$M slurm/comparar_cpu_gpu.slurm
# 3. Tiempos de la matriz en CPU, con 1 núcleo y con 16
sbatch --cpus-per-task=1 slurm/cpu_tiempos.slurm
sbatch slurm/cpu_tiempos.slurm
# 4. Escalabilidad en CPU, con 1 núcleo y con 16
sbatch --cpus-per-task=1 slurm/cpu_escalabilidad.slurm
sbatch slurm/cpu_escalabilidad.slurm
# 5. Escalabilidad en GPU, float64 y float32, cuando pasen los tests
sbatch --dependency=afterok:$T slurm/gpu_escalabilidad.slurm
# 6. Cuando terminen los pasos 2 a 5: tablas y figuras (segundos, en el nodo de entrada, con conda cargado)
python scripts/tiempos/comparar_tiempos.py
python scripts/tiempos/comparar_escalabilidad.py
```

- `--dependency=afterok:$T`: el trabajo espera en la cola hasta que el trabajo T termine sin error; si T falla, no
  se ejecuta (lo mismo con M). `tests_gpu.slurm` termina con error si CuPy no ve ninguna GPU (desde el 16/12/2026):
  sin GPU los tests se saltarían y la cadena seguiría (DECISIONES.md, apartado 4). Las variables solo duran la
  sesión: si se sale de Ladón, se usan los números a mano (`squeue -u USUARIO`). `comparar_cpu_gpu.slurm`
  necesita además la matriz y las predicciones de `cpu_matriz.slurm`.
- `--cpus-per-task=1`: pide 1 núcleo en lugar de los 16 que piden por defecto `cpu_tiempos.slurm` y
  `cpu_escalabilidad.slurm`. Usan los núcleos que asigna Slurm, y ese número va en el nombre de la salida
  (`resultados/tiempos/cpu_hilos_1/`, `escalabilidad_SIGMA_cpu_hilos_1.csv`). Con el límite de 16 CPU, los
  trabajos que no caben esperan en la cola.
- FLUIDO (opcional, por defecto SIGMA): `sbatch --export=ALL,CLASE=FLUIDO slurm/cpu_escalabilidad.slurm` (igual con
  `--cpus-per-task=1` y con `gpu_escalabilidad.slurm`), y después
  `python scripts/tiempos/comparar_escalabilidad.py --clase FLUIDO`.
- Antes de ejecutar `python` en el nodo de entrada (paso 6) hay que cargar conda; si no, falla:

  ```bash
  source /usr/local/etc/modules.sh
  module load Miniconda3/25.7.0-2
  eval "$(/usr/local/modules/x64_v4/software/Miniconda3/25.7.0-2/bin/conda shell.bash hook)"
  conda activate tfg
  ```

Predicción de `HSSS_2D_nuevo`, un bloque cada vez (hace falta `resultados/matriz/cpu/matriz.csv`, de
`cpu_matriz.slurm`):

```bash
# bloque 1 (por defecto): matriz en CPU y predicción; cuando termine, matriz en GPU y comparación
P=$(sbatch --parsable slurm/cpu_prediccion.slurm)
sbatch --dependency=afterok:$P slurm/gpu_prediccion.slurm
# bloque 3
P=$(sbatch --parsable --export=ALL,BLOQUE=bloque3_fusion slurm/cpu_prediccion.slurm)
sbatch --dependency=afterok:$P --export=ALL,BLOQUE=bloque3_fusion slurm/gpu_prediccion.slurm
```

Tiempo estimado, sin la cola: menos de 10 minutos por trabajo (el bloque 1 tiene 1408 frames y el 3, 737). Salidas:
`resultados/matriz/nuevo/<bloque>/` (`cpu/`, `gpu/` y `analisis/`) y `resultados/clasificacion/prediccion/<bloque>/`.

Medidas de tiempo en los nodos de la Blackwell (Xeon Gold 6548Y+) y sistemas grandes reales (bloque 2, unas 520 000
partículas, y `nvt`, 2,1 millones). Los trabajos van encadenados, para que no compitan entre ellos en el mismo nodo:

```bash
# 0. Una sola vez: las medidas de los Gold 5320 pasan a otra carpeta
test ! -e resultados/tiempos_gold5320 && mv resultados/tiempos resultados/tiempos_gold5320
mkdir -p resultados/tiempos/escalabilidad
# 1. GPU: primero los 2,1 millones, que es lo que más memoria necesita
J=$(sbatch --parsable --export=ALL,CONJUNTO=nvt slurm/gpu_grandes.slurm)
J=$(sbatch --parsable --dependency=afterany:$J slurm/gpu_grandes.slurm)
J=$(sbatch --parsable --dependency=afterany:$J --export=ALL,SALIDA=resultados/tiempos/gpu_matriz slurm/gpu_matriz.slurm)
for C in SIGMA FLUIDO; do   # en ladon27, como los anteriores; %N pone el nodo en el nombre de la salida
    J=$(sbatch --parsable --dependency=afterany:$J --nodelist=ladon27 --export=ALL,CLASE=$C \
        -o slurm/salidas/gpu_escalabilidad_%j_%N.out -e slurm/salidas/gpu_escalabilidad_%j_%N.err slurm/gpu_escalabilidad.slurm)
done
# 2. CPU con 1 núcleo y con 16: matriz, escalabilidad de SIGMA y FLUIDO, nvt y bloque 2
for N in 1 16; do
    J=$(sbatch --parsable --dependency=afterany:$J --cpus-per-task=$N slurm/cpu_tiempos.slurm)
    J=$(sbatch --parsable --dependency=afterany:$J --cpus-per-task=$N slurm/cpu_escalabilidad.slurm)
    J=$(sbatch --parsable --dependency=afterany:$J --cpus-per-task=$N --export=ALL,CLASE=FLUIDO slurm/cpu_escalabilidad.slurm)
    J=$(sbatch --parsable --dependency=afterany:$J --cpus-per-task=$N --export=ALL,CONJUNTO=nvt slurm/cpu_grandes.slurm)
    J=$(sbatch --parsable --dependency=afterany:$J --cpus-per-task=$N slurm/cpu_grandes.slurm)
done
# 3. Cuando terminen (todos COMPLETED en sacct), en el nodo de entrada y con conda cargado:
python scripts/tiempos/comparar_tiempos.py --gpu-float64 resultados/tiempos/gpu_matriz/gpu_matriz_tiempos_float64.csv \
    --gpu-float32 resultados/tiempos/gpu_matriz/gpu_matriz_tiempos_float32.csv
python scripts/tiempos/comparar_escalabilidad.py
python scripts/tiempos/comparar_escalabilidad.py --clase FLUIDO
python scripts/tiempos/comparar_grandes.py
for C in bloque2_grande nvt; do
    python scripts/matriz/comparar_cpu_gpu.py --sin-clasificacion --carpeta-gpu resultados/tiempos/grandes/$C/gpu \
        --matriz-cpu resultados/tiempos/grandes/$C/cpu_hilos_1/matriz.csv --salida resultados/tiempos/grandes/$C/analisis
done
```

Se lanzaron el 17/12/2026 (apartado 4). `gpu_escalabilidad.slurm` se lanzó al final, y no en este orden. Lo que más tarda es el
bloque 2 en CPU: 3544 s de cálculo con 1 núcleo y 3184 s con 16, sin la lectura
(`resultados/ladon/tiempos/grandes/bloque2_grande/cpu_hilos_1/matriz_resumen.txt` y `cpu_hilos_16/matriz_resumen.txt`). Los de
`gpu_escalabilidad` duraron 17 y 16 s (`resultados/ladon/salidas/sacct_gpu_escalabilidad.txt`).

Escalado fuerte de la CPU y energía de la GPU (DECISIONES.md, apartado 13). Los de CPU van encadenados, para que no compitan
entre ellos, y en ladon28, donde se midieron 1 y 16 núcleos; el de GPU va en ladon27, como las demás medidas de GPU:

```bash
# 1. CPU: bloque 2 con 2, 4 y 8 núcleos (las de 1 y 16 ya están)
J=$(sbatch --parsable --nodelist=ladon28 --cpus-per-task=2 slurm/cpu_grandes.slurm)
J=$(sbatch --parsable --nodelist=ladon28 --cpus-per-task=4 --dependency=afterany:$J slurm/cpu_grandes.slurm)
J=$(sbatch --parsable --nodelist=ladon28 --cpus-per-task=8 --dependency=afterany:$J slurm/cpu_grandes.slurm)
# 2. GPU: en otro nodo, así que no hace falta que espere a los de CPU
sbatch --nodelist=ladon27 slurm/gpu_energia.slurm
# 3. Cuando terminen (todos COMPLETED en sacct), en el nodo de entrada y con conda cargado (segundos):
python scripts/tiempos/comparar_hilos.py
python scripts/tiempos/energia.py      # sin --sacct, solo la GPU (con el método antiguo de la CPU se hizo así el 20/12/2026)
```

Energía de la CPU con los núcleos ocupados de media (22/12/2026, carta del 21/12/2026; DECISIONES.md, apartado 13). Se guarda la
salida de sacct de los trabajos de CPU que midieron los tiempos (solo las columnas de abajo, sin el usuario) en
`resultados/ladon/salidas/sacct_cpu_energia.txt` y se calcula en el portátil, en `resultados/figuras_ladon/tiempos/energia/`:

```bash
sacct -X -j 109586,109591,109590,109595,109820,109821,109822 -o JobID,JobName%20,Elapsed,TotalCPU,AllocCPUS,NodeList   # %20: sin JobName cortado
L=resultados/ladon; F=resultados/figuras_ladon
python scripts/tiempos/energia.py --carpeta $L/tiempos/energia --tiempos $L/tiempos \
    --sacct $L/salidas/sacct_cpu_energia.txt --salida $F/tiempos/energia
```

Tiempo estimado, sin la cola: unos 55 minutos cada uno de los de CPU (calculado con los totales de 1 y 16 núcleos) y entre 5 y 7
el de GPU. Salidas: `resultados/tiempos/grandes/bloque2_grande/` (`cpu_hilos_N/` y `hilos/`) y `resultados/tiempos/energia/`.

Figuras de la predicción de los bloques 1 y 3 con el redondeo corregido (17/12/2026). Solo se repite `predecir.py` con las
matrices que ya hay en `resultados/matriz/nuevo/<bloque>/cpu/`; no se usa `cpu_prediccion.slurm`, porque las recalcularía
y la comparación CPU–GPU documentada es con esas matrices. Cada bloque va en el modelo de CPU en el que se predijo (el 1,
Silver 4210R; el 3, Gold 5320), para que las predicciones puedan salir idénticas. Con conda cargado y `tfg` activo:

```bash
test ! -e resultados/clasificacion/prediccion_antes && cp -rp resultados/clasificacion/prediccion resultados/clasificacion/prediccion_antes
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sbatch -p ladon_v4_short -c 4 --mem=8G -t 00:20:00 --exclude=ladon[01-04],ladon[17-20] -o slurm/salidas/predecir_%j.out \
    --wrap "python scripts/clasificacion/predecir.py --bloque bloque1_prueba"
sbatch -p ladon_v4_short -c 4 --mem=8G -t 00:20:00 --exclude=ladon[01-04],ladon[09-12] -o slurm/salidas/predecir_%j.out \
    --wrap "python scripts/clasificacion/predecir.py --bloque bloque3_fusion"
unset OMP_NUM_THREADS OPENBLAS_NUM_THREADS
# cuando terminen: las predicciones tienen que ser idénticas (solo cambia el título de la figura)
for B in bloque1_prueba bloque3_fusion; do
    cmp resultados/clasificacion/prediccion{_antes,}/$B/prediccion_predicciones.csv && echo "$B: idénticas"
done
```

Para vigilar los trabajos:

```bash
squeue -u USUARIO                          # cola: PD espera, R se ejecuta
tail -f slurm/salidas/gpu_matriz_N.out     # salida de un trabajo mientras se ejecuta (Ctrl+C para salir)
scancel N                                  # cancelar el trabajo N
```

## 4. Pruebas realizadas

| Prueba                                                               | Dónde                                        | Resultado                                   |
| -------------------------------------------------------------------- | -------------------------------------------- | ------------------------------------------- |
| `pytest` del proyecto (01/12/2026)                                   | `ladon_v4_short`, 4 núcleos (modelo no comprobado) | **116 pruebas pasan** en 16,9 s             |
| `pytest` del proyecto, ejecutado por el cotutor (04/12/2026)         | Con los datos reales                         | **Las 117 pruebas actuales pasan**          |
| Prueba mínima de GPU pedida por el cotutor (01/12/2026)              | `gpu_v4_short`, RTX PRO 4500 Blackwell       | **Todo correcto**                           |
| Matriz y clasificación en CPU (01/12/2026), `slurm/cpu_matriz.slurm` | `ladon_v4_short`, 4 CPU (modelo no comprobado)     | **Igual que en el portátil** salvo redondeo |
| Tests de GPU (14/12/2026), `slurm/tests_gpu.slurm`                   | `gpu_v4_short`, RTX PRO 4500 Blackwell       | **73 de 74** (falla el resumen de Hu del fluido; DECISIONES.md, apartado 4) |
| Trabajos de CPU (14/12/2026): `cpu_matriz` (108653), `cpu_tiempos` con 1 y 16 núcleos (108657 y 108658) y `cpu_escalabilidad` con 1 y 16 (108659 y 108660) | `ladon_v4_short`: Silver 4210R con 1 núcleo y en `cpu_matriz` (108653 y 108657 en ladon11, 108659 en ladon12), Gold 5320 con 16 (ladon17) | **COMPLETED** (1 núcleo repetido el 15/12, más abajo) |
| Tests de GPU (15/12/2026), con la corrección (108858)                | `gpu_v4_short` (ladon28), RTX PRO 4500 Blackwell | **74 de 74**                            |
| Trabajos de GPU (15/12/2026): `gpu_matriz` (108859), `comparar_cpu_gpu` (108860) y `gpu_escalabilidad` de SIGMA (108861) y de FLUIDO (108872) | `gpu_v4_short` (Xeon Gold 6548Y+): 108859 en ladon28, 108861 en ladon27 y 108872 en ladon29; 108860 en `ladon_v4_short` (ladon17) | **COMPLETED** (resultados en DECISIONES.md, apartado 4) |
| Trabajos de CPU (15/12/2026, tarde), con el nodo fijado: `cpu_tiempos` con 1 núcleo (108879), `cpu_escalabilidad` de SIGMA con 1 (108880) y de FLUIDO con 1 y 16 (108881 y 108882) | `ladon_v4_short`, Gold 5320: 108880 en ladon19, los demás en ladon17 | **COMPLETED**; después, `comparar_tiempos.py` y `comparar_escalabilidad.py` (SIGMA y `--clase FLUIDO`) en el nodo de entrada |
| Trabajos de GPU (17/12/2026): `gpu_grandes` de `nvt` (109583) y del bloque 2 (109584), `gpu_matriz` (109585) y `gpu_escalabilidad` de SIGMA (109623) y de FLUIDO (109624) | `gpu_v4_short`, RTX PRO 4500 Blackwell, todos en ladon27 (Xeon Gold 6548Y+) | **COMPLETED** (resultados en DECISIONES.md, apartados 4 y 11) |
| Trabajos de CPU (17/12/2026), con 1 y 16 núcleos: `cpu_tiempos` (109586 y 109591), `cpu_escalabilidad` de SIGMA (109587 y 109592) y de FLUIDO (109588 y 109593), y `cpu_grandes` de `nvt` (109589 y 109594) y del bloque 2 (109590 y 109595) | `gpu_v4_short` sin GPU, todos en ladon28 (Xeon Gold 6548Y+) | **COMPLETED**; las matrices con 1 y 16 núcleos son idénticas a la de referencia (`resultados/ladon/tiempos/cpu_hilos_<N>/comprobar_matriz.txt`) |
| `pytest` sin GPU (17/12/2026)                                        | Portátil (los 4 ficheros de GPU se saltan)   | **252 pruebas pasan**                       |

Los tiempos de los trabajos de CPU del 14 y el 15/12/2026 (Gold 5320 y Silver 4210R) quedan solo como referencia histórica: CPU y
GPU se comparan con los del 17/12/2026, medidos en nodos iguales (DECISIONES.md, apartado 6). El nodo de cada medida está en su
`lscpu.txt` y en `resultados/ladon/salidas/`. En los trabajos 109623 y 109624 (`gpu_escalabilidad`) está solo en el nombre de la
salida y en `sacct_gpu_escalabilidad.txt`; desde ahora lo escribe el propio slurm, en `gpu_lscpu_<clase>.txt`.

En las filas del 01/12/2026 se había puesto el Xeon Gold 5320 tomándolo del manual, no de lscpu. Como
`ladon_v4_short` tiene dos modelos (apartado 1), no se sabe en cuál corrieron.

Detalle de la prueba de GPU (`scripts/entorno/comprobar_entorno_gpu.py`, lanzado con
`slurm/comprobar_entorno_gpu.slurm`):

| Comprobación                       | Resultado                                            |
| ---------------------------------- | ---------------------------------------------------- |
| `nvidia-smi`                       | RTX PRO 4500 Blackwell, driver 580.95.05 (CUDA 13.0) |
| `nvidia-smi`, desde el 15/12/2026  | Driver 620.70.10 (CUDA 13.5), tras el mantenimiento   |
| GPU vista por CuPy                 | Capacidad de cómputo 12.0 (Blackwell, sm_120)        |
| CUDA runtime de CuPy               | 12.9                                                 |
| `cp.matmul` (1000 x 1000, float64) | Correcto                                             |
| `cp.RawKernel` (suma de vectores)  | Compila y da el resultado correcto                   |

**Conclusión:** CuPy funciona en la Blackwell, incluida la compilación de kernels propios, que era el riesgo
señalado por el cotutor.

Detalle de la comprobación de la CPU (con 22 series, antes de agrupar HEX-p40 con HEX-p60):

- Las predicciones de la clasificación son idénticas byte a byte a las del portátil.
- La matriz es igual salvo redondeo. En psi_k, hasta ~1e-15 relativo en medias y desviaciones y 3e-16 absoluto en
  los globales. En Hu 1-4, hasta ~6e-13, y en Hu 5-7, hasta 1,6e-8 relativo, por la cancelación en esos momentos.
- Se atribuye a que NumPy y OpenBLAS usan rutinas distintas según la CPU y a las sumas en 4 hilos.

## 5. Traer los resultados al portátil

Desde la raíz del proyecto en el portátil, fuera de Ladón:

```bash
mkdir -p resultados/ladon/salidas
scp -r 'USUARIO@SERVIDOR:~/TFG_estructuras2D/resultados/*' resultados/ladon/
scp 'USUARIO@SERVIDOR:~/TFG_estructuras2D/slurm/salidas/*' resultados/ladon/salidas/
```

- Las comillas y el `/*` copian el contenido de cada carpeta, con la misma estructura que en Ladón.
- Ningún script de figuras o comparación escribe en `resultados/ladon/` (da error): lo que se trae no se sobrescribe al ejecutar
  algo en el portátil.
- `resultados/ladon/tiempos_gold5320/` es el histórico de los Gold 5320 (en el portátil, renombrada el 17/12/2026).
- `resultados/` no se sube al repositorio.

Figuras de la memoria con los resultados de Ladón: se redibujan en el portátil, sin recalcular, en `resultados/figuras_ladon/`, con
las mismas subcarpetas (DECISIONES.md, apartado 12):

```bash
L=resultados/ladon; F=resultados/figuras_ladon
python scripts/tiempos/comparar_tiempos.py --solo-figuras --salida $F/tiempos \
    --cpu-1 $L/tiempos/cpu_hilos_1/matriz_tiempos.csv --cpu-16 $L/tiempos/cpu_hilos_16/matriz_tiempos.csv \
    --gpu-float64 $L/tiempos/gpu_matriz/gpu_matriz_tiempos_float64.csv \
    --gpu-float32 $L/tiempos/gpu_matriz/gpu_matriz_tiempos_float32.csv
for C in SIGMA FLUIDO; do
    python scripts/tiempos/comparar_escalabilidad.py --solo-figuras --clase $C \
        --carpeta $L/tiempos/escalabilidad --salida $F/tiempos/escalabilidad
done
python scripts/tiempos/comparar_grandes.py --solo-figuras --carpeta $L/tiempos/grandes \
    --mosaico $L/tiempos/escalabilidad --salida $F/tiempos/grandes
python scripts/tiempos/comparar_hilos.py --solo-figuras --carpeta $L/tiempos/grandes/bloque2_grande \
    --salida $F/tiempos/grandes/bloque2_grande/hilos
python scripts/tiempos/energia.py --solo-figuras --carpeta $L/tiempos/energia --tiempos $L/tiempos \
    --sacct $L/salidas/sacct_cpu_energia.txt --salida $F/tiempos/energia
python scripts/matriz/comparar_cpu_gpu.py --solo-figuras --matriz-cpu $L/matriz/cpu/matriz.csv \
    --carpeta-gpu $L/matriz/gpu --salida $F/matriz/analisis
for B in bloque1_prueba bloque3_fusion; do
    python scripts/matriz/comparar_cpu_gpu.py --solo-figuras --matriz-cpu $L/matriz/nuevo/$B/cpu/matriz.csv \
        --carpeta-gpu $L/matriz/nuevo/$B/gpu --salida $F/matriz/nuevo/$B/analisis
    python scripts/clasificacion/predecir.py --solo-figuras --bloque $B --matriz $L/matriz/nuevo/$B/cpu/matriz.csv \
        --carpeta $L/clasificacion/prediccion/$B --salida $F/clasificacion/prediccion/$B
done
for C in bloque2_grande nvt; do
    python scripts/matriz/comparar_cpu_gpu.py --solo-figuras --matriz-cpu $L/tiempos/grandes/$C/cpu_hilos_1/matriz.csv \
        --carpeta-gpu $L/tiempos/grandes/$C/gpu --salida $F/tiempos/grandes/$C/analisis
done
```
