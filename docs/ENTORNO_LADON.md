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
- **CPU de los nodos v4:** Intel Xeon Gold 5320 a 2,20 GHz.
- **Mantenimiento:** 14 de diciembre de 2026, 48 h sin servicio.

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

Para actualizar el código: `git pull` en `~/TFG_estructuras2D`.

**Versiones:** Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, CuPy 14.2.0 (`cupy-cuda12x`),
con el módulo `CUDA/12.9.1`. Son las mismas que en el portátil.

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
| `cpu_tiempos.slurm`           | Tiempos de la matriz en CPU con 1 o 16 núcleos y comprobación de la matriz | `ladon_v4_short` |
| `cpu_escalabilidad.slurm`     | Escalabilidad por mosaico en CPU con 1 o 16 núcleos                        | `ladon_v4_short` |
| `gpu_escalabilidad.slurm`     | Escalabilidad por mosaico en GPU, float64 y float32                        | `gpu_v4_short`   |

Los de GPU usan siempre la RTX PRO 4500 Blackwell y el módulo `CUDA/12.9.1`.

Orden de lanzamiento de la parte de GPU (`sbatch` responde `Submitted batch job N`):

```bash
# 1. Tests de GPU
sbatch slurm/tests_gpu.slurm
# 2. Matriz en GPU, cuando pasen los tests (N = número del paso 1), y comparación con la de CPU,
#    cuando termine la matriz (M = número de gpu_matriz)
sbatch --dependency=afterok:N slurm/gpu_matriz.slurm
sbatch --dependency=afterok:M slurm/comparar_cpu_gpu.slurm
# 3. Tiempos de la matriz en CPU, con 1 núcleo y con 16
sbatch --cpus-per-task=1 slurm/cpu_tiempos.slurm
sbatch slurm/cpu_tiempos.slurm
# 4. Escalabilidad en CPU, con 1 núcleo y con 16
sbatch --cpus-per-task=1 slurm/cpu_escalabilidad.slurm
sbatch slurm/cpu_escalabilidad.slurm
# 5. Escalabilidad en GPU, float64 y float32
sbatch slurm/gpu_escalabilidad.slurm
# 6. Cuando terminen los pasos 2 a 5: tablas y figuras (segundos, en el nodo de entrada)
python scripts/tiempos/comparar_tiempos.py
python scripts/tiempos/comparar_escalabilidad.py
```

- `--dependency=afterok:N`: el trabajo espera en la cola hasta que el trabajo N termine sin error; si N falla, no
  se ejecuta (lo mismo con M). `comparar_cpu_gpu.slurm` necesita además la matriz y las predicciones de `cpu_matriz.slurm`.
- `--cpus-per-task=1`: pide 1 núcleo en lugar de los 16 que piden por defecto `cpu_tiempos.slurm` y
  `cpu_escalabilidad.slurm`. Usan los núcleos que asigna Slurm, y ese número va en el nombre de la salida
  (`resultados/tiempos/cpu_hilos_1/`, `escalabilidad_SIGMA_cpu_hilos_1.csv`). Con el límite de 16 CPU, los
  trabajos que no caben esperan en la cola.
- FLUIDO (opcional, por defecto SIGMA): `sbatch --export=ALL,CLASE=FLUIDO slurm/cpu_escalabilidad.slurm` (igual con
  `--cpus-per-task=1` y con `gpu_escalabilidad.slurm`), y después
  `python scripts/tiempos/comparar_escalabilidad.py --clase FLUIDO`.

Para vigilar los trabajos:

```bash
squeue -u USUARIO                          # cola: PD espera, R se ejecuta
tail -f slurm/salidas/gpu_matriz_N.out     # salida de un trabajo mientras se ejecuta (Ctrl+C para salir)
scancel N                                  # cancelar el trabajo N
```

## 4. Pruebas realizadas

| Prueba                                                               | Dónde                                        | Resultado                                   |
| -------------------------------------------------------------------- | -------------------------------------------- | ------------------------------------------- |
| `pytest` del proyecto (01/12/2026)                                   | `ladon_v4_short` (Xeon Gold 5320, 4 núcleos) | **116 pruebas pasan** en 16,9 s             |
| `pytest` del proyecto, ejecutado por el cotutor (04/12/2026)         | Con los datos reales                         | **Las 117 pruebas actuales pasan**          |
| Prueba mínima de GPU pedida por el cotutor (01/12/2026)              | `gpu_v4_short`, RTX PRO 4500 Blackwell       | **Todo correcto**                           |
| Matriz y clasificación en CPU (01/12/2026), `slurm/cpu_matriz.slurm` | `ladon_v4_short` (Xeon Gold 5320, 4 CPU)     | **Igual que en el portátil** salvo redondeo |

Detalle de la prueba de GPU (`scripts/entorno/comprobar_entorno_gpu.py`, lanzado con
`slurm/comprobar_entorno_gpu.slurm`):

| Comprobación                       | Resultado                                            |
| ---------------------------------- | ---------------------------------------------------- |
| `nvidia-smi`                       | RTX PRO 4500 Blackwell, driver 580.95.05 (CUDA 13.0) |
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
