#!/bin/bash
#SBATCH --job-name=cpu_tiempos
#SBATCH --partition=ladon_v4_short
# solo los Gold 5320 (ladon17-20, 52 CPU), para medir 1 y 16 núcleos en la misma CPU. No hay --constraint
# (los nodos no tienen features) y --nodelist pediría todos los nodos de la lista para el trabajo
#SBATCH --exclude=ladon[01-04],ladon[09-12]
#SBATCH --cpus-per-task=16
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/salidas/cpu_tiempos_%j.out
#SBATCH --error=slurm/salidas/cpu_tiempos_%j.err

# tiempos de la matriz en CPU con N núcleos (N = los que asigna Slurm). Se lanza dos veces:
#   sbatch --cpus-per-task=1 slurm/cpu_tiempos.slurm     (1 núcleo)
#   sbatch slurm/cpu_tiempos.slurm                       (16 núcleos, el límite del usuario)
# Se guarda en resultados/tiempos/cpu_hilos_N/ (no toca resultados/matriz/cpu/)

source /usr/local/etc/modules.sh
module purge
module load Miniconda3/25.7.0-2
eval "$(/usr/local/modules/x64_v4/software/Miniconda3/25.7.0-2/bin/conda shell.bash hook)"
conda activate tfg
set -e

cd ~/TFG_estructuras2D

N=$SLURM_CPUS_PER_TASK
SALIDA=resultados/tiempos/cpu_hilos_$N
mkdir -p $SALIDA
lscpu | tee $SALIDA/lscpu.txt

# los mismos núcleos para BLAS y para cKDTree (nunca -1)
export OMP_NUM_THREADS=$N
export OPENBLAS_NUM_THREADS=$N
python scripts/matriz/generar_matriz.py --hilos $N --salida $SALIDA

# con varios hilos la matriz puede cambiar en el último decimal: se compara con tolerancia (solo avisa)
python scripts/tiempos/comprobar_matriz_hilos.py --matriz $SALIDA/matriz.csv
