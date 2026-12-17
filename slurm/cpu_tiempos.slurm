#!/bin/bash
#SBATCH --job-name=cpu_tiempos
#SBATCH --partition=gpu_v4_short
# en los nodos de la Blackwell (ladon27-29, Xeon Gold 6548Y+), sin pedir GPU: la misma CPU que las medidas de GPU
#SBATCH --exclude=ladon25,ladon301,ladon[30502-30503]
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
# el nodo y su CPU. Solo vale el Gold 6548Y+: si Slurm da otro nodo, el trabajo se para
{ echo "Nodo: $SLURMD_NODENAME"; lscpu; } | tee $SALIDA/lscpu.txt
if ! grep -q "6548Y+" $SALIDA/lscpu.txt; then
    echo "Error: la CPU de este nodo no es un Xeon Gold 6548Y+" >&2
    exit 1
fi

# los mismos núcleos para BLAS y para cKDTree (nunca -1)
export OMP_NUM_THREADS=$N
export OPENBLAS_NUM_THREADS=$N
python scripts/matriz/generar_matriz.py --hilos $N --salida $SALIDA

# con varios hilos la matriz puede cambiar en el último decimal: se compara con tolerancia (solo avisa)
python scripts/tiempos/comprobar_matriz_hilos.py --matriz $SALIDA/matriz.csv
