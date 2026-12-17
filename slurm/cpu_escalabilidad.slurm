#!/bin/bash
#SBATCH --job-name=cpu_escalabilidad
#SBATCH --partition=gpu_v4_short
# en los nodos de la Blackwell (ladon27-29, Xeon Gold 6548Y+), sin pedir GPU: la misma CPU que las medidas de GPU
#SBATCH --exclude=ladon25,ladon301,ladon[30502-30503]
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=slurm/salidas/cpu_escalabilidad_%j.out
#SBATCH --error=slurm/salidas/cpu_escalabilidad_%j.err

# escalabilidad por mosaico en CPU con N núcleos (N = los que asigna Slurm). Se lanza dos veces:
#   sbatch --cpus-per-task=1 slurm/cpu_escalabilidad.slurm     (1 núcleo)
#   sbatch slurm/cpu_escalabilidad.slurm                       (16 núcleos, el límite del usuario)
# Con FLUIDO (opcional): sbatch --export=ALL,CLASE=FLUIDO ... (por defecto, SIGMA)
# Memoria: con m = 32 (2,1M partículas) se esperan unos 10 GB (medido en local hasta m = 16 y extrapolado)
# Se guarda en resultados/tiempos/escalabilidad/

source /usr/local/etc/modules.sh
module purge
module load Miniconda3/25.7.0-2
eval "$(/usr/local/modules/x64_v4/software/Miniconda3/25.7.0-2/bin/conda shell.bash hook)"
conda activate tfg
set -e

cd ~/TFG_estructuras2D

N=$SLURM_CPUS_PER_TASK
CLASE=${CLASE:-SIGMA}
SALIDA=resultados/tiempos/escalabilidad
mkdir -p $SALIDA
LSCPU=$SALIDA/lscpu_${CLASE}_cpu_hilos_$N.txt
# el nodo y su CPU. Solo vale el Gold 6548Y+: si Slurm da otro nodo, el trabajo se para
{ echo "Nodo: $SLURMD_NODENAME"; lscpu; } | tee $LSCPU
if ! grep -q "6548Y+" $LSCPU; then
    echo "Error: la CPU de este nodo no es un Xeon Gold 6548Y+" >&2
    exit 1
fi

# los mismos núcleos para BLAS y para cKDTree (nunca -1)
export OMP_NUM_THREADS=$N
export OPENBLAS_NUM_THREADS=$N
python scripts/tiempos/escalabilidad.py --hilos $N --clase $CLASE
