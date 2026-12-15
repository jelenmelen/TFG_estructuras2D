#!/bin/bash
#SBATCH --job-name=cpu_escalabilidad
#SBATCH --partition=ladon_v4_short
# solo los Gold 5320 (ladon17-20, 52 CPU), para medir 1 y 16 núcleos en la misma CPU. No hay --constraint
# (los nodos no tienen features) y --nodelist pediría todos los nodos de la lista para el trabajo
#SBATCH --exclude=ladon[01-04],ladon[09-12]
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
lscpu | tee $SALIDA/lscpu_cpu_hilos_$N.txt

# los mismos núcleos para BLAS y para cKDTree (nunca -1)
export OMP_NUM_THREADS=$N
export OPENBLAS_NUM_THREADS=$N
python scripts/tiempos/escalabilidad.py --hilos $N --clase $CLASE
