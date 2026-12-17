#!/bin/bash
#SBATCH --job-name=cpu_grandes
#SBATCH --partition=gpu_v4_short
# en los nodos de la Blackwell (ladon27-29, Xeon Gold 6548Y+), sin pedir GPU: la misma CPU que las medidas de GPU
#SBATCH --exclude=ladon25,ladon301,ladon[30502-30503]
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/salidas/cpu_grandes_%j.out
#SBATCH --error=slurm/salidas/cpu_grandes_%j.err

# matriz y tiempos por etapa de los sistemas grandes en CPU con N núcleos (N = los que asigna Slurm):
#   sbatch --cpus-per-task=1 slurm/cpu_grandes.slurm                          (bloque 2, unas 520 000 partículas)
#   sbatch slurm/cpu_grandes.slurm                                            (lo mismo con 16 núcleos)
#   sbatch --export=ALL,CONJUNTO=nvt [--cpus-per-task=1] slurm/cpu_grandes.slurm    (2,1 millones)
# El frame 0 se calcula, pero no entra en los tiempos (comparar_grandes.py)
# Se guarda en resultados/tiempos/grandes/<conjunto>/cpu_hilos_N/

source /usr/local/etc/modules.sh
module purge
module load Miniconda3/25.7.0-2
eval "$(/usr/local/modules/x64_v4/software/Miniconda3/25.7.0-2/bin/conda shell.bash hook)"
conda activate tfg
set -e

cd ~/TFG_estructuras2D

CONJUNTO=${CONJUNTO:-bloque2_grande}
case $CONJUNTO in
    bloque2_grande) DATOS=datos/HSSS_2D_nuevo/bloque2_grande ;;
    nvt) DATOS=datos/HSSS_2D_nuevo/complementos/validacion_protocolo/nvt ;;
    *) echo "Error: CONJUNTO debe ser bloque2_grande o nvt" >&2; exit 1 ;;
esac

N=$SLURM_CPUS_PER_TASK
SALIDA=resultados/tiempos/grandes/$CONJUNTO/cpu_hilos_$N
mkdir -p $SALIDA
# el nodo y su CPU. Solo vale el Gold 6548Y+: si Slurm da otro nodo, el trabajo se para
{ echo "Nodo: $SLURMD_NODENAME"; lscpu; } | tee $SALIDA/lscpu.txt
if ! grep -q "6548Y+" $SALIDA/lscpu.txt; then
    echo "Error: la CPU de este nodo no es un Xeon Gold 6548Y+" >&2
    exit 1
fi

# los mismos núcleos para BLAS y para cKDTree (nunca -1); el lote de Hu, el mismo que en GPU
export OMP_NUM_THREADS=$N
export OPENBLAS_NUM_THREADS=$N
python scripts/matriz/generar_matriz.py --hilos $N --lote 65536 --datos $DATOS --salida $SALIDA
