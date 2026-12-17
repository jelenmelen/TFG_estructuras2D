#!/bin/bash
#SBATCH --job-name=gpu_grandes
#SBATCH --partition=gpu_v4_short
#SBATCH --gres=gpu:nvidia_rtx_pro_4500_blackwell:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/salidas/gpu_grandes_%j.out
#SBATCH --error=slurm/salidas/gpu_grandes_%j.err

# matriz y tiempos por etapa de los sistemas grandes en GPU, float64 y float32:
#   sbatch slurm/gpu_grandes.slurm                             (bloque 2, unas 520 000 partículas)
#   sbatch --export=ALL,CONJUNTO=nvt slurm/gpu_grandes.slurm   (2,1 millones)
# El frame 0 se calcula, pero no entra en los tiempos (comparar_grandes.py)
# Se guarda en resultados/tiempos/grandes/<conjunto>/gpu/

source /usr/local/etc/modules.sh
module purge
module load CUDA/12.9.1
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
SALIDA=resultados/tiempos/grandes/$CONJUNTO/gpu
mkdir -p $SALIDA

# la CPU apenas trabaja, pero se fijan los hilos asignados, como en gpu_matriz.slurm
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK

nvidia-smi
# el nodo y su CPU. Solo vale el Gold 6548Y+: si Slurm da otro nodo, el trabajo se para
{ echo "Nodo: $SLURMD_NODENAME"; lscpu; } | tee $SALIDA/gpu_lscpu.txt
if ! grep -q "6548Y+" $SALIDA/gpu_lscpu.txt; then
    echo "Error: la CPU de este nodo no es un Xeon Gold 6548Y+" >&2
    exit 1
fi

python scripts/matriz/gpu_generar_matriz.py --tipo float64 --datos $DATOS --salida $SALIDA
python scripts/matriz/gpu_generar_matriz.py --tipo float32 --datos $DATOS --salida $SALIDA
