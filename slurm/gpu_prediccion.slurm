#!/bin/bash
#SBATCH --job-name=gpu_prediccion
#SBATCH --partition=gpu_v4_short
#SBATCH --gres=gpu:nvidia_rtx_pro_4500_blackwell:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/salidas/gpu_prediccion_%j.out
#SBATCH --error=slurm/salidas/gpu_prediccion_%j.err

# matriz de un bloque de HSSS_2D_nuevo en GPU (float64 y float32) y comparación con la de CPU. La predicción se hace
# con la matriz de CPU: esta solo comprueba que coinciden con datos nuevos. Necesita antes, del mismo bloque,
# cpu_prediccion.slurm (N es el número de ese trabajo):
#   sbatch --dependency=afterok:N slurm/gpu_prediccion.slurm                                  (bloque1_prueba)
#   sbatch --dependency=afterok:N --export=ALL,BLOQUE=bloque3_fusion slurm/gpu_prediccion.slurm

source /usr/local/etc/modules.sh
module purge
module load CUDA/12.9.1
module load Miniconda3/25.7.0-2
eval "$(/usr/local/modules/x64_v4/software/Miniconda3/25.7.0-2/bin/conda shell.bash hook)"
conda activate tfg
set -e

cd ~/TFG_estructuras2D

BLOQUE=${BLOQUE:-bloque1_prueba}
DATOS=datos/HSSS_2D_nuevo/$BLOQUE
MATRIZ=resultados/matriz/nuevo/$BLOQUE

# la CPU apenas trabaja, pero se fijan los hilos asignados, como en gpu_matriz.slurm
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK

nvidia-smi
python scripts/matriz/gpu_generar_matriz.py --tipo float64 --datos $DATOS --salida $MATRIZ/gpu
python scripts/matriz/gpu_generar_matriz.py --tipo float32 --datos $DATOS --salida $MATRIZ/gpu

# segundos y sin GPU: diferencias por característica, con las tolerancias de los tests
python scripts/matriz/comparar_cpu_gpu.py --sin-clasificacion --matriz-cpu $MATRIZ/cpu/matriz.csv \
    --carpeta-gpu $MATRIZ/gpu --salida $MATRIZ/analisis
