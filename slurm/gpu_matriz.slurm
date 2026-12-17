#!/bin/bash
#SBATCH --job-name=gpu_matriz
#SBATCH --partition=gpu_v4_short
#SBATCH --gres=gpu:nvidia_rtx_pro_4500_blackwell:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/salidas/gpu_matriz_%j.out
#SBATCH --error=slurm/salidas/gpu_matriz_%j.err

# matriz en GPU, float64 y float32. Para repetir solo los tiempos sin tocar resultados/matriz/gpu/:
#   sbatch --export=ALL,SALIDA=resultados/tiempos/gpu_matriz slurm/gpu_matriz.slurm

source /usr/local/etc/modules.sh
module purge
module load CUDA/12.9.1
module load Miniconda3/25.7.0-2
eval "$(/usr/local/modules/x64_v4/software/Miniconda3/25.7.0-2/bin/conda shell.bash hook)"
conda activate tfg
set -e

cd ~/TFG_estructuras2D

SALIDA=${SALIDA:-resultados/matriz/gpu}

# la CPU apenas trabaja (lectura y resúmenes), pero se fijan los hilos asignados, como en cpu_matriz.slurm,
# para que queden anotados en el JSON de parámetros
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK

nvidia-smi
# nodo y modelo de su CPU, para comprobar que es el de las medidas de CPU (cpu_tiempos.slurm)
mkdir -p $SALIDA
{ echo "Nodo: $SLURMD_NODENAME"; lscpu; } | tee $SALIDA/gpu_lscpu.txt
if ! grep -q "6548Y+" $SALIDA/gpu_lscpu.txt; then
    echo "Error: la CPU de este nodo no es un Xeon Gold 6548Y+" >&2
    exit 1
fi
# las dos precisiones, para compararlas después con la matriz de CPU
python scripts/matriz/gpu_generar_matriz.py --tipo float64 --salida $SALIDA
python scripts/matriz/gpu_generar_matriz.py --tipo float32 --salida $SALIDA
