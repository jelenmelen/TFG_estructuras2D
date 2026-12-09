#!/bin/bash
#SBATCH --job-name=gpu_matriz
#SBATCH --partition=gpu_v4_short
#SBATCH --gres=gpu:nvidia_rtx_pro_4500_blackwell:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/salidas/gpu_matriz_%j.out
#SBATCH --error=slurm/salidas/gpu_matriz_%j.err

source /usr/local/etc/modules.sh
module purge
module load CUDA/12.9.1
module load Miniconda3/25.7.0-2
eval "$(/usr/local/modules/x64_v4/software/Miniconda3/25.7.0-2/bin/conda shell.bash hook)"
conda activate tfg
set -e

cd ~/TFG_estructuras2D

# la CPU apenas trabaja (lectura y resúmenes), pero se fijan los hilos asignados, como en cpu_matriz.slurm,
# para que queden anotados en el JSON de parámetros
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK

nvidia-smi
# modelo de CPU del nodo de GPU, para compararlo con el de ladon_v4_short (cpu_tiempos.slurm)
mkdir -p resultados/matriz/gpu
lscpu | tee resultados/matriz/gpu/gpu_lscpu.txt
# las dos precisiones, para compararlas después con la matriz de CPU
python scripts/matriz/gpu_generar_matriz.py --tipo float64
python scripts/matriz/gpu_generar_matriz.py --tipo float32
