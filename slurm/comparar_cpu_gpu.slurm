#!/bin/bash
#SBATCH --job-name=comparar_cpu_gpu
#SBATCH --partition=ladon_v4_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/salidas/comparar_cpu_gpu_%j.out
#SBATCH --error=slurm/salidas/comparar_cpu_gpu_%j.err

# compara las matrices de GPU con la de CPU y repite la clasificación (no usa la GPU). Necesita antes:
#   cpu_matriz.slurm (matriz.csv y las predicciones de clasificar.py) y gpu_matriz.slurm (las dos matrices de GPU)

source /usr/local/etc/modules.sh
module purge
module load Miniconda3/25.7.0-2
eval "$(/usr/local/modules/x64_v4/software/Miniconda3/25.7.0-2/bin/conda shell.bash hook)"
conda activate tfg
set -e

cd ~/TFG_estructuras2D

# la clasificación ya reparte el trabajo en procesos: un hilo por proceso
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
python scripts/matriz/comparar_cpu_gpu.py
