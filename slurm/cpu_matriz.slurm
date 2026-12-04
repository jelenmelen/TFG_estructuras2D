#!/bin/bash
#SBATCH --job-name=cpu_matriz
#SBATCH --partition=ladon_v4_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/salidas/cpu_matriz_%j.out
#SBATCH --error=slurm/salidas/cpu_matriz_%j.err

source /usr/local/etc/modules.sh
module purge
module load Miniconda3/25.7.0-2
eval "$(/usr/local/modules/x64_v4/software/Miniconda3/25.7.0-2/bin/conda shell.bash hook)"
conda activate tfg
set -e

cd ~/TFG_estructuras2D

# la matriz usa los hilos asignados (producto de matrices de los parches de Hu)
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
python scripts/matriz/generar_matriz.py

# la clasificación ya reparte el trabajo en procesos: un hilo por proceso
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
python scripts/clasificacion/clasificar.py
