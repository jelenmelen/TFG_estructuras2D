#!/bin/bash
#SBATCH --job-name=comprobar_entorno_gpu
#SBATCH --partition=gpu_v4_short
#SBATCH --gres=gpu:nvidia_rtx_pro_4500_blackwell:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=slurm/salidas/comprobar_entorno_gpu_%j.out
#SBATCH --error=slurm/salidas/comprobar_entorno_gpu_%j.err

source /usr/local/etc/modules.sh
module purge
module load CUDA/12.9.1
module load Miniconda3/25.7.0-2
eval "$(/usr/local/modules/x64_v4/software/Miniconda3/25.7.0-2/bin/conda shell.bash hook)"
conda activate tfg
set -e

cd ~/TFG_estructuras2D

nvidia-smi
python scripts/entorno/comprobar_entorno_gpu.py
