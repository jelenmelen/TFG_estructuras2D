#!/bin/bash
#SBATCH --job-name=gpu_escalabilidad
#SBATCH --partition=gpu_v4_short
#SBATCH --gres=gpu:nvidia_rtx_pro_4500_blackwell:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/salidas/gpu_escalabilidad_%j.out
#SBATCH --error=slurm/salidas/gpu_escalabilidad_%j.err

# escalabilidad por mosaico en GPU, float64 y float32. Con FLUIDO (opcional):
#   sbatch --export=ALL,CLASE=FLUIDO slurm/gpu_escalabilidad.slurm (por defecto, SIGMA)
# Se guarda en resultados/tiempos/escalabilidad/

source /usr/local/etc/modules.sh
module purge
module load CUDA/12.9.1
module load Miniconda3/25.7.0-2
eval "$(/usr/local/modules/x64_v4/software/Miniconda3/25.7.0-2/bin/conda shell.bash hook)"
conda activate tfg
set -e

cd ~/TFG_estructuras2D

CLASE=${CLASE:-SIGMA}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK

nvidia-smi
mkdir -p resultados/tiempos/escalabilidad
lscpu | tee resultados/tiempos/escalabilidad/gpu_lscpu.txt
python scripts/tiempos/gpu_escalabilidad.py --tipo float64 --clase $CLASE
python scripts/tiempos/gpu_escalabilidad.py --tipo float32 --clase $CLASE
