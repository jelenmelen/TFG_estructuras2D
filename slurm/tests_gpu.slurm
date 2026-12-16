#!/bin/bash
#SBATCH --job-name=tests_gpu
#SBATCH --partition=gpu_v4_short
#SBATCH --gres=gpu:nvidia_rtx_pro_4500_blackwell:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=slurm/salidas/tests_gpu_%j.out
#SBATCH --error=slurm/salidas/tests_gpu_%j.err

source /usr/local/etc/modules.sh
module purge
module load CUDA/12.9.1
module load Miniconda3/25.7.0-2
eval "$(/usr/local/modules/x64_v4/software/Miniconda3/25.7.0-2/bin/conda shell.bash hook)"
conda activate tfg
set -e

cd ~/TFG_estructuras2D

nvidia-smi

# Sin GPU, los tests se saltarían y el trabajo acabaría sin error: con afterok seguiría la cadena.
# Por eso termina con error si CuPy no ve ninguna GPU (o no puede preguntar a CUDA).
python - <<'EOF_GPU'
import sys
import cupy
n_gpus = cupy.cuda.runtime.getDeviceCount()
print(f"GPU vistas por CuPy: {n_gpus}")
if n_gpus == 0:
    sys.exit("CuPy no ve ninguna GPU: no se lanzan los tests")
EOF_GPU

# -rs: muestra las pruebas saltadas (por ejemplo, si CuPy no se ha podido importar o no hay GPU)
pytest -q -rs tests/test_gpu_compartidos.py tests/test_gpu_vecinos.py tests/test_gpu_hu.py tests/test_gpu_matriz.py
