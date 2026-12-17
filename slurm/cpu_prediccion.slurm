#!/bin/bash
#SBATCH --job-name=cpu_prediccion
#SBATCH --partition=ladon_v4_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/salidas/cpu_prediccion_%j.out
#SBATCH --error=slurm/salidas/cpu_prediccion_%j.err

# matriz de un bloque de HSSS_2D_nuevo en CPU y predicción, entrenando con HSSS_2D. Se lanza una vez por bloque:
#   sbatch slurm/cpu_prediccion.slurm                                        (bloque1_prueba)
#   sbatch --export=ALL,BLOQUE=bloque3_fusion slurm/cpu_prediccion.slurm
# Necesita antes cpu_matriz.slurm (resultados/matriz/cpu/matriz.csv, con la que se entrena)

source /usr/local/etc/modules.sh
module purge
module load Miniconda3/25.7.0-2
eval "$(/usr/local/modules/x64_v4/software/Miniconda3/25.7.0-2/bin/conda shell.bash hook)"
conda activate tfg
set -e

cd ~/TFG_estructuras2D

BLOQUE=${BLOQUE:-bloque1_prueba}

# la matriz usa los hilos asignados (producto de matrices de los parches de Hu)
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
python scripts/matriz/generar_matriz.py --datos datos/HSSS_2D_nuevo/$BLOQUE --salida resultados/matriz/nuevo/$BLOQUE/cpu

# la búsqueda de hiperparámetros ya reparte el trabajo en procesos: un hilo por proceso
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
python scripts/clasificacion/predecir.py --bloque $BLOQUE
