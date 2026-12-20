#!/bin/bash
#SBATCH --job-name=gpu_energia
#SBATCH --partition=gpu_v4_short
#SBATCH --gres=gpu:nvidia_rtx_pro_4500_blackwell:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/salidas/gpu_energia_%j.out
#SBATCH --error=slurm/salidas/gpu_energia_%j.err

# energía de la GPU: potencia cada 100 ms mientras se calculan el bloque 2 (una vez) y el conjunto original (5 veces),
# en float64 y en float32, con 60 s en reposo antes de empezar:
#   sbatch --nodelist=ladon27 slurm/gpu_energia.slurm
# Se guarda en resultados/tiempos/energia/ (no toca las matrices ni los tiempos que ya hay). Después: energia.py

source /usr/local/etc/modules.sh
module purge
module load CUDA/12.9.1
module load Miniconda3/25.7.0-2
eval "$(/usr/local/modules/x64_v4/software/Miniconda3/25.7.0-2/bin/conda shell.bash hook)"
conda activate tfg
set -e

cd ~/TFG_estructuras2D

SALIDA=resultados/tiempos/energia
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
# si se vieran varias GPU, las potencias saldrían mezcladas en el CSV
if [ "$(nvidia-smi -L | wc -l)" -ne 1 ]; then
    echo "Error: nvidia-smi no ve exactamente una GPU" >&2
    exit 1
fi

# potencia en segundo plano, escrita línea a línea (stdbuf) para no perder las últimas muestras
stdbuf -oL nvidia-smi --query-gpu=timestamp,power.draw --format=csv,noheader,nounits -lms 100 > $SALIDA/gpu_potencia.csv &
MONITOR=$!
trap 'kill $MONITOR 2> /dev/null || true' EXIT
sleep 2     # para que haya muestras antes de la primera marca

# nvidia-smi da la hora local y date +%s.%N segundos Unix: se guarda el desfase para pasar de una a otra
echo "conjunto,tipo,repeticion,inicio,fin,desfase" > $SALIDA/marcas.csv

# medir CONJUNTO TIPO REPETICION ORDEN...: ejecuta la orden y anota su inicio y su fin
medir() {
    local conjunto=$1 tipo=$2 repeticion=$3 inicio fin
    shift 3
    inicio=$(date +%s.%N)
    "$@"
    fin=$(date +%s.%N)
    echo "$conjunto,$tipo,$repeticion,$inicio,$fin,$(date +%z)" >> $SALIDA/marcas.csv
}

medir reposo "" 0 sleep 60
for TIPO in float64 float32; do
    medir bloque2_grande $TIPO 1 python scripts/matriz/gpu_generar_matriz.py --tipo $TIPO \
        --datos datos/HSSS_2D_nuevo/bloque2_grande --salida $SALIDA/bloque2_grande/rep_1
done
for TIPO in float64 float32; do
    for REPETICION in 1 2 3 4 5; do
        medir original $TIPO $REPETICION python scripts/matriz/gpu_generar_matriz.py --tipo $TIPO \
            --salida $SALIDA/original/rep_$REPETICION
    done
done

sleep 2     # para que haya muestras después de la última marca
if ! kill -0 $MONITOR 2> /dev/null; then
    echo "Error: nvidia-smi se ha parado antes de terminar los cálculos" >&2
    exit 1
fi
kill $MONITOR
echo "Muestras de potencia: $(wc -l < $SALIDA/gpu_potencia.csv)"
