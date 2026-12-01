# Entorno de trabajo en el clúster Ladón

El usuario (`USUARIO`) y el servidor (`SERVIDOR`) los da el administrador del clúster.

Configuración del entorno en el HPC Ladón (IQF-CSIC) para la versión en GPU del TFG, según el manual de usuario
del clúster. Configurado y probado el 1 de diciembre de 2026.

## 1. Clúster

- **Acceso:** `ssh USUARIO@SERVIDOR`. No hay que equivocarse 3 veces con la contraseña, porque bloquean la IP 24 h.
- **Límites:** 16 CPU y 2 GPU a la vez. En los nodos de entrada, nada interactivo de más de 10 minutos.
- **Particiones (siempre v4):** `ladon_v4_short` para CPU y `gpu_v4_short` para GPU (3 días como máximo).
- **GPU de las medidas:** siempre la **RTX PRO 4500 Blackwell** (32 GB), la que tiene más unidades, para que los
  tiempos sean comparables: `#SBATCH --gres=gpu:nvidia_rtx_pro_4500_blackwell:1`.
- **CPU de los nodos v4:** Intel Xeon Gold 5320 a 2,20 GHz.
- **Mantenimiento:** 14 de diciembre de 2026, 48 h sin servicio.

## 2. Instalación (una sola vez)

En un nodo de cálculo (`srun -p ladon_v4_short -c 2 --mem=8G -t 01:00:00 --pty bash`):

```bash
module load Miniconda3/25.7.0-2
conda create -n tfg -c conda-forge --override-channels python=3.12 -y
eval "$(/usr/local/modules/x64_v4/software/Miniconda3/25.7.0-2/bin/conda shell.bash hook)"
conda activate tfg

cd ~
git clone https://github.com/jelenmelen/TFG_estructuras2D.git
cd TFG_estructuras2D
pip install -r requirements.txt
pip install -e .
pip install cupy-cuda12x
```

Datos copiados desde el portátil:
`scp -r datos/HSSS_2D USUARIO@SERVIDOR:~/TFG_estructuras2D/datos/`

Para actualizar el código: `git pull` en `~/TFG_estructuras2D`.

**Versiones:** Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, CuPy 14.2.0 (`cupy-cuda12x`),
con el módulo `CUDA/12.9.1`. Son las mismas que en el portátil.

## 3. Plantilla de un trabajo de Slurm

```bash
#!/bin/bash
#SBATCH --job-name=nombre
#SBATCH --partition=gpu_v4_short                          # ladon_v4_short si es solo CPU
#SBATCH --gres=gpu:nvidia_rtx_pro_4500_blackwell:1        # quitar si es solo CPU
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=nombre_%j.out
#SBATCH --error=nombre_%j.err

source /usr/local/etc/modules.sh
module purge
module load CUDA/12.9.1
module load Miniconda3/25.7.0-2
eval "$(/usr/local/modules/x64_v4/software/Miniconda3/25.7.0-2/bin/conda shell.bash hook)"
conda activate tfg

python programa.py
```

Comandos: `sbatch script.slurm` (lanzar), `squeue -u USUARIO` (ver la cola: PD espera, R ejecuta) y
`scancel NÚMERO` (cancelar).

## 4. Pruebas realizadas (01/12/2026)

| Prueba | Dónde | Resultado |
|---|---|---|
| `pytest` del proyecto | `ladon_v4_short` (Xeon Gold 5320, 4 núcleos) | **116 pruebas pasan** en 16,9 s |
| Prueba mínima de GPU pedida por el cotutor | `gpu_v4_short`, RTX PRO 4500 Blackwell | **Todo correcto** |

Detalle de la prueba de GPU (`~/pruebas_ladon/prueba_gpu.py`):

| Comprobación | Resultado |
|---|---|
| `nvidia-smi` | RTX PRO 4500 Blackwell, driver 580.95.05 (CUDA 13.0) |
| GPU vista por CuPy | Capacidad de cómputo 12.0 (Blackwell, sm_120) |
| CUDA runtime de CuPy | 12.9 |
| `cp.matmul` (1000 x 1000, float64) | Correcto |
| `cp.RawKernel` (suma de vectores) | Compila y da el resultado correcto |

**Conclusión:** CuPy funciona en la Blackwell, incluida la compilación de kernels propios, que era el riesgo
señalado por el cotutor.

## 5. Notas

- En la sesión interactiva, `source /usr/local/etc/modules.sh` da un error de sintaxis porque los módulos ya están
  cargados. Se puede ignorar. En los scripts de Slurm sí hay que ponerlo.
- Respecto a los scripts de un TFG anterior se usan las particiones nuevas (`_short`), se fija el modelo de GPU y se
  indican siempre `--time` y `--mem`, como pide el manual actual.

## 6. Pendiente

- [ ] Probar los módulos compartidos (periodicidad, parametros_orden, momentos_hu) con `xp = cupy`, incluido
  `nanmean` con números complejos y el test de float32.
