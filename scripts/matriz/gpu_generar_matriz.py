"""
Genera la matriz de características en GPU: una fila por frame de todos los ficheros

USO (desde la carpeta raíz, en un nodo de GPU):
    python scripts/matriz/gpu_generar_matriz.py --tipo float64 [--lote 65536]
    python scripts/matriz/gpu_generar_matriz.py --tipo float32
En el clúster: sbatch slurm/gpu_matriz.slurm (las dos precisiones)

Se guarda en resultados/matriz/gpu/, con el mismo formato que la CPU y el tipo en el nombre:
    gpu_matriz_<tipo>.csv              información y 26 características de cada frame
    gpu_matriz_tiempos_<tipo>.csv      tiempo de cada etapa, por frame
    gpu_matriz_parametros_<tipo>.json  parámetros del cálculo y entorno
    gpu_matriz_resumen_<tipo>.txt      lo que se imprime
"""

import argparse
from pathlib import Path

import numpy as np

from estructuras2d import gpu_matriz as gm
from estructuras2d import matriz as mt
from estructuras2d.lectura import listar_ficheros


RAIZ = Path(__file__).resolve().parents[2]
CARPETA_DATOS = RAIZ / "datos" / "HSSS_2D"
CARPETA_SALIDA = RAIZ / "resultados" / "matriz" / "gpu"
TIPOS = {"float64": np.float64, "float32": np.float32}


def main():
    """Calcula la matriz en GPU y guarda las tablas, los parámetros y el resumen"""
    argumentos = argparse.ArgumentParser(description="Matriz de características en GPU")
    argumentos.add_argument("--tipo", choices=list(TIPOS), default="float64", help="precisión del cálculo")
    argumentos.add_argument("--lote", type=int, default=gm.LOTE, help="partículas por lote en los momentos de Hu")
    opciones = argumentos.parse_args()
    tipo = TIPOS[opciones.tipo]

    filas, tiempos, t_lectura = gm.generar_matriz(listar_ficheros(CARPETA_DATOS), tipo, opciones.lote)

    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    sufijo = opciones.tipo
    mt.guardar_csv(CARPETA_SALIDA / f"gpu_matriz_{sufijo}.csv", filas)
    mt.guardar_csv(CARPETA_SALIDA / f"gpu_matriz_tiempos_{sufijo}.csv", tiempos)
    extra = gm.parametros_gpu(tipo, opciones.lote)
    mt.guardar_parametros(CARPETA_SALIDA / f"gpu_matriz_parametros_{sufijo}.json", len(filas), t_lectura, extra)

    texto = f"GPU, {sufijo}, lote de Hu = {opciones.lote}\n" + mt.texto_resumen(filas, tiempos, t_lectura)
    print(texto)
    (CARPETA_SALIDA / f"gpu_matriz_resumen_{sufijo}.txt").write_text(texto + "\n", encoding="utf-8")
    print(f"\nGuardado en {CARPETA_SALIDA}")


if __name__ == "__main__":
    main()
