"""
Genera la matriz de características en GPU: una fila por frame de todos los ficheros

USO (desde la carpeta raíz, en un nodo de GPU):
    python scripts/matriz/gpu_generar_matriz.py --tipo float64 [--lote 65536]
    python scripts/matriz/gpu_generar_matriz.py --tipo float32
    --datos: otra carpeta de ficheros .nc (un bloque de HSSS_2D_nuevo, con su --salida). Las series mal etiquetadas
        (lectura.SERIES_CORREGIDAS) solo se corrigen si la carpeta es datos/HSSS_2D
En el clúster: sbatch slurm/gpu_matriz.slurm (las dos precisiones) y, con los datos nuevos, slurm/gpu_prediccion.slurm
    y slurm/gpu_grandes.slurm

Se guarda en resultados/matriz/gpu/ (o en --salida), con el mismo formato que la CPU y el tipo en el nombre:
    gpu_matriz_<tipo>.csv              información y 26 características de cada frame
    gpu_matriz_tiempos_<tipo>.csv      tiempo de cada etapa, por frame
    gpu_matriz_parametros_<tipo>.json  parámetros del cálculo, entorno y memoria reservada en la GPU
    gpu_matriz_resumen_<tipo>.txt      lo que se imprime
"""

import argparse
import os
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
    argumentos.add_argument("--datos", type=Path, default=CARPETA_DATOS, help="carpeta de los ficheros .nc")
    argumentos.add_argument("--salida", type=Path, default=CARPETA_SALIDA, help="carpeta de salida")
    opciones = argumentos.parse_args()
    tipo = TIPOS[opciones.tipo]
    salida = opciones.salida
    corregir = opciones.datos.resolve() == CARPETA_DATOS.resolve()
    infos = listar_ficheros(opciones.datos, corregir)
    if len(infos) == 0:
        argumentos.error(f"no hay ficheros .nc en {opciones.datos}")

    filas, tiempos, t_lectura = gm.generar_matriz(infos, tipo, opciones.lote)

    salida.mkdir(parents=True, exist_ok=True)
    sufijo = opciones.tipo
    mt.guardar_csv(salida / f"gpu_matriz_{sufijo}.csv", filas)
    mt.guardar_csv(salida / f"gpu_matriz_tiempos_{sufijo}.csv", tiempos)
    extra = gm.parametros_gpu(tipo, opciones.lote)
    extra["carpeta_datos"] = os.path.relpath(opciones.datos, RAIZ)
    extra["corregir_series"] = corregir
    extra.update(gm.memoria_gpu())
    mt.guardar_parametros(salida / f"gpu_matriz_parametros_{sufijo}.json", len(filas), t_lectura, extra)

    texto = f"GPU, {sufijo}, lote de Hu = {opciones.lote}\n" + mt.texto_resumen(filas, tiempos, t_lectura)
    print(texto)
    (salida / f"gpu_matriz_resumen_{sufijo}.txt").write_text(texto + "\n", encoding="utf-8")
    print(f"\nGuardado en {salida}")


if __name__ == "__main__":
    main()
