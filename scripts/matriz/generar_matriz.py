"""
Genera la matriz de características en CPU: una fila por frame de todos los ficheros

USO (desde la carpeta raíz):    python scripts/matriz/generar_matriz.py [--hilos 1] [--datos datos/HSSS_2D]
                                [--salida resultados/matriz/cpu] [--lote N]
    --hilos: hilos de cKDTree (d1 y búsquedas). Los de BLAS se fijan con OMP_NUM_THREADS y OPENBLAS_NUM_THREADS
    --datos: otra carpeta de ficheros .nc (un bloque de HSSS_2D_nuevo, con su --salida). Las series mal etiquetadas
        (lectura.SERIES_CORREGIDAS) solo se corrigen si la carpeta es datos/HSSS_2D
    --salida: otra carpeta, para las medidas de tiempo (slurm/cpu_tiempos.slurm) sin sobrescribir la matriz de CPU
    --lote: partículas por lote en los momentos de Hu (por defecto, todas a la vez). Hace falta en los sistemas grandes
        (slurm/cpu_grandes.slurm), porque las imágenes ocupan unos 40 kB por partícula
Se guarda en resultados/matriz/cpu/ (o en --salida):
    matriz.csv              información y 26 características de cada frame
    matriz_tiempos.csv      tiempo de cada etapa, por frame
    matriz_parametros.json  parámetros del cálculo y entorno
    matriz_resumen.txt      lo que se imprime
"""

import argparse
import os
from functools import partial
from pathlib import Path

from estructuras2d import matriz as mt
from estructuras2d.lectura import listar_ficheros


RAIZ = Path(__file__).resolve().parents[2]
CARPETA_DATOS = RAIZ / "datos" / "HSSS_2D"
CARPETA_SALIDA = RAIZ / "resultados" / "matriz" / "cpu"


def main():
    """Calcula la matriz y guarda las tablas, los parámetros y el resumen"""
    argumentos = argparse.ArgumentParser(description="Matriz de características en CPU")
    argumentos.add_argument("--hilos", type=int, default=mt.HILOS, help="hilos de cKDTree (al menos 1)")
    argumentos.add_argument("--datos", type=Path, default=CARPETA_DATOS, help="carpeta de los ficheros .nc")
    argumentos.add_argument("--salida", type=Path, default=CARPETA_SALIDA, help="carpeta de salida")
    argumentos.add_argument("--lote", type=int, default=None, help="partículas por lote en Hu (por defecto, todas)")
    opciones = argumentos.parse_args()
    if opciones.hilos < 1:
        argumentos.error("--hilos debe ser al menos 1")
    if opciones.lote is not None and opciones.lote < 1:
        argumentos.error("--lote debe ser al menos 1")
    salida = opciones.salida
    corregir = opciones.datos.resolve() == CARPETA_DATOS.resolve()
    infos = listar_ficheros(opciones.datos, corregir)
    if len(infos) == 0:
        argumentos.error(f"no hay ficheros .nc en {opciones.datos}")

    calcular = partial(mt.calcular_fila, hilos=opciones.hilos, lote=opciones.lote)
    filas, tiempos, t_lectura = mt.generar_matriz(infos, calcular)

    salida.mkdir(parents=True, exist_ok=True)
    mt.guardar_csv(salida / "matriz.csv", filas)
    mt.guardar_csv(salida / "matriz_tiempos.csv", tiempos)
    extra = {"carpeta_datos": os.path.relpath(opciones.datos, RAIZ), "corregir_series": corregir,
             "lote_hu": opciones.lote}
    mt.guardar_parametros(salida / "matriz_parametros.json", len(filas), t_lectura, extra, opciones.hilos)

    texto = f"CPU, hilos = {opciones.hilos}\n" + mt.texto_resumen(filas, tiempos, t_lectura)
    print(texto)
    (salida / "matriz_resumen.txt").write_text(texto + "\n", encoding="utf-8")
    print(f"\nGuardado en {salida}")


if __name__ == "__main__":
    main()
