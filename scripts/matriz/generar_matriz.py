"""
Genera la matriz de características en CPU: una fila por frame de todos los ficheros

USO (desde la carpeta raíz):    python scripts/matriz/generar_matriz.py [--hilos 1] [--salida resultados/matriz/cpu]
    --hilos: hilos de cKDTree (d1 y búsquedas). Los de BLAS se fijan con OMP_NUM_THREADS y OPENBLAS_NUM_THREADS
    --salida: otra carpeta, para las medidas de tiempo (slurm/cpu_tiempos.slurm) sin sobrescribir la matriz de CPU
Se guarda en resultados/matriz/cpu/ (o en --salida):
    matriz.csv              información y 26 características de cada frame
    matriz_tiempos.csv      tiempo de cada etapa, por frame
    matriz_parametros.json  parámetros del cálculo y entorno
    matriz_resumen.txt      lo que se imprime
"""

import argparse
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
    argumentos.add_argument("--salida", type=Path, default=CARPETA_SALIDA, help="carpeta de salida")
    opciones = argumentos.parse_args()
    if opciones.hilos < 1:
        argumentos.error("--hilos debe ser al menos 1")
    salida = opciones.salida

    calcular = partial(mt.calcular_fila, hilos=opciones.hilos)
    filas, tiempos, t_lectura = mt.generar_matriz(listar_ficheros(CARPETA_DATOS), calcular)

    salida.mkdir(parents=True, exist_ok=True)
    mt.guardar_csv(salida / "matriz.csv", filas)
    mt.guardar_csv(salida / "matriz_tiempos.csv", tiempos)
    mt.guardar_parametros(salida / "matriz_parametros.json", len(filas), t_lectura, hilos=opciones.hilos)

    texto = f"CPU, hilos = {opciones.hilos}\n" + mt.texto_resumen(filas, tiempos, t_lectura)
    print(texto)
    (salida / "matriz_resumen.txt").write_text(texto + "\n", encoding="utf-8")
    print(f"\nGuardado en {salida}")


if __name__ == "__main__":
    main()
