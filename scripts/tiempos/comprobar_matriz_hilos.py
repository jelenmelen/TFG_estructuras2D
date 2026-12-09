"""
Comprueba que la matriz calculada con otros hilos (slurm/cpu_tiempos.slurm) coincide con la de CPU

Con varios hilos, OpenBLAS puede sumar en otro orden: la matriz puede cambiar en el último decimal, así que se
compara con tolerancia (las de float64 de comparacion.TOLERANCIAS: rtol = atol = 1e-9) y se da la diferencia máxima.

USO (desde la carpeta raíz):
    python scripts/tiempos/comprobar_matriz_hilos.py --matriz resultados/tiempos/cpu_hilos_16/matriz.csv
El texto se imprime y se guarda junto a la matriz, en comprobar_matriz.txt
Si no existe la matriz de referencia, solo avisa (no es un error).
"""

import argparse
from pathlib import Path

import numpy as np

from estructuras2d import clasificacion as cl
from estructuras2d import comparacion as cmp


RAIZ = Path(__file__).resolve().parents[2]
RUTA_REFERENCIA = RAIZ / "resultados" / "matriz" / "cpu" / "matriz.csv"


def texto_comprobacion(referencia, matriz):
    """Diferencia máxima (absoluta y relativa) entre dos matrices de CPU y valores fuera de tolerancia"""
    orden = cmp.alinear(referencia, matriz)
    X = matriz.X[orden]
    filas = cmp.diferencias(referencia.X, X, "float64")
    identicas = "no"
    if np.array_equal(referencia.X, X):
        identicas = "sí"

    peor = filas[0]
    fuera = 0
    rel_max = 0.0
    for fila in filas:
        fuera += fila["fuera_de_tolerancia"]
        rel_max = max(rel_max, fila["rel_max"])
        if fila["abs_max"] > peor["abs_max"]:
            peor = fila

    lineas = []
    lineas.append(f"{len(orden)} frames, {len(filas)} características "
                  f"(rtol = {peor['rtol']:g}, atol = {peor['atol']:g})")
    lineas.append(f"  idénticas: {identicas}")
    lineas.append(f"  diferencia absoluta máxima: {peor['abs_max']:.3e} ({peor['caracteristica']})")
    lineas.append(f"  diferencia relativa máxima: {rel_max:.3e}")
    lineas.append(f"  valores fuera de tolerancia: {fuera}")
    return "\n".join(lineas)


def main():
    """Compara la matriz indicada con la de CPU y guarda el resultado junto a ella"""
    argumentos = argparse.ArgumentParser(description="Compara una matriz de CPU con la de referencia")
    argumentos.add_argument("--matriz", type=Path, required=True, help="matriz.csv calculada con otros hilos")
    argumentos.add_argument("--referencia", type=Path, default=RUTA_REFERENCIA, help="matriz de CPU de referencia")
    opciones = argumentos.parse_args()

    if not opciones.referencia.exists():
        texto = f"No se compara: no existe {opciones.referencia}"
    else:
        referencia = cl.leer_matriz(opciones.referencia)
        matriz = cl.leer_matriz(opciones.matriz)
        texto = f"{opciones.matriz} frente a {opciones.referencia}\n" + texto_comprobacion(referencia, matriz)
    print(texto)
    (opciones.matriz.parent / "comprobar_matriz.txt").write_text(texto + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
