"""
Genera la matriz de características en CPU: una fila por frame de todos los ficheros

USO (desde la carpeta raíz):    python scripts/matriz/generar_matriz.py
Se guarda en resultados/matriz/cpu/:
    matriz.csv              información y 26 características de cada frame
    matriz_tiempos.csv      tiempo de cada etapa, por frame
    matriz_parametros.json  parámetros del cálculo y entorno
    matriz_resumen.txt      lo que se imprime
"""

from pathlib import Path

import numpy as np

from estructuras2d import matriz as mt
from estructuras2d.lectura import CLASES, listar_ficheros


RAIZ = Path(__file__).resolve().parents[2]
CARPETA_DATOS = RAIZ / "datos" / "HSSS_2D"
CARPETA_SALIDA = RAIZ / "resultados" / "matriz" / "cpu"


def contar_no_finitos(filas):
    """Número de características que son NaN o infinito"""
    total = 0
    for fila in filas:
        for nombre in mt.nombres_columnas():
            if not np.isfinite(fila[nombre]):
                total += 1
    return total


def main():
    """Calcula la matriz y guarda las tablas, los parámetros y el resumen"""
    filas, tiempos, t_lectura = mt.generar_matriz(listar_ficheros(CARPETA_DATOS))

    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    mt.guardar_csv(CARPETA_SALIDA / "matriz.csv", filas)
    mt.guardar_csv(CARPETA_SALIDA / "matriz_tiempos.csv", tiempos)
    mt.guardar_parametros(CARPETA_SALIDA / "matriz_parametros.json", len(filas), t_lectura)

    # resumen
    lineas = []
    lineas.append(f"Matriz: {len(filas)} filas, {len(mt.COLUMNAS_INFO)} columnas de información "
                  f"y {len(mt.nombres_columnas())} características")
    for etiqueta in CLASES.values():
        n = 0
        for fila in filas:
            if fila["etiqueta"] == etiqueta:
                n += 1
        lineas.append(f"  {etiqueta:<8} {n:>5} frames")
    lineas.append(f"  valores NaN o infinitos: {contar_no_finitos(filas)}")
    lineas.append("")
    lineas.append("Tiempos por etapa (cada frame se calcula una vez)")
    lineas.append(f"  {'etapa':<18}  {'media (ms)':>10}  {'total (s)':>10}")

    total = 0.0
    for etapa in tiempos[0]:
        if not etapa.startswith("t_"):
            continue
        suma = 0.0
        for fila in tiempos:
            suma += fila[etapa]
        total += suma
        lineas.append(f"  {etapa:<18}  {1000 * suma / len(tiempos):>10.2f}  {suma:>10.2f}")
    lineas.append(f"  {'total':<18}  {1000 * total / len(tiempos):>10.2f}  {total:>10.2f}")
    lineas.append(f"  {'lectura (aparte)':<18}  {'':>10}  {t_lectura:>10.2f}")

    texto = "\n".join(lineas)
    print(texto)
    (CARPETA_SALIDA / "matriz_resumen.txt").write_text(texto + "\n", encoding="utf-8")
    print(f"\nGuardado en {CARPETA_SALIDA}")


if __name__ == "__main__":
    main()
