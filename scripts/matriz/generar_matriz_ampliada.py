"""
Genera el conjunto ampliado de características (ampliada.py), aparte de la matriz base

USO (desde la carpeta raíz):    python scripts/matriz/generar_matriz_ampliada.py
Se guarda en resultados/matriz/ampliada/:
    matriz_ampliada.csv              una fila por frame: 7 columnas de información y las candidatas
    matriz_ampliada_parametros.json  parámetros del cálculo y entorno
    matriz_ampliada_resumen.txt      columnas con NaN o infinitos (y en qué frames), columnas constantes y
                                     diferencia con las columnas comunes de resultados/matriz/cpu/matriz.csv
"""

import time
from pathlib import Path

import numpy as np

from estructuras2d import ampliada as am
from estructuras2d import clasificacion as cl
from estructuras2d import matriz as mt
from estructuras2d.lectura import listar_ficheros


RAIZ = Path(__file__).resolve().parents[2]
CARPETA_DATOS = RAIZ / "datos" / "HSSS_2D"
CARPETA_SALIDA = RAIZ / "resultados" / "matriz" / "ampliada"
RUTA_MATRIZ_BASE = RAIZ / "resultados" / "matriz" / "cpu" / "matriz.csv"


def calcular(config):
    """Columnas del conjunto ampliado de un frame y su tiempo (para matriz.generar_matriz)"""
    t0 = time.perf_counter()
    fila = am.calcular_fila_ampliada(config)
    t1 = time.perf_counter()
    return fila, {"t_total": t1 - t0}


def no_finitos(datos, nombres, lineas):
    """Columnas con NaN o infinitos y en qué frames"""
    malos = ~np.isfinite(datos.X)
    columnas = np.flatnonzero(malos.any(axis=0))
    lineas.append(f"Columnas con NaN o infinitos: {len(columnas)} de {len(nombres)}")
    for j in columnas:
        filas = np.flatnonzero(malos[:, j])
        lineas.append(f"  {nombres[j]}: {len(filas)} frames")
        for i in filas[:10]:
            lineas.append(f"    {datos.ficheros[i]}, frame {datos.frames[i]} ({datos.etiquetas[i]})")
    lineas.append("")


def constantes(datos, nombres, lineas):
    """Columnas con el mismo valor en todos los frames"""
    lineas.append(f"Columnas constantes en los {len(datos.X)} frames (VarianceThreshold las quita dentro del Pipeline):")
    hay = False
    for j in range(len(nombres)):
        columna = datos.X[:, j]
        if np.all(columna == columna[0]):
            lineas.append(f"  {nombres[j]} = {columna[0]}")
            hay = True
    if not hay:
        lineas.append("  ninguna")
    lineas.append("")


def comparar_con_base(datos, lineas):
    """Mayor diferencia entre las columnas comunes y las de matriz.csv"""
    if not RUTA_MATRIZ_BASE.exists():
        lineas.append("No se encuentra matriz.csv: no se comparan las columnas comunes")
        return
    base = cl.leer_matriz(RUTA_MATRIZ_BASE)
    nombres_base = mt.nombres_columnas()
    nombres = am.nombres_ampliados()
    mismas_filas = len(base.X) == len(datos.X)
    mismas_filas = mismas_filas and bool(np.all(base.ficheros == datos.ficheros) and np.all(base.frames == datos.frames))
    if not mismas_filas:
        lineas.append("Las filas de matriz.csv no son las mismas: no se comparan las columnas comunes")
        return
    peor = 0.0
    for nombre_base, nombre in am.columnas_base():
        columna_base = base.X[:, nombres_base.index(nombre_base)]
        columna = datos.X[:, nombres.index(nombre)]
        diferencia = np.max(np.abs(columna_base - columna))
        peor = max(peor, float(diferencia))
    lineas.append(f"Columnas comunes con matriz.csv ({len(am.columnas_base())}): diferencia máxima {peor:.1e} "
                  f"(mismas filas y en el mismo orden: {mismas_filas})")


def main():
    """Calcula y guarda el conjunto ampliado y su resumen"""
    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    filas, tiempos, t_lectura = mt.generar_matriz(listar_ficheros(CARPETA_DATOS), calcular)
    t1 = time.perf_counter()
    ruta = CARPETA_SALIDA / "matriz_ampliada.csv"
    mt.guardar_csv(ruta, filas)

    extra = {
        "n_caracteristicas": len(am.nombres_ampliados()),
        "factores_rc": list(am.FACTORES_RC),
        "ordenes_psi": list(am.ORDENES_AMPLIADOS),
        "radios_parche_d1": list(am.RADIOS_PARCHE),
        "percentiles": list(am.PERCENTILES),
        "tramos_histograma_psi6": am.TRAMOS_HISTOGRAMA,
        "t_total_s": t1 - t0,
    }
    mt.guardar_parametros(CARPETA_SALIDA / "matriz_ampliada_parametros.json", len(filas), t_lectura, extra)

    datos = am.leer_matriz_ampliada(ruta)
    nombres = am.nombres_ampliados()
    lineas = [f"Conjunto ampliado: {len(filas)} filas y {len(nombres)} características ({t1 - t0:.0f} s)", ""]
    no_finitos(datos, nombres, lineas)
    constantes(datos, nombres, lineas)
    comparar_con_base(datos, lineas)
    texto = "\n".join(lineas)
    print(texto)
    (CARPETA_SALIDA / "matriz_ampliada_resumen.txt").write_text(texto + "\n", encoding="utf-8")
    print(f"Guardado en {CARPETA_SALIDA}")


if __name__ == "__main__":
    main()
