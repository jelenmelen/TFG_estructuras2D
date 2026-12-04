"""
Número de vecinas con el criterio del TFG (rc = 1.3 * d1) en el último frame de cada fichero: la tabla de la
decisión 1 de docs/DECISIONES.md

Por clase se cuentan todas las partículas juntas: media, mínimo y máximo de vecinas, % con el número esperado
(SQ 4, H y SIGMA 5, HEX 6) y % de partículas con 0, 1, ..., N_MAX vecinas.

USO (desde la carpeta raíz):    python scripts/validacion/validar_vecinas.py
Se guarda en resultados/validacion/:
    validar_vecinas.txt    tablas (lo que se imprime)
    validar_vecinas.csv    una fila por fichero
"""

from pathlib import Path

import numpy as np

from estructuras2d import distribucion_radial as dr
from estructuras2d import matriz as mt
from estructuras2d import vecinos as v
from estructuras2d.lectura import CLASES, leer_frames, listar_ficheros


RAIZ = Path(__file__).resolve().parents[2]
CARPETA_DATOS = RAIZ / "datos" / "HSSS_2D"
CARPETA_SALIDA = RAIZ / "resultados" / "validacion"

N_MAX = 8       # el histograma llega hasta N_MAX vecinas


def vecinas_ultimo_frame(info):
    """Número de vecinas de cada partícula en el último frame del fichero, con rc = FACTOR_RC * d1"""
    config = leer_frames(info.ruta, frames=[-1])[0]
    d1 = v.distancia_primera_vecina(config.posiciones, config.caja)
    vecinos = mt.buscar_vecinos_psi(config, d1)
    return vecinos.n_vecinas


def histograma(n_vecinas):
    """% de partículas con 0, 1, ..., N_MAX vecinas"""
    cuentas = np.bincount(n_vecinas, minlength=N_MAX + 1)
    if len(cuentas) > N_MAX + 1:
        raise ValueError(f"Hay partículas con más de {N_MAX} vecinas")
    return 100 * cuentas / len(n_vecinas)


def fila_fichero(info, n_vecinas):
    """Una fila del CSV: el fichero, su clase y sus vecinas"""
    fila = {
        "fichero": info.ruta.name,
        "etiqueta": info.etiqueta,
        "n_particulas": len(n_vecinas),
        "media": float(n_vecinas.mean()),
        "minimo": int(n_vecinas.min()),
        "maximo": int(n_vecinas.max()),
    }
    if info.etiqueta in dr.VECINAS_ESPERADAS:
        fila["esperadas"] = dr.VECINAS_ESPERADAS[info.etiqueta]
        fila["porcentaje_esperadas"] = float(100 * np.mean(n_vecinas == fila["esperadas"]))
    else:
        fila["esperadas"] = ""
        fila["porcentaje_esperadas"] = ""
    porcentajes = histograma(n_vecinas)
    for n in range(N_MAX + 1):
        fila[f"porcentaje_{n}"] = float(porcentajes[n])
    return fila


def tabla_clases(por_clase, lineas):
    """Vecinas por clase, con todas las partículas de la clase juntas"""
    lineas.append(f"Vecinas con rc = {v.FACTOR_RC} * d1 (último frame de cada fichero; todas las partículas de la clase)")
    cabecera = f"  {'clase':<8}  {'ficheros':>8}  {'media':>6}  {'mín':>3}  {'máx':>3}  {'esperadas':>9}  {'% con ellas':>11}"
    lineas.append(cabecera)
    for etiqueta, partes in por_clase.items():
        n_vecinas = np.concatenate(partes)
        if etiqueta in dr.VECINAS_ESPERADAS:
            esperadas = dr.VECINAS_ESPERADAS[etiqueta]
            porcentaje = f"{100 * np.mean(n_vecinas == esperadas):11.2f}"
        else:
            esperadas = "-"
            porcentaje = f"{'-':>11}"
        lineas.append(f"  {etiqueta:<8}  {len(partes):>8}  {n_vecinas.mean():6.3f}  {n_vecinas.min():>3}  "
                      f"{n_vecinas.max():>3}  {esperadas:>9}  {porcentaje}")
    lineas.append("")


def tabla_histograma(por_clase, lineas):
    """% de partículas con cada número de vecinas"""
    lineas.append("% de partículas con cada número de vecinas")
    cabecera = f"  {'clase':<8}"
    for n in range(N_MAX + 1):
        cabecera += f"  {n:>6}"
    lineas.append(cabecera)
    for etiqueta, partes in por_clase.items():
        porcentajes = histograma(np.concatenate(partes))
        linea = f"  {etiqueta:<8}"
        for n in range(N_MAX + 1):
            linea += f"  {porcentajes[n]:6.2f}"
        lineas.append(linea)
    lineas.append("")


def main():
    """Cuenta las vecinas del último frame de todos los ficheros y guarda las tablas"""
    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    infos = listar_ficheros(CARPETA_DATOS)
    por_clase = {}
    for etiqueta in CLASES.values():
        por_clase[etiqueta] = []
    filas = []
    for info in infos:
        n_vecinas = vecinas_ultimo_frame(info)
        por_clase[info.etiqueta].append(n_vecinas)
        filas.append(fila_fichero(info, n_vecinas))

    lineas = []
    tabla_clases(por_clase, lineas)
    tabla_histograma(por_clase, lineas)
    texto = "\n".join(lineas)
    print(texto)
    (CARPETA_SALIDA / "validar_vecinas.txt").write_text(texto + "\n", encoding="utf-8")
    mt.guardar_csv(CARPETA_SALIDA / "validar_vecinas.csv", filas)
    print(f"Guardado en {CARPETA_SALIDA}")


if __name__ == "__main__":
    main()
