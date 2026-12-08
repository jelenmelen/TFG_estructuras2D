"""
PARÁMETROS DE ORDEN ORIENTACIONAL


Para cada partícula j y cada orden k:
    psi_k(j) = (1 / Nj) * suma de exp(i * k * theta_jl) sobre sus Nj vecinas

theta_jl es el ángulo del vector que va de j a su vecina l.
El módulo |psi_k(j)| está entre 0 y 1:
    - 1 si los enlaces tienen simetría de orden k (|psi_4| = 1 en una red cuadrada perfecta, |psi_6| = 1 en una hexagonal)
    - bajo si los enlaces están desordenados

Si una partícula no tiene vecinas (puede pasar con el radio de corte), su psi_k es NaN y no cuenta en las medias.

Cada configuración se resume con la media y la desviación típica de |psi_k(j)| y con el parámetro global Psi_k:
son 3 columnas por orden en la matriz.

Se ejecuta en: CPU y GPU (las funciones reciben xp = numpy o cupy).
"""

import numpy as np

ORDENES = (4, 5, 6, 12)     # órdenes k de psi


def psi_k(vecinos, k, xp=np):
    """Devuelve psi_k(j) de cada partícula: array complejo de forma (N,)
        vecinos: resultado de cualquier búsqueda de vecinos.py
        Sigue la precisión de los desplazamientos (complex64 con float32, complex128 con float64).
        Una partícula sin vecinas da NaN"""
    dx = vecinos.desplazamientos[:, :, 0]
    dy = vecinos.desplazamientos[:, :, 1]
    theta = xp.arctan2(dy, dx)                  # ángulo de cada enlace, (N, M)
    # el complejo sigue la precisión de entrada: complex64 si es float32, complex128 si es float64
    tipo_complejo = xp.result_type(theta.dtype, xp.complex64)
    unidad = xp.asarray(1j, dtype=tipo_complejo)
    terminos = xp.exp(unidad * (k * theta))
    terminos[~vecinos.mascara] = 0              # las casillas vacías (-1) no suman
    suma = terminos.sum(axis=1)                 # suma por partícula, (N,)
    n = vecinos.n_vecinas

    tiene = n > 0
    divisor = xp.where(tiene, n, 1)             # para no dividir entre 0
    divisor = divisor.astype(theta.dtype)       # entero -> real: si no, la división sube a complex128
    nan = xp.asarray(xp.nan, dtype=tipo_complejo)
    return xp.where(tiene, suma / divisor, nan)


def psi_global(psi, xp=np):
    """Parámetro global del sistema: Psi_k = |media de psi_k(j)|
        Se ignoran las partículas sin vecinas (NaN)"""
    return float(xp.abs(xp.nanmean(psi)))


def resumir(vecinos, ordenes=ORDENES, xp=np):
    """Resumen de una configuración para cada orden -> media, desviación típica de |psi_k(j)| y parámetro global Psi_k
        Devuelve un diccionario con el nombre de cada columna:
        {"psi4_media": ..., "psi4_std": ..., "psi4_global": ..., "psi5_media": ..., ...}"""
    valores = []
    for k in ordenes:
        psi = psi_k(vecinos, k, xp)
        modulo = xp.abs(psi)
        valores.append(xp.nanmean(modulo))
        valores.append(xp.nanstd(modulo))
        valores.append(xp.abs(xp.nanmean(psi)))
    valores = xp.stack(valores).tolist()        # se pasan a la CPU una sola vez

    fila = {}
    for i in range(len(ordenes)):
        k = ordenes[i]
        fila[f"psi{k}_media"] = valores[3 * i]
        fila[f"psi{k}_std"] = valores[3 * i + 1]
        fila[f"psi{k}_global"] = valores[3 * i + 2]
    return fila
