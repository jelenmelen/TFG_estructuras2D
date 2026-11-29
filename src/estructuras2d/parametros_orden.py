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
"""

import numpy as np

ORDENES = (4, 5, 6, 12)     # parámetros de orden


def psi_k(vecinos, k):
    """Devuelve psi_k(j) de cada partícula: array complejo de forma (N,)
        Vecinos: resultado de cualquier búsqueda de vecinos.py"""
    dx = vecinos.desplazamientos[:, :, 0]
    dy = vecinos.desplazamientos[:, :, 1]
    theta = np.arctan2(dy, dx)                  # ángulo de cada enlace, (N, M)
    terminos = np.exp(1j * k * theta)
    terminos[~vecinos.mascara] = 0              # las casillas vacías (-1) no suman
    suma = terminos.sum(axis=1)                 # suma por partícula, (N,)
    n = vecinos.n_vecinas

    psi = np.full(len(n), np.nan + 0j)          # NaN por defecto
    tiene = n > 0
    psi[tiene] = suma[tiene] / n[tiene]         # solo se divide donde hay vecinas
    return psi



def psi_global(psi):
    """Parámetro global del sistema: Psi_k = |media de psi_k(j)|
        Se ignoran las partículas sin vecinas (NaN)"""
    return float(np.abs(np.nanmean(psi)))



def resumir(vecinos, ordenes=ORDENES):
    """Resumen de una configuración para cada orden -> media, desviación típica de |psi_k(j)| y parámetro global Psi_k
        Devuelve un diccionario con el nombre de cada columna:
        {"psi4_media": ..., "psi4_std": ..., "psi4_global": ..., "psi5_media": ..., ...}"""
    fila = {}
    for k in ordenes:
        psi = psi_k(vecinos, k)
        modulo = np.abs(psi)
        fila[f"psi{k}_media"] = float(np.nanmean(modulo))
        fila[f"psi{k}_std"] = float(np.nanstd(modulo))
        fila[f"psi{k}_global"] = psi_global(psi)
    return fila
