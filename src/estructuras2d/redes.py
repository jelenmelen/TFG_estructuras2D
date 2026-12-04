"""
REDES 2D PERFECTAS PARA LAS PRUEBAS

Configuraciones de las que se sabe el resultado:
- Red cuadrada perfecta:  cada partícula con 4 vecinas a distancia a -> |psi_4| = 1
- Red hexagonal perfecta: cada partícula con 6 vecinas a distancia a -> |psi_6| = 1
Si el código no da eso, hay un error.
Las cajas se eligen para que la red encaje exactamente con las condiciones periódicas.

Se ejecuta en: CPU.
"""

import numpy as np

from .lectura import Configuracion
from .periodicidad import envolver


def red_cuadrada(n, a=1.0):
    """n x n partículas separadas a una distancia a.
        Caja (n*a, n*a)."""
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")       # índices de columna y fila de cada partícula
    indices = np.column_stack([i.ravel(), j.ravel()])       # ravel() convierte la matriz en un vector, column_stack apila las columnas
    pos = indices.astype(float) * a
    caja = np.array([n * a, n * a])

    return Configuracion(envolver(pos, caja), caja)


def red_hexagonal(nx, ny, a=1.0):
    """Red hexagonal (triangular): cada partícula con 6 vecinas a distancia a.
       Las filas están separadas a*sqrt(3)/2 y las impares se desplazan media distancia (a/2).
       ny debe ser par para que la red encaje en la caja periódica.
       Caja (nx*a, ny*a*sqrt(3)/2)."""
    if ny % 2 != 0:
        raise ValueError("ny debe ser par")

    altura_fila = a * np.sqrt(3) / 2                                    # altura de cada fila
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")     # índices de columna y fila de cada partícula
    x = i * a + (j % 2) * a / 2                                         # j % 2 vale 1 en las filas impares: se mueven a/2
    y = j * altura_fila
    pos = np.column_stack([x.ravel(), y.ravel()])
    caja = np.array([nx * a, ny * altura_fila])

    return Configuracion(envolver(pos, caja), caja)


def agitar(config, sigma, semilla=0):
    """Copia de la configuración con un ruido gaussiano de desviación sigma en cada coordenada.
        Imita la agitación térmica: la red deja de ser perfecta."""
    rng = np.random.default_rng(semilla)
    ruido = rng.normal(0.0, sigma, config.posiciones.shape)     # ruido gaussiano (N, 2)
    pos = envolver(config.posiciones + ruido, config.caja)      # mete las posiciones dentro de la caja

    return Configuracion(pos, config.caja.copy())               # nueva configuración; copy() para no compartir la caja con la original
