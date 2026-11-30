"""
CONDICIONES DE CONTORNO PERIÓDICAS

La caja de simulación se repite en "x" y en "y" como si el plano estuviera
cubierto por copias de la caja, una al lado de otra. Por eso:
    - envolver -> una partícula que sale por un lado entra por el contrario
    - convenio de imagen mínima -> la distancia entre dos partículas se mide hasta la
                                    copia más cercana de la caja
"""

import numpy as np


def envolver(posiciones, caja):
    """Mete las posiciones (N, 2) dentro de la caja [0, Lx) x [0, Ly).
        caja = (Lx, Ly). Ej. con L = 10: 23.2 -> 3.2, -0.5 -> 9.5"""
    pos = np.mod(posiciones, caja)  # resto de dividir entre L (broadcasting: Lx para x, Ly para y)
                                    # por redondeo, np.mod puede devolver justo L en lugar de un valor menor.
                                    # Como en una caja periódica L es equivalente a 0, se corrige a 0
    fuera = pos >= caja
    lados = np.broadcast_to(caja, pos.shape)    # repite caja en cada fila de pos
    pos[fuera] -= lados[fuera]
    return pos


def imagen_minima(desplazamientos, caja):
    """Cambia cada desplazamiento (dx, dy) por el más corto teniendo en cuenta
        las copias de la caja: dx -> dx - Lx * round(dx / Lx).
        Vale para arrays (2,), (N, 2) o (N, M, 2). Ej. con L = 10: 8 -> -2"""
    return desplazamientos - caja * np.round(desplazamientos / caja)
