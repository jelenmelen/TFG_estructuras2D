"""
FUNCIÓN DE DISTRIBUCIÓN RADIAL g(r) Y COMPROBACIÓN DEL RADIO DE CORTE (solo CPU)

g(r) compara cuántas partículas hay a distancia r de una dada con las que habría si estuvieran al azar:
    g = 1 si están al azar, g > 1 en una capa de vecinas y g = 0 en un hueco entre capas
Las distancias se miden en unidades de d1 (distancia media a la vecina más próxima del frame).
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import vecinos as v

R_MAX = 3.0             # distancia máxima, en unidades de d1
INTERVALO = 0.01        # anchura de cada intervalo, en unidades de d1
SUAVIZADO = 1.5         # desviación del filtro gaussiano, en intervalos
HUECO = 0.02            # se considera hueco limpio si g baja de este valor
TOLERANCIA = 0.005      # g a menos de esto del mínimo se considera parte del mismo mínimo

# Zona donde está el segundo pico en SQ, H, SIGMA y el fluido. No llega más lejos
# porque después vienen otros huecos (en SQ, hacia 1.75)
SEGUNDO_PICO = (1.35, 1.65)
FIN_PRIMER_PICO = 1.25

VECINAS_ESPERADAS = {"SQ": 4, "H": 5, "SIGMA": 5, "HEX": 6}


def calcular_g_r(config):
    """g(r) de una configuración. Devuelve r (centro de cada intervalo, en unidades de d1) y g"""
    n = config.n_particulas
    d1 = v.distancia_primera_vecina(config.posiciones, config.caja)
    vecinos = v.radio_kdtree(config.posiciones, config.caja, R_MAX * d1)
    distancias = vecinos.distancias[vecinos.mascara] / d1

    n_intervalos = int(round(R_MAX / INTERVALO))
    bordes = np.linspace(0.0, R_MAX, n_intervalos + 1)
    pares, _ = np.histogram(distancias, bordes)

    densidad = n / (config.caja[0] * config.caja[1])
    area = np.pi * (bordes[1:]**2 - bordes[:-1]**2) * d1**2     # área de cada anillo
    g = pares / (n * densidad * area)
    r = (bordes[1:] + bordes[:-1]) / 2
    return r, g



def suavizar(g):
    """Suaviza g(r) para que el ruido de cada intervalo no cambie los picos y el mínimo"""
    return gaussian_filter1d(g, SUAVIZADO)



def primer_minimo(r, g):
    """Posición (en unidades de d1) y altura del mínimo entre el primer pico y el segundo
        Si el mínimo es ancho (un hueco con g = 0), se devuelve la posición de su centro"""
    g = suavizar(g)
    i_pico1 = np.argmax(np.where(r < FIN_PRIMER_PICO, g, -1))
    zona = (r >= SEGUNDO_PICO[0]) & (r <= SEGUNDO_PICO[1])
    i_pico2 = np.argmax(np.where(zona, g, -1))
    tramo = g[i_pico1:i_pico2 + 1]
    altura = tramo.min()
    cercanos = np.nonzero(tramo <= altura + TOLERANCIA)[0]
    i = i_pico1 + int(np.median(cercanos))
    return float(r[i]), float(altura)



def valor_en(r, g, x):
    """g (suavizada) en el intervalo más cercano a x"""
    return float(suavizar(g)[np.argmin(np.abs(r - x))])



def porcentaje_esperadas(config, factores, esperadas):
    """% de partículas con el número de vecinas esperado, para cada factor (rc = factor * d1)"""
    d1 = v.distancia_primera_vecina(config.posiciones, config.caja)
    vecinos = v.radio_kdtree(config.posiciones, config.caja, max(factores) * d1 * 1.001)
    porcentajes = np.zeros(len(factores))
    for i in range(len(factores)):
        dentro = vecinos.mascara & (vecinos.distancias < factores[i] * d1)
        n_vecinas = dentro.sum(axis=1)
        porcentajes[i] = 100 * np.mean(n_vecinas == esperadas)
    return porcentajes



def sobrantes_y_perdidas(n_vecinas, nj):
    """% de vecinas que sobran y que faltan con nj vecinas fijas, respecto a las que hay dentro de rc
        n_vecinas: vecinas de cada partícula con el radio de corte, (N,)"""
    sobran = np.maximum(nj - n_vecinas, 0).sum()
    faltan = np.maximum(n_vecinas - nj, 0).sum()
    return 100 * sobran / (nj * len(n_vecinas)), 100 * faltan / n_vecinas.sum()



def _claves(vecinos):
    """Un número distinto para cada pareja (i, j)"""
    n = len(vecinos.indices)
    i, columna = np.nonzero(vecinos.mascara)
    return i * n + vecinos.indices[i, columna]



def porcentaje_cambian(antes, despues):
    """% de partículas que tienen alguna vecina distinta en las dos búsquedas"""
    n = len(antes.indices)
    distintas = np.setxor1d(_claves(antes), _claves(despues))       # parejas que están solo en una
    return 100 * len(np.unique(distintas // n)) / n
