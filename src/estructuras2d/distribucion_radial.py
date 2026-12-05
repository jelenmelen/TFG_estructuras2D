"""
FUNCIÓN DE DISTRIBUCIÓN RADIAL g(r) Y COMPROBACIÓN DEL RADIO DE CORTE (solo CPU)

g(r) compara cuántas partículas hay a distancia r de una dada con las que habría si estuvieran al azar:
    g = 1 si están al azar
    g > 1 en una capa de vecinas
    g = 0 en un hueco entre capas
Las distancias se miden en unidades de d1 (distancia media a la vecina más próxima del frame).

Se ejecuta en: CPU.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import vecinos as v

R_MAX = 3.0             # distancia máxima, en unidades de d1
INTERVALO = 0.01        # anchura de cada intervalo, en unidades de d1
SUAVIZADO = 1.5         # desviación del filtro gaussiano (quita el ruido), en intervalos.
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
    pares, _ = np.histogram(distancias, bordes)         # cuántas distancias caen en cada intervalo

    densidad = n / (config.caja[0] * config.caja[1])            # partículas por unidad de área
    area = np.pi * (bordes[1:]**2 - bordes[:-1]**2) * d1**2     # área de cada anillo
    g = pares / (n * densidad * area)
    r = (bordes[1:] + bordes[:-1]) / 2      # centro de cada intervalo
    return r, g


def suavizar(g):
    """Suaviza g(r) para que el ruido de cada intervalo no cambie los picos y el mínimo"""
    return gaussian_filter1d(g, SUAVIZADO)


def primer_minimo(r, g):
    """Posición (en unidades de d1) y altura del mínimo entre el primer pico y el segundo.
        Se usa g suavizada, también para la altura. La posición es la mediana de los puntos que están a
        menos de TOLERANCIA del mínimo: en un hueco ancho (g = 0) es su centro.
        En HEX la segunda capa (hacia 1.8) queda fuera de SEGUNDO_PICO: el resultado es el centro de la parte del
        hueco que llega hasta el final de esa zona"""
    g = suavizar(g)
    antes = r < FIN_PRIMER_PICO
    g_antes = np.where(antes, g, -1)        # fuera de la zona del primer pico, pone -1 para que no se considere
    i_pico1 = np.argmax(g_antes)            # posición del máximo = primer pico
    zona = (r >= SEGUNDO_PICO[0]) & (r <= SEGUNDO_PICO[1])
    g_zona = np.where(zona, g, -1)
    i_pico2 = np.argmax(g_zona)
    tramo = g[i_pico1:i_pico2 + 1]          # la curva entre los dos picos
    altura = tramo.min()                    # lo más bajo entre los dos picos
    cercanos, = np.nonzero(tramo <= altura + TOLERANCIA)
    centro = int(np.median(cercanos))
    i = i_pico1 + centro
    return float(r[i]), float(altura)


def valor_en(r, g, x):
    """g (suavizada) en r = x, interpolando entre los dos intervalos vecinos"""
    g = suavizar(g)
    return float(np.interp(x, r, g))


def porcentaje_esperadas(config, factores, esperadas):
    """% de partículas con el número de vecinas esperado, para cada factor (rc = factor * d1)"""
    d1 = v.distancia_primera_vecina(config.posiciones, config.caja)
    # una sola búsqueda con el radio más grande
    vecinos = v.radio_kdtree(config.posiciones, config.caja, max(factores) * d1 * 1.001)
    porcentajes = np.zeros(len(factores))
    for i in range(len(factores)):
        dentro = vecinos.mascara & (vecinos.distancias < factores[i] * d1)
        n_vecinas = dentro.sum(axis=1)
        porcentajes[i] = 100 * np.mean(n_vecinas == esperadas)
    return porcentajes


def sobrantes_y_perdidas(n_vecinas, nj):
    """Con nj vecinas fijas: % de las elegidas que están fuera de rc y % de las de dentro de rc que no se eligen.
        n_vecinas: vecinas de cada partícula con el radio de corte, (N,)
        Cada porcentaje es respecto a su total: las nj * N elegidas y las que hay dentro de rc"""
    sobran = np.maximum(nj - n_vecinas, 0).sum()        # si nj > las que hay, la diferencia sobra
    faltan = np.maximum(n_vecinas - nj, 0).sum()        # si nj < las que hay, la diferencia falta
    elegidas = nj * len(n_vecinas)
    dentro = n_vecinas.sum()
    porcentaje_sobran = 100 * sobran / elegidas
    porcentaje_faltan = 100 * faltan / dentro
    return porcentaje_sobran, porcentaje_faltan


def _claves(vecinos):
    """Un número distinto para cada pareja (i, j)"""
    n = len(vecinos.indices)
    i, columna = np.nonzero(vecinos.mascara)
    return i * n + vecinos.indices[i, columna]


def porcentaje_cambian(antes, despues):
    """% de partículas que tienen alguna vecina distinta en las dos búsquedas"""
    n = len(antes.indices)
    distintas = np.setxor1d(_claves(antes), _claves(despues))       # parejas que están solo en una de las dos búsquedas
    particulas = np.unique(distintas // n)                          # a qué partículas pertenecen esas parejas
    return 100 * len(particulas) / n
