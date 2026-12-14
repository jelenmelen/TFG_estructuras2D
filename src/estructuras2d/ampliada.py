"""
CONJUNTO AMPLIADO DE CARACTERÍSTICAS (candidatas para la selección; decisión 9 de docs/DECISIONES.md)

No sustituye a la matriz base de 26 columnas (matriz.py): es otra matriz, una fila por frame, con más candidatas:
    - psi_k con varios radios de corte (FACTORES_RC) y más órdenes (ORDENES_AMPLIADOS). De |psi_k(j)|: media,
      desviación, global y percentiles (PERCENTILES)
    - Hu con varios radios del parche (RADIOS_PARCHE, P = 32). De cada invariante tras el logaritmo con signo: media,
      desviación y los mismos percentiles
    - histograma de |psi6(j)| con rc = 1,3 * d1: fracción de partículas en cada tramo (TRAMOS_HISTOGRAMA en [0, 1])
Las partículas sin vecinas (psi = NaN) no cuentan en los estadísticos de psi ni en el histograma.

Se ejecuta en: CPU.
"""

import numpy as np

from . import clasificacion as cl
from . import matriz as mt
from . import momentos_hu as mh
from . import parametros_orden as po
from . import vecinos as v

FACTORES_RC = (1.25, 1.3, 1.4)              # rc = factor * d1 (los de la comprobación con g(r), decisión 1)
ORDENES_AMPLIADOS = (3, 4, 5, 6, 7, 8, 10, 12)
RADIOS_PARCHE = (1.5, 2.5, 3.5)             # R, en unidades de d1 (los de la sensibilidad de Hu, decisión 2)
PERCENTILES = (10, 25, 50, 75, 90)
TRAMOS_HISTOGRAMA = 10
ORDEN_HISTOGRAMA = 6


def _estadisticos_psi():
    """Nombres de los estadísticos de |psi_k|, en orden"""
    nombres = ["media", "std", "global"]
    for q in PERCENTILES:
        nombres.append(f"p{q}")
    return nombres


def _estadisticos_hu():
    """Nombres de los estadísticos de cada invariante de Hu, en orden"""
    nombres = ["media", "std"]
    for q in PERCENTILES:
        nombres.append(f"p{q}")
    return nombres


def nombre_psi(k, factor, estadistico):
    """Nombre de una columna de psi: p. ej. psi6_rc1.30_p25"""
    return f"psi{k}_rc{factor:.2f}_{estadistico}"


def nombre_hu(i, radio, estadistico):
    """Nombre de una columna de Hu (i de 1 a 7): p. ej. hu3_R2.5_std"""
    return f"hu{i}_R{radio:.1f}_{estadistico}"


def nombre_tramo(b):
    """Nombre de una columna del histograma (b de 0 a TRAMOS_HISTOGRAMA - 1): p. ej. hist_psi6_07"""
    return f"hist_psi{ORDEN_HISTOGRAMA}_{b:02d}"


def nombres_ampliados():
    """Nombres de todas las columnas del conjunto ampliado, en el orden en que se guardan"""
    nombres = []
    for factor in FACTORES_RC:
        for k in ORDENES_AMPLIADOS:
            for estadistico in _estadisticos_psi():
                nombres.append(nombre_psi(k, factor, estadistico))
    for radio in RADIOS_PARCHE:
        for i in range(1, mh.N_HU + 1):
            for estadistico in _estadisticos_hu():
                nombres.append(nombre_hu(i, radio, estadistico))
    for b in range(TRAMOS_HISTOGRAMA):
        nombres.append(nombre_tramo(b))
    return nombres


def resumir_psi_ampliado(vecinos, factor, ordenes=ORDENES_AMPLIADOS):
    """Estadísticos de |psi_k(j)| de cada orden con unas vecinas (las de radio factor * d1)
        Devuelve un diccionario {nombre de columna: valor}"""
    fila = {}
    for k in ordenes:
        psi = po.psi_k(vecinos, k)
        modulo = np.abs(psi)
        fila[nombre_psi(k, factor, "media")] = float(np.nanmean(modulo))
        fila[nombre_psi(k, factor, "std")] = float(np.nanstd(modulo))
        fila[nombre_psi(k, factor, "global")] = po.psi_global(psi)
        percentiles = np.nanpercentile(modulo, PERCENTILES)
        for q, valor in zip(PERCENTILES, percentiles):
            fila[nombre_psi(k, factor, f"p{q}")] = float(valor)
    return fila


def resumir_hu_ampliado(vecinos, d1, radio):
    """Estadísticos de los 7 invariantes de Hu (tras el logaritmo con signo) con el parche de radio radio * d1
        vecinos: las de una búsqueda con ese radio. Devuelve un diccionario {nombre de columna: valor}"""
    valores = mh.valores_hu(vecinos, d1, radio_parche=radio)       # (N, 7)
    medias = np.mean(valores, axis=0)
    desviaciones = np.std(valores, axis=0)
    percentiles = np.percentile(valores, PERCENTILES, axis=0)       # (n_percentiles, 7)
    fila = {}
    for i in range(mh.N_HU):
        fila[nombre_hu(i + 1, radio, "media")] = float(medias[i])
        fila[nombre_hu(i + 1, radio, "std")] = float(desviaciones[i])
        for n in range(len(PERCENTILES)):
            fila[nombre_hu(i + 1, radio, f"p{PERCENTILES[n]}")] = float(percentiles[n, i])
    return fila


def histograma_psi6(vecinos):
    """Fracción de partículas (de las que tienen vecinas) en cada tramo de |psi6| en [0, 1]
        Devuelve un diccionario {nombre de columna: fracción}; las fracciones suman 1 (0 si ninguna tiene vecinas)"""
    modulo = np.abs(po.psi_k(vecinos, ORDEN_HISTOGRAMA))
    modulo = modulo[~np.isnan(modulo)]
    modulo = np.minimum(modulo, 1.0)       # el redondeo puede dar 1 + 1e-16, que se saldría del último tramo
    cuentas, _ = np.histogram(modulo, bins=TRAMOS_HISTOGRAMA, range=(0.0, 1.0))
    fracciones = cuentas / max(len(modulo), 1)
    fila = {}
    for b in range(TRAMOS_HISTOGRAMA):
        fila[nombre_tramo(b)] = float(fracciones[b])
    return fila


def calcular_fila_ampliada(config):
    """Todas las columnas del conjunto ampliado de una configuración (diccionario {nombre: valor})
        El árbol k-d se construye una vez y lo usan d1 y todas las búsquedas"""
    arbol = v.crear_arbol(config.posiciones, config.caja)
    d1 = v.distancia_primera_vecina(config.posiciones, config.caja, arbol=arbol)
    fila = {}
    for factor in FACTORES_RC:
        vecinos = mt.buscar_vecinos_psi(config, d1, factor_rc=factor, arbol=arbol)
        fila.update(resumir_psi_ampliado(vecinos, factor))
    # el histograma, con el radio de corte del TFG (una búsqueda más, aunque esté en FACTORES_RC)
    histograma = histograma_psi6(mt.buscar_vecinos_psi(config, d1, arbol=arbol))
    for radio in RADIOS_PARCHE:
        vecinos = mt.buscar_vecinos_parche(config, d1, radio_parche=radio, arbol=arbol)
        fila.update(resumir_hu_ampliado(vecinos, d1, radio))
    fila.update(histograma)
    return fila


def columnas_base():
    """Parejas (nombre en la matriz base, nombre en el conjunto ampliado) de las columnas que están en los dos"""
    parejas = []
    for k in po.ORDENES:
        for estadistico in ("media", "std", "global"):
            parejas.append((f"psi{k}_{estadistico}", nombre_psi(k, v.FACTOR_RC, estadistico)))
    for i in range(1, mh.N_HU + 1):
        for estadistico in ("media", "std"):
            parejas.append((f"hu{i}_{estadistico}", nombre_hu(i, mh.RADIO_PARCHE, estadistico)))
    return parejas


def leer_matriz_ampliada(ruta):
    """Lee matriz_ampliada.csv (como clasificacion.leer_matriz, con las columnas del conjunto ampliado)"""
    return cl.leer_matriz(ruta, nombres_ampliados())
