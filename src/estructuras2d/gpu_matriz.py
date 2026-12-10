"""
MATRIZ DE CARACTERÍSTICAS (versión en GPU)

Las mismas filas y columnas que matriz.py, calculadas en la GPU:
    - d1 y las dos búsquedas de vecinas con gpu_vecinos (listas de celdas), con los mismos radios que en CPU:
        buscar_vecinos_psi:    rc = FACTOR_RC * d1
        buscar_vecinos_parche: R = RADIO_PARCHE * d1
      Es el único punto de la GPU donde se buscan las dos (decisión 5 de DECISIONES.md)
    - psi_k y los momentos de Hu con xp = cupy, Hu por lotes de partículas

Precisión: float64 o float32 (las posiciones se pasan a ese tipo antes de copiarlas a la GPU).

Tiempos: la GPU trabaja de forma asíncrona, así que se sincroniza antes de tomar cada tiempo. En vez del t_arbol
de la CPU está t_copia (copiar las posiciones a la GPU). Con lotes, t_imagenes, t_momentos y t_resumen_hu suman
los de todos los lotes (el logaritmo de cada lote cuenta en t_resumen_hu, como en la CPU).

Se ejecuta en: GPU (CuPy).
"""

import time
from functools import partial

import cupy as cp
import numpy as np

from . import gpu_vecinos as gv
from . import matriz as mt
from . import momentos_hu as mh
from . import parametros_orden as po
from .lectura import leer_frames
from .vecinos import FACTOR_RC

LOTE = 65536        # partículas por lote de Hu: unos 2,5 GB en float64 (ver momentos_hu)


def _sincronizar():
    """Espera a que la GPU termine todo lo pendiente (para que los tiempos sean reales)"""
    cp.cuda.Device().synchronize()


def buscar_vecinos_psi(posiciones, caja, d1, factor_rc=FACTOR_RC):
    """Vecinas para psi_k en la GPU: radio factor_rc * d1"""
    return gv.radio_celdas(posiciones, caja, factor_rc * d1)


def buscar_vecinos_parche(posiciones, caja, d1, radio_parche=mh.RADIO_PARCHE):
    """Vecinas para los momentos de Hu en la GPU: radio radio_parche * d1"""
    return gv.radio_celdas(posiciones, caja, radio_parche * d1)


def calcular_fila(config, tipo=np.float64, lote=LOTE, factor_rc=FACTOR_RC, radio_parche=mh.RADIO_PARCHE,
                  sigma=mh.SIGMA, margen=mh.MARGEN, pixeles=mh.PIXELES):
    """Características de una configuración y tiempo de cada etapa (en segundos), en la GPU
        - tipo: np.float64 o np.float32
        - lote: partículas por lote en los momentos de Hu
        - los demás parámetros, como en matriz.calcular_fila
        - Devuelve dos diccionarios: características (mismas columnas que en CPU) y tiempos"""
    if lote < 1:
        raise ValueError(f"lote = {lote} no vale: debe ser al menos 1")
    tiempos = {}

    _sincronizar()
    t0 = time.perf_counter()
    posiciones = cp.asarray(config.posiciones.astype(tipo))
    caja = config.caja.astype(tipo)
    _sincronizar()
    t1 = time.perf_counter()
    tiempos["t_copia"] = t1 - t0

    t0 = time.perf_counter()
    d1 = gv.distancia_primera_vecina(posiciones, caja)
    _sincronizar()
    t1 = time.perf_counter()
    tiempos["t_d1"] = t1 - t0

    # parámetros de orden
    t0 = time.perf_counter()
    vecinos_psi = buscar_vecinos_psi(posiciones, caja, d1, factor_rc)
    _sincronizar()
    t1 = time.perf_counter()
    tiempos["t_vecinos_psi"] = t1 - t0

    t0 = time.perf_counter()
    caracteristicas = po.resumir(vecinos_psi, xp=cp)
    _sincronizar()
    t1 = time.perf_counter()
    tiempos["t_psi"] = t1 - t0
    del vecinos_psi             # libera la memoria de la GPU antes de Hu

    # momentos de Hu
    t0 = time.perf_counter()
    vecinos_parche = buscar_vecinos_parche(posiciones, caja, d1, radio_parche)
    _sincronizar()
    t1 = time.perf_counter()
    tiempos["t_vecinos_parche"] = t1 - t0

    # por lotes: cada etapa se mide en cada lote y se suma
    n = len(posiciones)
    valores = cp.empty((n, mh.N_HU), dtype=tipo)
    tiempos["t_imagenes"] = 0.0
    tiempos["t_momentos"] = 0.0
    tiempos["t_resumen_hu"] = 0.0
    for inicio in range(0, n, lote):
        fin = min(inicio + lote, n)
        parte = mh.filas_lote(vecinos_parche, inicio, fin)

        t0 = time.perf_counter()
        imagenes = mh.imagenes_parche(parte, d1, radio_parche, sigma, margen, pixeles, xp=cp)  # comprueba el radio
        _sincronizar()
        t1 = time.perf_counter()
        tiempos["t_imagenes"] += t1 - t0

        t0 = time.perf_counter()
        invariantes = mh.momentos_hu(imagenes, xp=cp)
        _sincronizar()
        t1 = time.perf_counter()
        tiempos["t_momentos"] += t1 - t0

        t0 = time.perf_counter()
        valores[inicio:fin] = mh.log_con_signo(invariantes, xp=cp)
        _sincronizar()
        t1 = time.perf_counter()
        tiempos["t_resumen_hu"] += t1 - t0

    t0 = time.perf_counter()
    caracteristicas.update(mh.resumir_valores(valores, xp=cp))
    _sincronizar()
    t1 = time.perf_counter()
    tiempos["t_resumen_hu"] += t1 - t0

    return caracteristicas, tiempos


def generar_matriz(infos, tipo=np.float64, lote=LOTE):
    """Como matriz.generar_matriz, en la GPU. Antes se calcula una vez el primer frame sin guardarlo
        (calentamiento): así la compilación de los kernels y el arranque de cuBLAS no entran en los tiempos"""
    calcular = partial(calcular_fila, tipo=tipo, lote=lote)
    primero = leer_frames(infos[0].ruta, frames=[0])[0]
    calcular(primero)
    return mt.generar_matriz(infos, calcular)


def parametros_gpu(tipo, lote):
    """Campos del JSON de parámetros propios de la GPU (se añaden a los de matriz.guardar_parametros)"""
    propiedades = cp.cuda.runtime.getDeviceProperties(0)
    return {
        "tipo_dato": np.dtype(tipo).name,
        "busqueda_vecinos": "gpu_vecinos.radio_celdas",
        "busqueda_hilos": None,
        "d1": "gpu_vecinos.distancia_primera_vecina",
        "lote_hu": lote,
        "calentamiento": "primer frame calculado una vez sin guardar, antes de medir",
        "tiempos": "sincronizando la GPU en cada etapa; t_copia en lugar de t_arbol",
        "gpu_modelo": propiedades["name"].decode(),
        "cupy": cp.__version__,
        "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
        "cuda_driver": cp.cuda.runtime.driverGetVersion(),
    }


def memoria_gpu():
    """Diccionario {"gpu_memoria_pool_mb": memoria de la GPU reservada por el pool de memoria de CuPy, en MB}
        El pool guarda los bloques liberados para reutilizarlos, así que es (aproximadamente) el máximo usado hasta
        ahora. Se usa como columnas extra en escalabilidad.medir"""
    return {"gpu_memoria_pool_mb": cp.get_default_memory_pool().total_bytes() / 2**20}
