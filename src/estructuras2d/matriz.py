"""
MATRIZ DE CARACTERÍSTICAS (versión en CPU)

Una fila por frame:
    - información del frame (no entra al clasificador): fichero, frame, etiqueta, serie, presión, temperatura y N
    - 26 características: 12 de psi_k (media, desviación y global de 4 órdenes) y 14 de Hu (media y desviación de 7)

Aquí se hacen las dos búsquedas de vecinas, cada una con su radio (las usan también los transformadores):
    - buscar_vecinos_psi:    rc = FACTOR_RC * d1
    - buscar_vecinos_parche: R = RADIO_PARCHE * d1
En calcular_fila el árbol k-d se construye una sola vez, y lo usan d1 y (con radio_kdtree) las dos búsquedas.

Se ejecuta en: CPU.
"""

import csv
import json
import os
import platform
import time
from datetime import date

import numpy as np
import scipy

from . import momentos_hu as mh
from . import parametros_orden as po
from . import vecinos as v
from .lectura import CLASES, leer_frames

HILOS = 1       # hilos de cKDTree por defecto (d1 y búsquedas; calcular_fila recibe hilos)

COLUMNAS_INFO = ("fichero", "frame", "etiqueta", "serie", "presion", "temperatura", "n_particulas")


def nombres_psi():
    """Nombres de las 12 características de psi_k"""
    nombres = []
    for k in po.ORDENES:
        nombres.append(f"psi{k}_media")
        nombres.append(f"psi{k}_std")
        nombres.append(f"psi{k}_global")
    return nombres


def nombres_hu():
    """Nombres de las 14 características de Hu"""
    nombres = []
    for i in range(mh.N_HU):
        nombres.append(f"hu{i + 1}_media")
        nombres.append(f"hu{i + 1}_std")
    return nombres


def nombres_columnas():
    """Nombres de las 26 características, en el orden en que se guardan"""
    return nombres_psi() + nombres_hu()


def _buscar(config, rc, buscar, arbol, hilos):
    """Búsqueda por radio con cualquier método. El árbol y los hilos solo valen para radio_kdtree"""
    if buscar is v.radio_kdtree:
        return buscar(config.posiciones, config.caja, rc, hilos=hilos, arbol=arbol)
    return buscar(config.posiciones, config.caja, rc)


def buscar_vecinos_psi(config, d1, factor_rc=v.FACTOR_RC, buscar=v.radio_kdtree, arbol=None, hilos=HILOS):
    """Vecinas para psi_k: radio factor_rc * d1
        buscar: función de búsqueda por radio de vecinos.py; arbol e hilos, como en vecinos.radio_kdtree
        (en la matriz, hilos >= 1: nunca -1, que usaría todos los núcleos del nodo)"""
    return _buscar(config, factor_rc * d1, buscar, arbol, hilos)


def buscar_vecinos_parche(config, d1, radio_parche=mh.RADIO_PARCHE, buscar=v.radio_kdtree, arbol=None,
                          hilos=HILOS):
    """Vecinas para los momentos de Hu: radio radio_parche * d1 (buscar, arbol e hilos, como en buscar_vecinos_psi)"""
    return _buscar(config, radio_parche * d1, buscar, arbol, hilos)


def calcular_fila(config, factor_rc=v.FACTOR_RC, radio_parche=mh.RADIO_PARCHE, sigma=mh.SIGMA, margen=mh.MARGEN,
                  pixeles=mh.PIXELES, buscar=v.radio_kdtree, hilos=HILOS, lote=None):
    """Características de una configuración y tiempo de cada etapa (en segundos)
        - factor_rc: rc = factor_rc * d1
        - radio_parche, sigma, margen y pixeles: los de momentos_hu.imagenes_parche
        - buscar: función de búsqueda por radio de vecinos.py. d1 se calcula siempre con cKDTree
        - hilos: los de cKDTree en d1 y en las búsquedas (>= 1; nunca -1, que usaría todos los núcleos del nodo)
        - lote: partículas por lote en los momentos de Hu (None = todas de una vez). Con lotes, t_imagenes,
          t_momentos y t_resumen_hu suman los de todos los lotes, como en gpu_matriz
        - Devuelve dos diccionarios: características y tiempos"""
    if hilos < 1:
        raise ValueError(f"hilos debe ser al menos 1 (es {hilos})")
    if lote is not None and lote < 1:
        raise ValueError(f"lote = {lote} no vale: debe ser al menos 1 (o None)")
    tiempos = {}

    t0 = time.perf_counter()
    arbol = v.crear_arbol(config.posiciones, config.caja)
    t1 = time.perf_counter()
    tiempos["t_arbol"] = t1 - t0

    t0 = time.perf_counter()
    d1 = v.distancia_primera_vecina(config.posiciones, config.caja, hilos, arbol)
    t1 = time.perf_counter()
    tiempos["t_d1"] = t1 - t0

    # parámetros de orden
    t0 = time.perf_counter()
    vecinos_psi = buscar_vecinos_psi(config, d1, factor_rc, buscar, arbol, hilos)
    t1 = time.perf_counter()
    tiempos["t_vecinos_psi"] = t1 - t0

    t0 = time.perf_counter()
    caracteristicas = po.resumir(vecinos_psi)
    t1 = time.perf_counter()
    tiempos["t_psi"] = t1 - t0

    # momentos de Hu
    t0 = time.perf_counter()
    vecinos_parche = buscar_vecinos_parche(config, d1, radio_parche, buscar, arbol, hilos)
    t1 = time.perf_counter()
    tiempos["t_vecinos_parche"] = t1 - t0

    # por lotes: cada etapa se mide en cada lote y se suma (sin lote, un solo lote con todas las partículas)
    n = config.n_particulas
    if lote is None:
        lote = max(n, 1)
    valores = np.empty((n, mh.N_HU))
    tiempos["t_imagenes"] = 0.0
    tiempos["t_momentos"] = 0.0
    tiempos["t_resumen_hu"] = 0.0
    for inicio in range(0, n, lote):
        fin = min(inicio + lote, n)
        parte = mh.filas_lote(vecinos_parche, inicio, fin)

        t0 = time.perf_counter()
        imagenes = mh.imagenes_parche(parte, d1, radio_parche, sigma, margen, pixeles)     # comprueba el radio
        t1 = time.perf_counter()
        tiempos["t_imagenes"] += t1 - t0

        t0 = time.perf_counter()
        invariantes = mh.momentos_hu(imagenes)
        t1 = time.perf_counter()
        tiempos["t_momentos"] += t1 - t0

        t0 = time.perf_counter()
        valores[inicio:fin] = mh.log_con_signo(invariantes)
        t1 = time.perf_counter()
        tiempos["t_resumen_hu"] += t1 - t0
        del imagenes            # libera la memoria del lote antes del siguiente

    t0 = time.perf_counter()
    caracteristicas.update(mh.resumir_valores(valores))
    t1 = time.perf_counter()
    tiempos["t_resumen_hu"] += t1 - t0

    return caracteristicas, tiempos


def generar_matriz(infos, calcular=calcular_fila):
    """Calcula las filas de todos los frames de una lista de ficheros (InfoFichero)
        calcular: función que da (características, tiempos) de una configuración (la de GPU, en gpu_matriz)
        Devuelve las filas, los tiempos por frame y el tiempo total de lectura (en segundos)"""
    filas = []
    tiempos = []
    t_lectura = 0.0
    for info in infos:
        t0 = time.perf_counter()
        frames = leer_frames(info.ruta)
        t1 = time.perf_counter()
        t_lectura += t1 - t0

        for n_frame, config in enumerate(frames):
            caracteristicas, tiempos_frame = calcular(config)
            fila = {
                "fichero": info.ruta.name,
                "frame": n_frame,
                "etiqueta": info.etiqueta,
                "serie": info.serie,
                "presion": info.presion,
                "temperatura": info.temperatura,
                "n_particulas": config.n_particulas,
            }
            fila.update(caracteristicas)
            filas.append(fila)

            fila_tiempos = {"fichero": info.ruta.name, "frame": n_frame}
            fila_tiempos.update(tiempos_frame)
            tiempos.append(fila_tiempos)
    return filas, tiempos, t_lectura


def guardar_csv(ruta, filas):
    """Guarda una lista de diccionarios como tabla (los números, sin redondear)"""
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        escritor.writeheader()
        escritor.writerows(filas)


def _modelo_cpu():
    """Modelo de la CPU (solo en Linux; si no se sabe, None)"""
    modelo = None
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for linea in f:
                if linea.startswith("model name"):
                    modelo = linea.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return modelo


def guardar_parametros(ruta, n_filas, t_lectura, extra=None, hilos=HILOS):
    """Guarda en un JSON los parámetros del cálculo y el entorno, para poder repetirlo
        extra: diccionario con campos que se añaden o sustituyen (los de la GPU, en gpu_matriz)
        hilos: los de cKDTree con los que se calculó la matriz"""
    parametros = {
        "fecha": date.today().isoformat(),
        "n_filas": n_filas,
        "n_caracteristicas": len(nombres_columnas()),
        "factor_rc": v.FACTOR_RC,
        "ordenes_psi": list(po.ORDENES),
        "radio_parche_d1": mh.RADIO_PARCHE,
        "sigma_d1": mh.SIGMA,
        "margen_sigma": mh.MARGEN,
        "pixeles": mh.PIXELES,
        "epsilon": mh.EPSILON,
        "tipo_dato": np.dtype(v.TIPO).name,
        "busqueda_vecinos": v.radio_kdtree.__name__,
        "busqueda_hilos": hilos,
        "t_lectura_total_s": t_lectura,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "cpu_modelo": _modelo_cpu(),
        "cpu_hilos_logicos": os.cpu_count(),
        "SLURM_CPUS_PER_TASK": os.environ.get("SLURM_CPUS_PER_TASK"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
    }
    if extra is not None:
        parametros.update(extra)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(parametros, f, indent=4, ensure_ascii=False)
        f.write("\n")


def contar_no_finitos(filas):
    """Número de características que son NaN o infinito"""
    total = 0
    for fila in filas:
        for nombre in nombres_columnas():
            if not np.isfinite(fila[nombre]):
                total += 1
    return total


def texto_resumen(filas, tiempos, t_lectura):
    """Resumen de la matriz: frames por clase, valores no finitos y tiempo medio y total de cada etapa"""
    lineas = []
    lineas.append(f"Matriz: {len(filas)} filas, {len(COLUMNAS_INFO)} columnas de información "
                  f"y {len(nombres_columnas())} características")
    for etiqueta in CLASES.values():
        n = 0
        for fila in filas:
            if fila["etiqueta"] == etiqueta:
                n += 1
        lineas.append(f"  {etiqueta:<8} {n:>5} frames")
    lineas.append(f"  valores NaN o infinitos: {contar_no_finitos(filas)}")
    lineas.append("")
    lineas.append("Tiempos por etapa (cada frame se calcula una vez)")
    lineas.append(f"  {'etapa':<18}  {'media (ms)':>10}  {'total (s)':>10}")

    total = 0.0
    for etapa in tiempos[0]:
        if not etapa.startswith("t_"):
            continue
        suma = 0.0
        for fila in tiempos:
            suma += fila[etapa]
        total += suma
        lineas.append(f"  {etapa:<18}  {1000 * suma / len(tiempos):>10.2f}  {suma:>10.2f}")
    lineas.append(f"  {'total':<18}  {1000 * total / len(tiempos):>10.2f}  {total:>10.2f}")
    lineas.append(f"  {'lectura (aparte)':<18}  {'':>10}  {t_lectura:>10.2f}")
    return "\n".join(lineas)
