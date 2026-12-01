"""
MATRIZ DE CARACTERÍSTICAS (versión en CPU)

Una fila por frame:
    - información del frame (no entra al clasificador): fichero, frame, etiqueta, serie, presión, temperatura y N
    - 26 características: 12 de psi_k (media, desviación y global de 4 órdenes) y 14 de Hu (media y desviación de 7)

Aquí se hacen las dos búsquedas de vecinas, cada una con su radio (las usan también los transformadores):
    - buscar_vecinos_psi:    rc = FACTOR_RC * d1
    - buscar_vecinos_parche: R = RADIO_PARCHE * d1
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
from .lectura import leer_frames

HILOS = 1       # hilos de la búsqueda de vecinas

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


def buscar_vecinos_psi(config, d1):
    """Vecinas para psi_k: radio FACTOR_RC * d1"""
    return v.radio_kdtree(config.posiciones, config.caja, v.FACTOR_RC * d1, hilos=HILOS)


def buscar_vecinos_parche(config, d1):
    """Vecinas para los momentos de Hu: radio RADIO_PARCHE * d1"""
    return v.radio_kdtree(config.posiciones, config.caja, mh.RADIO_PARCHE * d1, hilos=HILOS)


def calcular_fila(config):
    """Características de una configuración y tiempo de cada etapa (en segundos)
        Devuelve dos diccionarios: características y tiempos"""
    tiempos = {}

    t0 = time.perf_counter()
    d1 = v.distancia_primera_vecina(config.posiciones, config.caja, HILOS)
    t1 = time.perf_counter()
    tiempos["t_d1"] = t1 - t0

    # parámetros de orden
    t0 = time.perf_counter()
    vecinos_psi = buscar_vecinos_psi(config, d1)
    t1 = time.perf_counter()
    tiempos["t_vecinos_psi"] = t1 - t0

    t0 = time.perf_counter()
    caracteristicas = po.resumir(vecinos_psi)
    t1 = time.perf_counter()
    tiempos["t_psi"] = t1 - t0

    # momentos de Hu
    t0 = time.perf_counter()
    vecinos_parche = buscar_vecinos_parche(config, d1)
    t1 = time.perf_counter()
    tiempos["t_vecinos_parche"] = t1 - t0

    t0 = time.perf_counter()
    imagenes = mh.imagenes_parche(vecinos_parche, d1)
    t1 = time.perf_counter()
    tiempos["t_imagenes"] = t1 - t0

    t0 = time.perf_counter()
    invariantes = mh.momentos_hu(imagenes)
    t1 = time.perf_counter()
    tiempos["t_momentos"] = t1 - t0

    t0 = time.perf_counter()
    valores = mh.log_con_signo(invariantes)
    caracteristicas.update(mh.resumir_valores(valores))
    t1 = time.perf_counter()
    tiempos["t_resumen_hu"] = t1 - t0

    return caracteristicas, tiempos


def generar_matriz(infos):
    """Calcula las filas de todos los frames de una lista de ficheros (InfoFichero)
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
            caracteristicas, tiempos_frame = calcular_fila(config)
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


def guardar_parametros(ruta, n_filas, t_lectura):
    """Guarda en un JSON los parámetros del cálculo y el entorno, para poder repetirlo"""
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
        "busqueda_hilos": HILOS,
        "t_lectura_total_s": t_lectura,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "cpu_modelo": _modelo_cpu(),
        "cpu_hilos_logicos": os.cpu_count(),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
    }
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(parametros, f, indent=4, ensure_ascii=False)
        f.write("\n")
