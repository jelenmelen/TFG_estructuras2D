"""
ESCALABILIDAD POR MOSAICO

Para medir cómo crece el tiempo con el número de partículas se repite un mismo frame real en un mosaico periódico de
m x m cajas (DECISIONES, apartado 4, "Fase de GPU"): con N = 2048 y m = 1 ... 32, de ~2k a ~2,1M partículas.
Es la misma estructura repetida, así que las características deben coincidir con las del frame original (m = 1)
salvo redondeo.
    - mosaico: las m x m copias desplazadas, en una caja m veces mayor
    - elegir_frame: el fichero de una clase con menor presión y temperatura (el mismo criterio que psi_un_frame.py)
    - medir: tiempos por etapa de cada m (un cálculo de calentamiento y varias repeticiones) y características
    - comparar_con_original: diferencia de las características de cada m con las de m = 1 (informativa)
    - guardar_medidas y texto_medidas: tablas de una configuración (tiempos, características y comprobación) y resumen
    - filas_caracteristicas y memoria_max_mb: filas de la tabla de características y pico de memoria del proceso
    - leer_escalabilidad: tiempos guardados, separados por m, para resumirlos con tiempos.resumir_tiempos
    - leer_comprobacion: la comprobación guardada, por m

Se ejecuta en: CPU.
"""

import csv
import resource

import numpy as np

from . import comparacion as cmp
from . import matriz as mt
from .lectura import Configuracion
from .periodicidad import envolver

M_MOSAICO = (1, 2, 4, 8, 16, 24, 32)
CLASES_MOSAICO = ("SIGMA", "FLUIDO")        # SIGMA por defecto; FLUIDO, opcional


def mosaico(config, m):
    """Mosaico m x m de una configuración: copias desplazadas (a·Lx, b·Ly) con a, b = 0 ... m-1, en una caja m·L
        Las primeras N partículas son las originales; la periodicidad de la caja nueva es la del frame repetido"""
    if m < 1:
        raise ValueError(f"m = {m} no vale: debe ser al menos 1")
    a, b = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    copias = np.column_stack([a.ravel(), b.ravel()])                   # (m², 2), la (0, 0) primero
    desplazamientos = copias * config.caja                             # (m², 2)
    posiciones = config.posiciones[None, :, :] + desplazamientos[:, None, :]   # (m², N, 2)
    caja = m * config.caja
    # por redondeo, una posición justo por debajo de L puede quedar en m·L: envolver la devuelve a 0
    posiciones = envolver(posiciones.reshape(-1, 2), caja)
    return Configuracion(posiciones, caja)


def elegir_frame(infos, clase):
    """Fichero de la clase con menor presión (si hay empate, menor temperatura), sin los de compresión
        Del fichero se usa el último frame. Error si no hay ninguno de esa clase"""
    elegido = None
    for info in infos:
        if info.etiqueta != clase:
            continue
        if info.ruta.name.count("-l") > 1:          # fichero de compresión (p12 -> p14): se salta
            continue
        if elegido is None or (info.presion, info.temperatura) < (elegido.presion, elegido.temperatura):
            elegido = info
    if elegido is None:
        raise ValueError(f"No hay ningún fichero de la clase {clase}")
    return elegido


def memoria_max_mb():
    """Pico de memoria del proceso hasta ahora, en MB (ru_maxrss viene en kB en Linux)"""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def medir(config, calcular, m_lista, repeticiones, extra=None):
    """Tiempos por etapa de la fila de la matriz con cada mosaico
        - calcular: función que da (características, tiempos) de una configuración (matriz.calcular_fila o la de GPU)
        - para cada m: un cálculo sin medir (calentamiento) y después repeticiones cálculos medidos
        - extra: función sin argumentos que da columnas que se añaden a cada fila (p. ej. la memoria de la GPU)
        Devuelve las filas de tiempos (m, n_particulas, repeticion, t_*, memoria_max_mb) y {m: características}
        de la primera repetición"""
    if repeticiones < 1:
        raise ValueError(f"repeticiones = {repeticiones} no vale: debe ser al menos 1")
    filas = []
    caracteristicas = {}
    for m in m_lista:
        grande = mosaico(config, m)
        calcular(grande)
        for r in range(repeticiones):
            valores, tiempos = calcular(grande)
            if r == 0:
                caracteristicas[m] = valores
            fila = {"m": m, "n_particulas": grande.n_particulas, "repeticion": r}
            fila.update(tiempos)
            fila["memoria_max_mb"] = memoria_max_mb()
            if extra is not None:
                fila.update(extra())
            filas.append(fila)
        del grande
    return filas, caracteristicas


def filas_caracteristicas(caracteristicas, n_original):
    """Filas de la tabla de características: m, n_particulas y las 26 columnas"""
    filas = []
    for m in sorted(caracteristicas):
        fila = {"m": m, "n_particulas": m * m * n_original}
        for nombre in mt.nombres_columnas():
            fila[nombre] = caracteristicas[m][nombre]
        filas.append(fila)
    return filas


def _vector(caracteristicas):
    """Las 26 características de un diccionario, como array en el orden de la matriz"""
    nombres = mt.nombres_columnas()
    vector = np.empty(len(nombres))
    for j in range(len(nombres)):
        vector[j] = caracteristicas[nombres[j]]
    return vector


def comparar_con_original(caracteristicas, tipo):
    """Diferencia de las características de cada m con las de m = 1 (que tiene que estar)
        tipo: "float64" o "float32", para contar los valores por encima de comparacion.TOLERANCIAS.
        Es informativa: en float32 la diferencia crece con m, porque las coordenadas llegan a ~32·L y las
        distancias pierden precisión. Devuelve una fila por m: diferencia máxima absoluta y relativa, la
        característica de la máxima absoluta y los valores por encima de la tolerancia"""
    if 1 not in caracteristicas:
        raise ValueError("Hacen falta las características de m = 1 (el frame original)")
    original = _vector(caracteristicas[1])
    filas = []
    for m in sorted(caracteristicas):
        diferencias = cmp.diferencias(original[None, :], _vector(caracteristicas[m])[None, :], tipo)
        peor = diferencias[0]
        rel_max = 0.0
        fuera = 0
        for fila in diferencias:
            rel_max = max(rel_max, fila["rel_max"])
            fuera += fila["fuera_de_tolerancia"]
            if fila["abs_max"] > peor["abs_max"]:
                peor = fila
        filas.append({
            "m": m,
            "tipo": tipo,
            "abs_max": peor["abs_max"],
            "rel_max": rel_max,
            "caracteristica_abs_max": peor["caracteristica"],
            "por_encima_de_tolerancia": fuera,
        })
    return filas


def leer_escalabilidad(ruta):
    """Lee una tabla de tiempos de medir. Devuelve {m: (n_particulas, {etapa: array con las repeticiones})}"""
    por_m = {}
    with open(ruta, newline="", encoding="utf-8") as f:
        lector = csv.DictReader(f)
        etapas = []
        for nombre in lector.fieldnames:
            if nombre.startswith("t_"):
                etapas.append(nombre)
        for fila in lector:
            m = int(fila["m"])
            if m not in por_m:
                tiempos = {}
                for etapa in etapas:
                    tiempos[etapa] = []
                por_m[m] = (int(fila["n_particulas"]), tiempos)
            for etapa in etapas:
                por_m[m][1][etapa].append(float(fila[etapa]))

    for m in por_m:
        tiempos = por_m[m][1]
        for etapa in tiempos:
            tiempos[etapa] = np.array(tiempos[etapa])
    return por_m


def leer_comprobacion(ruta):
    """Lee la tabla de comparar_con_original guardada: {m: fila}"""
    por_m = {}
    with open(ruta, newline="", encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            por_m[int(fila["m"])] = {
                "abs_max": float(fila["abs_max"]),
                "rel_max": float(fila["rel_max"]),
                "caracteristica_abs_max": fila["caracteristica_abs_max"],
                "por_encima_de_tolerancia": int(fila["por_encima_de_tolerancia"]),
            }
    return por_m


def guardar_medidas(carpeta, base, filas, caracteristicas, n_original, tipo):
    """Guarda en carpeta las tablas de una configuración y devuelve la comprobación frente a m = 1
        <base>.csv (tiempos), <base>_caracteristicas.csv y <base>_comprobacion.csv"""
    carpeta.mkdir(parents=True, exist_ok=True)
    mt.guardar_csv(carpeta / f"{base}.csv", filas)
    mt.guardar_csv(carpeta / f"{base}_caracteristicas.csv", filas_caracteristicas(caracteristicas, n_original))
    comprobacion = comparar_con_original(caracteristicas, tipo)
    mt.guardar_csv(carpeta / f"{base}_comprobacion.csv", comprobacion)
    return comprobacion


def texto_medidas(filas, comprobacion):
    """Resumen de una configuración: por m, N, mediana del tiempo total por frame, pico de memoria y diferencia
        máxima con m = 1"""
    diferencia = {}
    for fila in comprobacion:
        diferencia[fila["m"]] = fila
    totales = {}
    memoria = {}
    n_particulas = {}
    for fila in filas:
        m = fila["m"]
        total = 0.0
        for nombre in fila:
            if nombre.startswith("t_"):
                total += fila[nombre]
        if m not in totales:
            totales[m] = []
        totales[m].append(total)
        memoria[m] = fila["memoria_max_mb"]
        n_particulas[m] = fila["n_particulas"]

    lineas = []
    lineas.append(f"  {'m':>3}  {'N':>9}  {'total, mediana (ms)':>19}  {'memoria máx. (MB)':>17}  "
                  f"{'dif. abs. máx. con m = 1':>24}  {'por encima de tol.':>18}")
    for m in totales:
        mediana = 1000 * float(np.median(totales[m]))
        lineas.append(f"  {m:>3}  {n_particulas[m]:>9}  {mediana:>19.2f}  {memoria[m]:>17.0f}  "
                      f"{diferencia[m]['abs_max']:>24.2e}  {diferencia[m]['por_encima_de_tolerancia']:>18}")
    return "\n".join(lineas)
