"""
COMPARACIÓN DE LA MATRIZ DE CPU CON LA DE GPU

    - alinear: empareja los frames de las dos matrices por (fichero, frame)
    - diferencias: por característica, diferencia absoluta y relativa (máxima y mediana) y frames fuera de tolerancia
    - leer_predicciones y comparar_predicciones: si la clasificación con la matriz de GPU da lo mismo que con la de CPU
    - clasificar_y_comparar: la misma validación que clasificar.py, con la matriz de GPU

Las tolerancias son las de tests/test_gpu_matriz.py (que las toma de aquí). Un valor está fuera de tolerancia si
|gpu - cpu| > atol + rtol * |cpu|, el mismo criterio que numpy.isclose y pytest.approx.

Se ejecuta en: CPU.
"""

import csv

import numpy as np

from . import clasificacion as cl
from . import matriz as mt

# (rtol, atol) por tipo y por grupo de características. Medidas en local con la GPU emulada (08/12/2026), con margen
# Con el orden de suma cambiado, como cuBLAS (15/12/2026; último frame de los 103 ficheros): float64, Hu hasta 2e-11
TOLERANCIAS = {
    "float64": {"psi": (1e-9, 1e-9), "hu": (1e-9, 1e-9)},
    "float32": {"psi": (1e-4, 1e-5), "hu": (1e-3, 5e-3)},
}

# columnas de las filas de clasificar_y_comparar para los frames que cambian de predicción
COLUMNAS_CAMBIOS = ("tipo", "clasificador", "conjunto", "fichero", "frame", "etiqueta", "predicha_cpu", "predicha_gpu")


def tolerancia(nombre, tipo):
    """(rtol, atol) de una característica (psi... o hu...) con el tipo "float64" o "float32" """
    grupo = "psi"
    if nombre.startswith("hu"):
        grupo = "hu"
    return TOLERANCIAS[tipo][grupo]


def _claves(datos):
    """Clave "fichero|frame" de cada fila de una matriz leída con clasificacion.leer_matriz"""
    claves = []
    for i in range(len(datos.ficheros)):
        claves.append(f"{datos.ficheros[i]}|{datos.frames[i]}")
    return claves


def alinear(cpu, gpu):
    """Orden de las filas de gpu que las empareja con las de cpu (por fichero y frame): gpu.X[orden] va con cpu.X
        Error si no tienen los mismos frames o si no coinciden etiqueta, serie, presión o temperatura"""
    claves_cpu = _claves(cpu)
    claves_gpu = _claves(gpu)
    if len(set(claves_cpu)) != len(claves_cpu) or len(set(claves_gpu)) != len(claves_gpu):
        raise ValueError("Hay frames repetidos en una de las matrices")
    if set(claves_cpu) != set(claves_gpu):
        raise ValueError("Las dos matrices no tienen los mismos frames")

    posicion = {}
    for i in range(len(claves_gpu)):
        posicion[claves_gpu[i]] = i
    orden = np.empty(len(claves_cpu), dtype=np.int64)
    for i in range(len(claves_cpu)):
        orden[i] = posicion[claves_cpu[i]]

    iguales = np.array_equal(cpu.etiquetas, gpu.etiquetas[orden]) and np.array_equal(cpu.series, gpu.series[orden])
    iguales = iguales and np.array_equal(cpu.presiones, gpu.presiones[orden])
    iguales = iguales and np.array_equal(cpu.temperaturas, gpu.temperaturas[orden])
    if not iguales:
        raise ValueError("Las columnas de información (etiqueta, serie, presión o temperatura) no coinciden")
    return orden


def diferencia_relativa(cpu, gpu):
    """|gpu - cpu| / |cpu|. Si cpu = 0: 0 si gpu también es 0, e infinito si no"""
    absoluta = np.abs(gpu - cpu)
    base = np.abs(cpu)
    con_base = base > 0
    relativa = np.where(absoluta > 0, np.inf, 0.0)
    relativa[con_base] = absoluta[con_base] / base[con_base]
    return relativa


def diferencias(X_cpu, X_gpu, tipo):
    """Una fila por característica: diferencia absoluta y relativa (máxima y mediana), tolerancias y
        nº de frames fuera de tolerancia. X_cpu y X_gpu: (n_frames, 26), con las filas ya emparejadas"""
    nombres = mt.nombres_columnas()
    filas = []
    for j in range(len(nombres)):
        cpu = X_cpu[:, j]
        gpu = X_gpu[:, j]
        absoluta = np.abs(gpu - cpu)
        relativa = diferencia_relativa(cpu, gpu)
        rtol, atol = tolerancia(nombres[j], tipo)
        fuera = absoluta > atol + rtol * np.abs(cpu)
        filas.append({
            "tipo": tipo,
            "caracteristica": nombres[j],
            "abs_max": float(absoluta.max()),
            "abs_mediana": float(np.median(absoluta)),
            "rel_max": float(relativa.max()),
            "rel_mediana": float(np.median(relativa)),
            "rtol": rtol,
            "atol": atol,
            "fuera_de_tolerancia": int(fuera.sum()),
        })
    return filas


def leer_predicciones(ruta):
    """Lee clasificacion_predicciones.csv de clasificar.py
        Devuelve {(clasificador, conjunto): {"fichero|frame": clase predicha}}"""
    predicciones = {}
    with open(ruta, newline="", encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            combinacion = (fila["clasificador"], fila["conjunto"])
            if combinacion not in predicciones:
                predicciones[combinacion] = {}
            predicciones[combinacion][f"{fila['fichero']}|{fila['frame']}"] = fila["predicha"]
    return predicciones


def ordenar_predicciones(por_clave, datos):
    """Predicciones de un diccionario {"fichero|frame": clase} en el orden de las filas de datos"""
    claves = _claves(datos)
    predichas = []
    for i in range(len(claves)):
        predichas.append(por_clave[claves[i]])
    return np.array(predichas)          # el tipo sale de las predicciones: así no se corta ninguna clase


def comparar_predicciones(etiquetas, predichas_cpu, predichas_gpu):
    """Exactitud balanceada con las dos matrices, su diferencia y las filas en las que cambia la predicción"""
    exactitud_cpu = cl.exactitud_balanceada(etiquetas, predichas_cpu)
    exactitud_gpu = cl.exactitud_balanceada(etiquetas, predichas_gpu)
    distintas = np.nonzero(predichas_cpu != predichas_gpu)[0]
    return {
        "exactitud_balanceada_cpu": exactitud_cpu,
        "exactitud_balanceada_gpu": exactitud_gpu,
        "diferencia": exactitud_gpu - exactitud_cpu,
        "predicciones_distintas": len(distintas),
        "filas_distintas": distintas,
    }


def clasificar_y_comparar(datos_cpu, X_gpu, predicciones_cpu, tipo, clasificadores=cl.CLASIFICADORES, semilla=0,
                          procesos=-1):
    """La misma validación que clasificar.py (sin pesos), con la matriz de GPU ya emparejada (X_gpu), comparada con
        las predicciones de la CPU (leer_predicciones). Devuelve las filas del resumen y las de los frames que cambian"""
    resumen = []
    cambios = []
    for nombre in clasificadores:
        for conjunto in cl.CONJUNTOS:
            X = X_gpu[:, cl.columnas_conjunto(conjunto)]
            predichas_gpu, _ = cl.evaluar(X, datos_cpu.etiquetas, datos_cpu.series, nombre, semilla, procesos)
            predichas_cpu = ordenar_predicciones(predicciones_cpu[(nombre, conjunto)], datos_cpu)
            comparacion = comparar_predicciones(datos_cpu.etiquetas, predichas_cpu, predichas_gpu)
            resumen.append({
                "tipo": tipo,
                "clasificador": nombre,
                "conjunto": conjunto,
                "exactitud_balanceada_cpu": comparacion["exactitud_balanceada_cpu"],
                "exactitud_balanceada_gpu": comparacion["exactitud_balanceada_gpu"],
                "diferencia": comparacion["diferencia"],
                "predicciones_distintas": comparacion["predicciones_distintas"],
            })
            for i in comparacion["filas_distintas"]:
                cambios.append({
                    "tipo": tipo,
                    "clasificador": nombre,
                    "conjunto": conjunto,
                    "fichero": datos_cpu.ficheros[i],
                    "frame": datos_cpu.frames[i],
                    "etiqueta": datos_cpu.etiquetas[i],
                    "predicha_cpu": predichas_cpu[i],
                    "predicha_gpu": predichas_gpu[i],
                })
    return resumen, cambios
