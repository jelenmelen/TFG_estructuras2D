"""
PREDICCIÓN DE UN CONJUNTO DE DATOS NUEVO (HSSS_2D_nuevo)

Se entrena con toda la matriz de HSSS_2D (la misma búsqueda de hiperparámetros por series que en clasificacion.py) y
se predice la matriz de un bloque del conjunto nuevo.

La clase del nombre del fichero es solo la estructura de partida: a temperatura alta muchos sólidos funden o cambian
de red. La etiqueta verdadera es la independiente del cotutor (etiquetas/etiquetas_bloque*.csv), una por fichero,
que vale para los frames 1 a 10. Puede ser una de las cinco clases, "transformado" o "indeterminado"; las dos últimas
no cuentan para el acierto.

Cada bloque se procesa por separado: hay series con el mismo nombre en bloques distintos.

Se ejecuta en: CPU.
"""

import csv

import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from . import clasificacion as cl

SIN_CLASE = ("transformado", "indeterminado")       # etiquetas que no cuentan para el acierto
TODAS = cl.ETIQUETAS + SIN_CLASE


# ---------------------------------------------------------------------------------------
#   ETIQUETA INDEPENDIENTE
# ---------------------------------------------------------------------------------------
def leer_etiquetas(ruta):
    """Lee un CSV de etiquetas por fichero
        Devuelve {fichero: {"carpeta", "temperatura", "etiqueta", "msd", "z"}}
        Error si un fichero se repite (no se podría cruzar por el nombre) o si la etiqueta no es una de TODAS"""
    etiquetas = {}
    with open(ruta, newline="", encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            fichero = fila["fichero"]
            if fichero in etiquetas:
                raise ValueError(f"Fichero repetido en {ruta}: {fichero}")
            if fila["etiqueta"] not in TODAS:
                raise ValueError(f"Etiqueta no reconocida en {ruta}: {fila['etiqueta']}")
            etiquetas[fichero] = {
                "carpeta": fila["carpeta"],
                "temperatura": float(fila["T"]),
                "etiqueta": fila["etiqueta"],
                "msd": float(fila["msd"]),
                "z": float(fila["z"]),
            }
    return etiquetas


def unir_etiquetas(datos, etiquetas, bloque):
    """Etiqueta independiente de cada fila de la matriz de un bloque, por el nombre del fichero
        datos: DatosMatriz; etiquetas: las de leer_etiquetas; bloque: carpeta del bloque, p. ej. "bloque1_prueba"
        Error si los ficheros no son los mismos, si alguno es de otro bloque o si la temperatura no coincide"""
    de_la_matriz = set(datos.ficheros.tolist())
    if de_la_matriz != set(etiquetas):
        sin_etiqueta = sorted(de_la_matriz - set(etiquetas))
        sin_fichero = sorted(set(etiquetas) - de_la_matriz)
        raise ValueError(f"La matriz y las etiquetas no tienen los mismos ficheros. Sin etiqueta: {sin_etiqueta}; "
                         f"sin fichero en la matriz: {sin_fichero}")
    for fichero, info in etiquetas.items():
        if info["carpeta"].split("/")[0] != bloque:
            raise ValueError(f"{fichero} es de {info['carpeta']}, no de {bloque}")

    unidas = []
    for i in range(len(datos.ficheros)):
        info = etiquetas[datos.ficheros[i]]
        if abs(info["temperatura"] - datos.temperaturas[i]) > 1e-9:
            raise ValueError(f"La temperatura de {datos.ficheros[i]} no coincide con la de su etiqueta")
        unidas.append(info["etiqueta"])
    return np.array(unidas)


def cuentan(etiquetas, frames):
    """Filas que cuentan para el acierto: con etiqueta de clase y sin el frame 0 (el final de la T anterior)"""
    return np.isin(etiquetas, cl.ETIQUETAS) & (frames >= 1)


# ---------------------------------------------------------------------------------------
#   ENTRENAMIENTO Y PROBABILIDADES
# ---------------------------------------------------------------------------------------
def entrenar(X, etiquetas, series, nombre, semilla=0, procesos=-1):
    """Modelo final: la misma búsqueda que en cada partición de clasificar.py, pero con todas las series"""
    todas = np.arange(len(etiquetas))
    return cl.ajustar_particion(X, etiquetas, series, todas, nombre, semilla, procesos)


def _calibrar(modelo, X, etiquetas, series):
    """SVM con probabilidades: sigmoide ajustada con los mismos pliegues por series que la búsqueda interna, para no
        mezclar frames de una misma serie (la calibración propia de SVC los mezclaría)"""
    pliegues = list(StratifiedGroupKFold(cl.PARTICIONES_INTERNAS).split(X, etiquetas, series))
    calibrado = CalibratedClassifierCV(clone(modelo), method="sigmoid", ensemble=False, cv=pliegues)
    return calibrado.fit(X, etiquetas)


def probabilidades(busqueda, nombre, X, etiquetas, series, X_nuevo):
    """Probabilidad de cada clase en las filas de X_nuevo: (n, 5), en el orden de ETIQUETAS
        X, etiquetas y series: las del entrenamiento (solo las usa la SVM, que hay que calibrar)
        En la SVM, la clase más probable puede no ser la de busqueda.predict, que es la que se usa como predicción"""
    modelo = busqueda.best_estimator_
    if nombre == "svm":
        modelo = _calibrar(modelo, X, etiquetas, series)
    sin_ordenar = modelo.predict_proba(X_nuevo)
    ordenadas = np.zeros((len(X_nuevo), len(cl.ETIQUETAS)))
    for j in range(len(modelo.classes_)):
        ordenadas[:, cl.ETIQUETAS.index(modelo.classes_[j])] = sin_ordenar[:, j]
    return ordenadas


# ---------------------------------------------------------------------------------------
#   MÉTRICAS
# ---------------------------------------------------------------------------------------
def resumen(reales, predichas):
    """Métricas globales. Solo con las filas que cuentan (cuentan)"""
    return {
        "n_frames": len(reales),
        "fallos": int(np.sum(reales != predichas)),
        "exactitud": float(accuracy_score(reales, predichas)),
        "exactitud_balanceada": float(cl.exactitud_balanceada(reales, predichas)),
        "f1_macro": float(f1_score(reales, predichas, labels=cl.ETIQUETAS, average="macro", zero_division=0)),
    }


def confusion_ampliada(reales, predichas):
    """Número de frames, (7, 5): filas = etiqueta independiente, en el orden de TODAS (las dos últimas, transformado e
        indeterminado, no cuentan para el acierto); columnas = clase predicha, en el orden de ETIQUETAS"""
    completa = confusion_matrix(reales, predichas, labels=TODAS)
    return completa[:, :len(cl.ETIQUETAS)]


def acierto_por_serie(reales, predichas, series):
    """Frames que cuentan, fallos y acierto de cada serie. Una serie puede tener varias clases, porque funde
        (clasificacion.resultados_por_serie supone una sola). Si no cuenta ningún frame, el acierto es None"""
    con_clase = np.isin(reales, cl.ETIQUETAS)
    filas = []
    for serie in np.unique(series):
        de_la_serie = (series == serie) & con_clase
        n = int(np.sum(de_la_serie))
        fallos = int(np.sum(reales[de_la_serie] != predichas[de_la_serie]))
        acierto = None
        if n > 0:
            acierto = (n - fallos) / n
        filas.append({"serie": str(serie), "n_frames": n, "fallos": fallos, "acierto": acierto})
    return filas


def por_temperatura(reales, predichas, probabilidad, series, temperaturas):
    """Una fila por serie y temperatura (un fichero): etiqueta independiente, clase predicha en más frames (en un
        empate, la primera de ETIQUETAS), en cuántos, y probabilidad media de cada clase"""
    filas = []
    for serie in np.unique(series):
        de_la_serie = series == serie
        for temperatura in np.unique(temperaturas[de_la_serie]):
            del_fichero = de_la_serie & (temperaturas == temperatura)
            veces = confusion_ampliada(reales[del_fichero], predichas[del_fichero]).sum(axis=0)
            mayoritaria = int(np.argmax(veces))
            fila = {
                "serie": str(serie),
                "temperatura": float(temperatura),
                "etiqueta": str(reales[del_fichero][0]),
                "predicha": cl.ETIQUETAS[mayoritaria],
                "n_predicha": int(veces[mayoritaria]),
                "n_frames": int(np.sum(del_fichero)),
            }
            medias = probabilidad[del_fichero].mean(axis=0)
            for j in range(len(cl.ETIQUETAS)):
                fila[f"prob_{cl.ETIQUETAS[j]}"] = float(medias[j])
            filas.append(fila)
    return filas
