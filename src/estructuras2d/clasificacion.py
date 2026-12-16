"""
CLASIFICACIÓN CON SCIKIT-LEARN A PARTIR DE LA MATRIZ DE CARACTERÍSTICAS

Cuatro clasificadores (kNN, random forest, SVM y perceptrón multicapa) y tres conjuntos de descriptores
(solo psi, solo Hu y los dos).

Validación agrupada por series:
    - externa: LeaveOneGroupOut. Cada serie se predice con un modelo entrenado con las demás
    - interna: StratifiedGroupKFold con las series de entrenamiento, para elegir los hiperparámetros
La estandarización va dentro del Pipeline: se ajusta solo con los datos de entrenamiento de cada partición.
Con selección de características (seleccion.py), el Pipeline lleva también VarianceThreshold y el selector, que se
ajustan igual, solo con las series de entrenamiento.

Cada prueba tiene una sola clase, así que las métricas se calculan con las predicciones de todas las particiones juntas

Se ejecuta en: CPU.
"""

import csv
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support, recall_score
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import matriz as mt
from .lectura import CLASES

ETIQUETAS = tuple(CLASES.values())
CONJUNTOS = ("psi", "hu", "psi+hu")
CLASIFICADORES = ("knn", "random_forest", "svm", "mlp")
CON_PESOS = ("random_forest", "svm")        # los que tienen class_weight

PARTICIONES_INTERNAS = 3
ARBOLES = 300
MAX_ITER_MLP = 2000


@dataclass
class DatosMatriz:
    """La matriz de características leída del CSV, por columnas"""
    X: np.ndarray               # (n_frames, n_características)
    etiquetas: np.ndarray
    series: np.ndarray
    ficheros: np.ndarray
    frames: np.ndarray
    presiones: np.ndarray
    temperaturas: np.ndarray


def leer_matriz(ruta, nombres=None):
    """Lee matriz.csv. Error si las columnas no son las de la matriz de características
        nombres: las características que debe tener (None: las 26 de la matriz base; otras, en ampliada.py)"""
    if nombres is None:
        nombres = mt.nombres_columnas()
    X = []
    info = {}
    for columna in mt.COLUMNAS_INFO:
        info[columna] = []
    with open(ruta, newline="", encoding="utf-8") as f:
        lector = csv.DictReader(f)
        if lector.fieldnames != list(mt.COLUMNAS_INFO) + nombres:
            raise ValueError(f"Las columnas de {ruta} no son las esperadas")
        for leida in lector:
            fila = []
            for nombre in nombres:
                fila.append(float(leida[nombre]))
            X.append(fila)
            for columna in mt.COLUMNAS_INFO:
                info[columna].append(leida[columna])
    return DatosMatriz(
        X=np.array(X),
        etiquetas=np.array(info["etiqueta"]),
        series=np.array(info["serie"]),
        ficheros=np.array(info["fichero"]),
        frames=np.array(info["frame"], dtype=int),
        presiones=np.array(info["presion"], dtype=float),
        temperaturas=np.array(info["temperatura"], dtype=float),
    )


def columnas_conjunto(conjunto):
    """Posiciones de las columnas de un conjunto de descriptores"""
    n_psi = len(mt.nombres_psi())
    n_total = len(mt.nombres_columnas())
    if conjunto == "psi":
        return np.arange(0, n_psi)
    if conjunto == "hu":
        return np.arange(n_psi, n_total)
    if conjunto == "psi+hu":
        return np.arange(0, n_total)
    raise ValueError(f"Conjunto de descriptores no reconocido: {conjunto}")


def crear_clasificador(nombre, semilla=0, pesos=None):
    """Clasificador y rejilla de hiperparámetros.
        pesos: class_weight (None o "balanced"); solo lo tienen random forest y SVM
        En un empate GridSearchCV se queda con la primera combinación"""
    if pesos is not None and nombre not in CON_PESOS:
        raise ValueError(f"{nombre} no admite pesos de clase")
    if nombre == "knn":
        clasificador = KNeighborsClassifier()
        rejilla = {"n_neighbors": [51, 25, 11, 5, 1], "weights": ["uniform", "distance"]}
    elif nombre == "random_forest":
        clasificador = RandomForestClassifier(n_estimators=ARBOLES, random_state=semilla, class_weight=pesos)
        rejilla = {"min_samples_leaf": [20, 5, 1], "max_features": ["sqrt", 0.5]}
    elif nombre == "svm":
        clasificador = SVC(kernel="rbf", class_weight=pesos)
        rejilla = {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.01, 0.1]}
    elif nombre == "mlp":
        # early_stopping reparte frames al azar para su validación y mezclaría los de una misma serie
        clasificador = MLPClassifier(max_iter=MAX_ITER_MLP, early_stopping=False, random_state=semilla)
        rejilla = {"hidden_layer_sizes": [(32,), (64,), (32, 32)], "alpha": [1, 1e-2, 1e-4]}
    else:
        raise ValueError(f"Clasificador no reconocido: {nombre}")
    return clasificador, rejilla


def exactitud_balanceada(reales, predichas):
    """Recall medio de las clases que hay en reales (en una validación puede faltar alguna clase)"""
    presentes = np.unique(reales)
    return recall_score(reales, predichas, labels=presentes, average="macro", zero_division=0)


def _converge(clasificador):
    """False si el MLP ha llegado a max_iter (cuando scikit-learn lanza ConvergenceWarning)"""
    if isinstance(clasificador, MLPClassifier):
        return clasificador.n_iter_ < clasificador.max_iter
    return True


def puntuar(modelo, X, reales):
    """Lo que se mide en cada validación interna: la exactitud balanceada, que es con la que se elige, y si no converge"""
    return {
        "exactitud_balanceada": exactitud_balanceada(reales, modelo.predict(X)),
        "sin_converger": int(not _converge(modelo.named_steps["clasificador"])),
    }


def crear_busqueda(nombre, semilla=0, procesos=-1, pesos=None, seleccion=None, memoria=None):
    """Búsqueda de hiperparámetros sobre estandarización + clasificador
        seleccion: None (sin selección) o (selector, rejilla del selector), de seleccion.crear_selector. Entonces el
        Pipeline es VarianceThreshold + estandarización + selector + clasificador, y la rejilla incluye la del
        selector. El selector "passthrough" no elige: deja todas las columnas que no son constantes
        memoria: carpeta de caché del Pipeline, solo con selección (los pasos antes del clasificador no se reajustan
        con cada combinación de hiperparámetros del clasificador)"""
    clasificador, rejilla = crear_clasificador(nombre, semilla, pesos)
    rejilla_pasos = {}
    if seleccion is None:
        pasos = Pipeline([("escala", StandardScaler()), ("clasificador", clasificador)])
    else:
        selector, rejilla_selector = seleccion
        pasos = Pipeline([("varianza", VarianceThreshold()), ("escala", StandardScaler()), ("seleccion", selector),
                          ("clasificador", clasificador)], memory=memoria)
        for parametro in rejilla_selector:
            rejilla_pasos[f"seleccion__{parametro}"] = rejilla_selector[parametro]
    for parametro in rejilla:
        rejilla_pasos[f"clasificador__{parametro}"] = rejilla[parametro]
    return GridSearchCV(
        pasos,
        rejilla_pasos,
        scoring=puntuar,
        refit="exactitud_balanceada",
        cv=StratifiedGroupKFold(PARTICIONES_INTERNAS),
        n_jobs=procesos,
        error_score="raise",
    )


def ajustar_particion(X, etiquetas, series, entrenamiento, nombre, semilla=0, procesos=-1, pesos=None,
                      seleccion=None, memoria=None):
    """Elige los hiperparámetros y ajusta el modelo solo con las filas de entrenamiento
        seleccion y memoria, como en crear_busqueda"""
    busqueda = crear_busqueda(nombre, semilla, procesos, pesos, seleccion, memoria)
    busqueda.fit(X[entrenamiento], etiquetas[entrenamiento], groups=series[entrenamiento])
    return busqueda


def columnas_elegidas(modelo):
    """Posiciones (en X) de las columnas que usa un Pipeline con selección: las que deja VarianceThreshold y,
        de ellas, las que elige el selector"""
    columnas = np.flatnonzero(modelo.named_steps["varianza"].get_support())
    selector = modelo.named_steps["seleccion"]
    if not isinstance(selector, str):         # "passthrough": no elige
        columnas = columnas[selector.get_support()]
    return columnas


def evaluar(X, etiquetas, series, nombre, semilla=0, procesos=-1, pesos=None, seleccion=None, memoria=None):
    """Validación externa: cada serie se predice con un modelo entrenado con las demás.
        seleccion y memoria, como en crear_busqueda; con selección, cada partición guarda también las columnas
        elegidas ("columnas", posiciones en X)
        Devuelve la predicción de cada fila y una lista con lo elegido en cada partición"""
    predichas = np.empty(len(etiquetas), dtype=etiquetas.dtype)
    particiones = []
    for entrenamiento, prueba in LeaveOneGroupOut().split(X, etiquetas, series):
        busqueda = ajustar_particion(X, etiquetas, series, entrenamiento, nombre, semilla, procesos, pesos,
                                     seleccion, memoria)
        predichas[prueba] = busqueda.predict(X[prueba])

        particion = {"serie": str(series[prueba][0]), "puntuacion_interna": float(busqueda.best_score_)}
        for parametro, valor in busqueda.best_params_.items():
            particion[parametro.removeprefix("clasificador__")] = valor
        modelo = busqueda.best_estimator_.named_steps["clasificador"]
        particion["converge"] = _converge(modelo)
        if seleccion is not None:
            particion["columnas"] = columnas_elegidas(busqueda.best_estimator_).tolist()
        internos = 0
        for i in range(busqueda.n_splits_):
            internos += int(np.sum(busqueda.cv_results_[f"split{i}_test_sin_converger"]))
        particion["internos_sin_converger"] = internos
        particiones.append(particion)
    return predichas, particiones


# ---------------------------------------------------------------------------------------
#   MÉTRICAS
# ---------------------------------------------------------------------------------------
def matriz_confusion(reales, predichas):
    """Número de frames: filas = clase real, columnas = clase predicha, en el orden de ETIQUETAS"""
    return confusion_matrix(reales, predichas, labels=ETIQUETAS)


def metricas_por_clase(reales, predichas):
    """Precisión, recall, F1 y número de frames de cada clase"""
    precision, recall, f1, n = precision_recall_fscore_support(reales, predichas, labels=ETIQUETAS, average=None,
                                                               zero_division=0)
    filas = []
    for i in range(len(ETIQUETAS)):
        filas.append({
            "etiqueta": ETIQUETAS[i],
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "n_frames": int(n[i]),
        })
    return filas


def resultados_por_serie(reales, predichas, series):
    """Acierto de cada serie y la clase con la que más se confunde (vacía si acierta todo)"""
    filas = []
    for serie in np.unique(series):
        de_la_serie = series == serie
        etiqueta = reales[de_la_serie][0]
        predichas_serie = predichas[de_la_serie]
        fallos = predichas_serie[predichas_serie != etiqueta]
        confundida = ""
        if len(fallos) > 0:
            clases, veces = np.unique(fallos, return_counts=True)
            confundida = str(clases[np.argmax(veces)])
        n = len(predichas_serie)
        filas.append({
            "serie": str(serie),
            "etiqueta": str(etiqueta),
            "n_frames": n,
            "fallos": len(fallos),
            "acierto": (n - len(fallos)) / n,
            "confundida_con": confundida,
        })
    return filas


def resumen_global(reales, predichas, series):
    """Métricas de todas las predicciones juntas, y media del acierto por serie (todas pesan igual)"""
    aciertos = []
    for fila in resultados_por_serie(reales, predichas, series):
        aciertos.append(fila["acierto"])
    return {
        "exactitud": float(accuracy_score(reales, predichas)),
        "exactitud_balanceada": float(exactitud_balanceada(reales, predichas)),
        "f1_macro": float(f1_score(reales, predichas, labels=ETIQUETAS, average="macro", zero_division=0)),
        "acierto_medio_series": float(np.mean(aciertos)),
        "fallos": int(np.sum(reales != predichas)),
    }
