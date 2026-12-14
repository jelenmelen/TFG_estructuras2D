"""
SELECCIÓN DE CARACTERÍSTICAS CON SCIKIT-LEARN (decisión 9 de docs/DECISIONES.md)

Tres selectores de scikit-learn, tal cual, como paso del Pipeline de clasificacion.crear_busqueda
(VarianceThreshold + estandarización + selector + clasificador). Se ajustan solo con las series de entrenamiento de
cada partición, y el número de columnas se elige en la validación interna con los hiperparámetros del clasificador:
    - filtro:     SelectKBest(f_classif)
    - envolvente: RFE con regresión logística
    - integrado:  SelectFromModel con random forest (las max_features columnas más importantes)
"completo" no selecciona: usa todas las columnas que no son constantes en el entrenamiento.

Aquí también se cuenta cuántas veces se elige cada columna en las particiones (estabilidad).

Se ejecuta en: CPU.
"""

import re

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression

from . import clasificacion as cl

SELECTORES = ("filtro", "envolvente", "integrado")
COMPLETO = "completo"
COLUMNAS = (5, 10, 20, 40)      # número de columnas que se prueba en la validación interna
PASO_RFE = 0.1                  # RFE quita en cada paso el 10 % de las columnas de partida
MAX_ITER_LOGISTICA = 5000


def crear_selector(nombre, columnas=COLUMNAS, semilla=0):
    """Selector y rejilla del número de columnas, para clasificacion.crear_busqueda(seleccion=...)
        nombre: "filtro", "envolvente", "integrado" o "completo" (sin selector)"""
    if nombre == "filtro":
        return SelectKBest(f_classif), {"k": list(columnas)}
    if nombre == "envolvente":
        logistica = LogisticRegression(max_iter=MAX_ITER_LOGISTICA)
        return RFE(logistica, step=PASO_RFE), {"n_features_to_select": list(columnas)}
    if nombre == "integrado":
        bosque = RandomForestClassifier(n_estimators=cl.ARBOLES, random_state=semilla)
        # threshold=-inf: se quedan exactamente las max_features más importantes
        return SelectFromModel(bosque, threshold=-np.inf), {"max_features": list(columnas)}
    if nombre == COMPLETO:
        return "passthrough", {}
    raise ValueError(f"Selector no reconocido: {nombre}")


def frecuencias(particiones, n_columnas):
    """Número de particiones en las que se elige cada columna, (n_columnas,)
        particiones: las de clasificacion.evaluar con selección (cada una con "columnas")"""
    veces = np.zeros(n_columnas, dtype=int)
    for particion in particiones:
        veces[particion["columnas"]] += 1
    return veces


def familia(nombre):
    """Descriptor de una columna del conjunto ampliado, sin parámetro ni estadístico: psi6, hu3 o hist_psi6"""
    if nombre.startswith("hist_"):
        return nombre.rsplit("_", 1)[0]
    return nombre.split("_", 1)[0]


def parametro(nombre):
    """Radio de una columna del conjunto ampliado: rc1.30 (psi), R2.5 (Hu) o "" (histograma)"""
    encontrado = re.search(r"_(rc[0-9.]+|R[0-9.]+)_", nombre)
    if encontrado is None:
        return ""
    return encontrado.group(1)
