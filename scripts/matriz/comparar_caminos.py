"""
Comprueba que los transformadores de scikit-learn dan lo mismo que la matriz precalculada

1. Las 26 columnas de los 1133 frames, calculadas con los transformadores, frente a matriz.csv
2. Un Pipeline que recibe configuraciones frente a otro que recibe la matriz, dejando fuera una serie de cada clase

USO (desde la carpeta raíz, después de generar_matriz.py):    python scripts/matriz/comparar_caminos.py
Se guarda en resultados/matriz/analisis/comparar_caminos.txt
"""

import csv
from pathlib import Path

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from estructuras2d import matriz as mt
from estructuras2d.lectura import CLASES, leer_frames, listar_ficheros
from estructuras2d.transformadores import crear_union


RAIZ = Path(__file__).resolve().parents[2]
CARPETA_DATOS = RAIZ / "datos" / "HSSS_2D"
RUTA_MATRIZ = RAIZ / "resultados" / "matriz" / "cpu" / "matriz.csv"
CARPETA_SALIDA = RAIZ / "resultados" / "matriz" / "analisis"

N_VECINOS = 5       # del clasificador kNN
TOLERANCIA = 1e-12  # relativa


def leer_configuraciones():
    """Todas las configuraciones, con su fichero, su frame, su etiqueta y su serie"""
    configs = []
    claves = []
    etiquetas = []
    series = []
    for info in listar_ficheros(CARPETA_DATOS):
        frames = leer_frames(info.ruta)
        for n_frame, config in enumerate(frames):
            configs.append(config)
            claves.append((info.ruta.name, n_frame))
            etiquetas.append(info.etiqueta)
            series.append(info.serie)
    return configs, claves, np.array(etiquetas), np.array(series)


def leer_caracteristicas(ruta):
    """Las 26 características de matriz.csv y el (fichero, frame) de cada fila"""
    nombres = mt.nombres_columnas()
    filas = []
    claves = []
    with open(ruta, newline="", encoding="utf-8") as f:
        for leida in csv.DictReader(f):
            fila = []
            for nombre in nombres:
                fila.append(float(leida[nombre]))
            filas.append(fila)
            claves.append((leida["fichero"], int(leida["frame"])))
    return np.array(filas), claves


def series_de_prueba(etiquetas, series):
    """La primera serie de cada clase"""
    elegidas = []
    for etiqueta in CLASES.values():
        elegidas.append(series[etiquetas == etiqueta][0])
    return elegidas


def seleccionar(configs, indices):
    """Configuraciones de una lista de posiciones"""
    elegidas = []
    for i in indices:
        elegidas.append(configs[i])
    return elegidas


def comparar_pipelines(configs, matriz, etiquetas, series, lineas):
    """Entrena y predice con las configuraciones y con la matriz. Devuelve True si predicen lo mismo"""
    fuera = series_de_prueba(etiquetas, series)
    es_prueba = np.isin(series, fuera)
    entrenamiento = np.flatnonzero(~es_prueba)
    prueba = np.flatnonzero(es_prueba)

    con_union = Pipeline([
        ("union", crear_union()),
        ("escala", StandardScaler()),
        ("knn", KNeighborsClassifier(N_VECINOS)),
    ])
    con_union.fit(seleccionar(configs, entrenamiento), etiquetas[entrenamiento])
    predicho_union = con_union.predict(seleccionar(configs, prueba))

    con_matriz = Pipeline([("escala", StandardScaler()), ("knn", KNeighborsClassifier(N_VECINOS))])
    con_matriz.fit(matriz[entrenamiento], etiquetas[entrenamiento])
    predicho_matriz = con_matriz.predict(matriz[prueba])

    distintas = int(np.sum(predicho_union != predicho_matriz))
    lineas.append(f"Pipeline con kNN ({N_VECINOS} vecinos), series de prueba: {', '.join(fuera)}")
    lineas.append(f"  {len(entrenamiento)} frames de entrenamiento y {len(prueba)} de prueba")
    lineas.append(f"  predicciones distintas: {distintas}")
    return distintas == 0


def main():
    """Hace las dos comparaciones y guarda el resultado"""
    configs, claves, etiquetas, series = leer_configuraciones()
    matriz, claves_matriz = leer_caracteristicas(RUTA_MATRIZ)
    if claves != claves_matriz:
        raise ValueError("Los frames de matriz.csv no son los de la carpeta de datos, o no están en el mismo orden")

    lineas = []
    calculada = crear_union().fit_transform(configs)
    diferencia = np.abs(calculada - matriz)
    relativa = diferencia / np.maximum(np.abs(matriz), np.finfo(np.float64).tiny)
    lineas.append(f"Transformadores frente a matriz.csv: {len(configs)} frames, {matriz.shape[1]} columnas")
    lineas.append(f"  {'columna':<14}  {'dif. máxima':>12}  {'relativa':>12}")
    nombres = mt.nombres_columnas()
    for j in range(len(nombres)):
        lineas.append(f"  {nombres[j]:<14}  {diferencia[:, j].max():>12.3e}  {relativa[:, j].max():>12.3e}")
    iguales = bool(np.all(relativa <= TOLERANCIA))
    lineas.append(f"  valores distintos: {int(np.sum(calculada != matriz))} de {matriz.size}")
    lineas.append(f"  dentro de la tolerancia relativa ({TOLERANCIA}): {'sí' if iguales else 'NO'}")
    lineas.append("")

    mismas = comparar_pipelines(configs, matriz, etiquetas, series, lineas)
    lineas.append("")
    lineas.append("RESULTADO: los dos caminos coinciden" if iguales and mismas else "RESULTADO: NO COINCIDEN")

    texto = "\n".join(lineas)
    print(texto)
    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    (CARPETA_SALIDA / "comparar_caminos.txt").write_text(texto + "\n", encoding="utf-8")
    print(f"\nGuardado en {CARPETA_SALIDA}")


if __name__ == "__main__":
    main()
