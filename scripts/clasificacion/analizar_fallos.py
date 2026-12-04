"""
Analiza los fallos de la clasificación y los frames repetidos

1. H-p10: los frames de T = 0.25 frente a los demás y frente al fluido más próximo
2. SVM con psi+hu en FLUIDO-p5: empates en la búsqueda de hiperparámetros
3. Random forest con Hu en SQ-p10: rango de las columnas frente a las series de entrenamiento
4. Frames repetidos: filas casi iguales de la matriz

USO (desde la carpeta raíz, después de clasificar.py):    python scripts/clasificacion/analizar_fallos.py
Se guarda en resultados/clasificacion/fallos/:
    analizar_fallos_h_p10.csv        psi, vecinas y g(r) de cada frame
    analizar_fallos_svm.csv          puntuación interna y fallos de cada combinación
    analizar_fallos_empates.csv      empates de SVM con psi+hu en cada partición
    analizar_fallos_hu_sq.csv        medias y rangos de las columnas de Hu
    analizar_fallos_repetidos.csv    parejas de frames repetidos
    analizar_fallos.txt              resumen (lo que se imprime)
"""

import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler

from estructuras2d import clasificacion as cl
from estructuras2d import distribucion_radial as dr
from estructuras2d import matriz as mt
from estructuras2d import vecinos as v
from estructuras2d.lectura import leer_frames, listar_ficheros


RAIZ = Path(__file__).resolve().parents[2]
CARPETA_DATOS = RAIZ / "datos" / "HSSS_2D"
RUTA_MATRIZ = RAIZ / "resultados" / "matriz" / "cpu" / "matriz.csv"
RUTA_PREDICCIONES = RAIZ / "resultados" / "clasificacion" / "sin_pesos" / "clasificacion_predicciones.csv"
CARPETA_SALIDA = RAIZ / "resultados" / "clasificacion" / "fallos"

SEMILLA = 0
# en Slurm, las CPU asignadas al trabajo; si no, todos los hilos
PROCESOS = int(os.environ.get("SLURM_CPUS_PER_TASK", -1))
SERIES_H = ("H-p10", "FLUIDO-p10")      # la del frame dudoso y el fluido de la misma presión
COLUMNAS_PSI = ("psi4_media", "psi5_media", "psi6_media", "psi12_media", "psi4_global", "psi6_global", "psi12_global")
TOLERANCIA_REPETIDOS = 0.01             # distancia entre filas estandarizadas


# ---------------------------------------------------------------------------------------
#   1. H-p10
# ---------------------------------------------------------------------------------------
def geometria(config):
    """Vecinas y g(r) de un frame, en un diccionario"""
    d1 = v.distancia_primera_vecina(config.posiciones, config.caja)
    n_vecinas = mt.buscar_vecinos_psi(config, d1).n_vecinas
    r, g = dr.calcular_g_r(config)
    _, g_minimo = dr.primer_minimo(r, g)
    return {
        "vecinas_media": float(n_vecinas.mean()),
        "porcentaje_5": float(100 * np.mean(n_vecinas == 5)),
        "g_minimo": g_minimo,
        "g_factor": dr.valor_en(r, g, v.FACTOR_RC),
        "pico": float(dr.suavizar(g).max()),
    }


def analizar_h(datos):
    """Una fila por frame de H-p10 y de FLUIDO-p10, con psi, vecinas y g(r)"""
    nombres = mt.nombres_columnas()
    filas = []
    for info in listar_ficheros(CARPETA_DATOS):
        if info.serie not in SERIES_H:
            continue
        for n_frame, config in enumerate(leer_frames(info.ruta)):
            en_matriz = np.flatnonzero((datos.ficheros == info.ruta.name) & (datos.frames == n_frame))[0]
            fila = {"serie": info.serie, "temperatura": info.temperatura, "frame": n_frame}
            for nombre in COLUMNAS_PSI:
                fila[nombre] = float(datos.X[en_matriz, nombres.index(nombre)])
            fila.update(geometria(config))
            filas.append(fila)
    return filas


def media_de(filas, columnas):
    """Media de unas columnas de una lista de filas"""
    valores = np.empty((len(filas), len(columnas)))
    for i in range(len(filas)):
        for j in range(len(columnas)):
            valores[i, j] = filas[i][columnas[j]]
    return valores.mean(axis=0)


def filas_de(filas, serie, temperatura):
    """Filas de una serie y una temperatura"""
    elegidas = []
    for fila in filas:
        if fila["serie"] == serie and fila["temperatura"] == temperatura:
            elegidas.append(fila)
    return elegidas


def resumir_h(filas, lineas):
    """Medias por temperatura y los 11 frames de H-p10 a T = 0.25"""
    columnas = list(COLUMNAS_PSI) + ["vecinas_media", "porcentaje_5", "g_minimo", "g_factor", "pico"]
    lineas.append("1. H-p10 (psi de la matriz, % de partículas con 5 vecinas, mínimo de g(r), g(1.3) y máximo de g(r))")
    cabecera = f"  {'':<22}"
    for columna in columnas:
        cabecera += f"  {columna:>13}"
    lineas.append(cabecera)

    grupos = []
    for temperatura in (0.1, 0.15, 0.2, 0.25):
        grupos.append((f"H-p10 T={temperatura}", filas_de(filas, "H-p10", temperatura)))
    grupos.append(("FLUIDO-p10 T=0.3", filas_de(filas, "FLUIDO-p10", 0.3)))
    for fila in filas_de(filas, "H-p10", 0.25):
        grupos.append((f"H-p10 T=0.25 frame {fila['frame']}", [fila]))
    for nombre, grupo in grupos:
        linea = f"  {nombre:<22}"
        for valor in media_de(grupo, columnas):
            linea += f"  {valor:>13.3f}"
        lineas.append(linea)
    lineas.append("")


# ---------------------------------------------------------------------------------------
#   2. SVM CON psi+hu
# ---------------------------------------------------------------------------------------
def texto_parametros(parametros):
    """Hiperparámetros sin el prefijo del Pipeline"""
    limpios = {}
    for clave, valor in parametros.items():
        limpios[clave.removeprefix("clasificador__")] = valor
    return json.dumps(limpios)


def analizar_svm(datos, serie, lineas):
    """Puntuación interna de cada combinación y fallos en la serie de prueba"""
    entrenamiento = np.flatnonzero(datos.series != serie)
    prueba = np.flatnonzero(datos.series == serie)
    busqueda = cl.ajustar_particion(datos.X, datos.etiquetas, datos.series, entrenamiento, "svm", SEMILLA,
                                    PROCESOS)
    resultados = busqueda.cv_results_
    puntuaciones = resultados["mean_test_exactitud_balanceada"]
    filas = []
    for i in range(len(puntuaciones)):
        modelo = clone(busqueda.estimator)
        modelo.set_params(**resultados["params"][i])
        modelo.fit(datos.X[entrenamiento], datos.etiquetas[entrenamiento])
        predichas = modelo.predict(datos.X[prueba])
        filas.append({
            "combinacion": texto_parametros(resultados["params"][i]),
            "puntuacion_interna": float(puntuaciones[i]),
            "elegida": i == busqueda.best_index_,
            "fallos": int(np.sum(predichas != datos.etiquetas[prueba])),
        })

    lineas.append(f"2. SVM con psi+hu en {serie}: combinaciones de la rejilla")
    for fila in filas:
        marca = "<- elegida" if fila["elegida"] else ""
        lineas.append(f"  {fila['combinacion']:<30}  {fila['puntuacion_interna']:.4f}  fallos {fila['fallos']:>3}  {marca}")
    return filas


def contar_empates(datos, lineas):
    """En cada partición, cuántas combinaciones tienen la mejor puntuación interna"""
    filas = []
    for serie in np.unique(datos.series):
        entrenamiento = np.flatnonzero(datos.series != serie)
        busqueda = cl.ajustar_particion(datos.X, datos.etiquetas, datos.series, entrenamiento, "svm", SEMILLA,
                                        PROCESOS)
        rango = busqueda.cv_results_["rank_test_exactitud_balanceada"]
        filas.append({
            "serie": str(serie),
            "empatadas": int(np.sum(rango == 1)),
            "combinaciones": len(rango),
            "puntuacion_interna": float(busqueda.best_score_),
        })
    empatadas = []
    for fila in filas:
        empatadas.append(fila["empatadas"])
    lineas.append(f"  combinaciones empatadas en las {len(filas)} particiones: de {min(empatadas)} a {max(empatadas)} "
                  f"de {filas[0]['combinaciones']}")
    lineas.append("")
    return filas


# ---------------------------------------------------------------------------------------
#   3. HU EN SQ
# ---------------------------------------------------------------------------------------
def fallados(datos):
    """Frames de SQ-p10 que falla random forest con Hu, según clasificacion_predicciones.csv"""
    claves = set()
    with open(RUTA_PREDICCIONES, newline="", encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            es_la_combinacion = fila["clasificador"] == "random_forest" and fila["conjunto"] == "hu"
            if es_la_combinacion and fila["serie"] == "SQ-p10" and fila["predicha"] != fila["etiqueta"]:
                claves.add((fila["fichero"], int(fila["frame"])))
    marcados = np.zeros(len(datos.series), dtype=bool)
    for i in range(len(marcados)):
        marcados[i] = (datos.ficheros[i], int(datos.frames[i])) in claves
    return marcados


def analizar_hu(datos, lineas):
    """Medias y rangos de las columnas de Hu en las series de SQ y en HEX"""
    X = datos.X[:, cl.columnas_conjunto("hu")]
    nombres = mt.nombres_hu()
    entrenamiento = np.isin(datos.series, ["SQ-p6", "SQ-p8"])
    prueba = datos.series == "SQ-p10"
    mal = fallados(datos)
    grupos = (("SQ-p6", datos.series == "SQ-p6"), ("SQ-p8", datos.series == "SQ-p8"), ("SQ-p10", prueba),
              ("HEX", datos.etiquetas == "HEX"))
    filas = []
    for j in range(len(nombres)):
        fila = {"columna": nombres[j]}
        for nombre, grupo in grupos:
            fila[f"{nombre}_media"] = float(X[grupo, j].mean())
            fila[f"{nombre}_min"] = float(X[grupo, j].min())
            fila[f"{nombre}_max"] = float(X[grupo, j].max())
        fuera = (X[:, j] < X[entrenamiento, j].min()) | (X[:, j] > X[entrenamiento, j].max())
        fila["fuera_de_rango"] = int(np.sum(fuera & prueba))
        fila["fuera_de_rango_fallados"] = int(np.sum(fuera & mal))
        filas.append(fila)

    lineas.append("3. Random forest con Hu en SQ-p10: frames fuera del rango de SQ-p6 y SQ-p8 "
                  f"({int(prueba.sum())} frames, {int(mal.sum())} fallados)")
    for fila in filas:
        lineas.append(f"  {fila['columna']:<10}  SQ-p10 [{fila['SQ-p10_min']:>7.3f}, {fila['SQ-p10_max']:>7.3f}]  "
                      f"HEX [{fila['HEX_min']:>7.3f}, {fila['HEX_max']:>7.3f}]  "
                      f"fuera {fila['fuera_de_rango']:>2}  fallados fuera {fila['fuera_de_rango_fallados']:>2}")
    for temperatura in np.unique(datos.temperaturas[mal]):
        lineas.append(f"  fallados a T = {temperatura}: {int(np.sum(datos.temperaturas[mal] == temperatura))}")
    lineas.append("")
    return filas


# ---------------------------------------------------------------------------------------
#   4. FRAMES REPETIDOS
# ---------------------------------------------------------------------------------------
def buscar_repetidos(datos, lineas):
    """Parejas de filas casi iguales (distancia entre filas estandarizadas menor que la tolerancia)"""
    Z = StandardScaler().fit_transform(datos.X)
    parejas = cKDTree(Z).query_pairs(TOLERANCIA_REPETIDOS, output_type="ndarray")
    filas = []
    for i, j in parejas:
        filas.append({
            "fichero_1": datos.ficheros[i],
            "frame_1": int(datos.frames[i]),
            "fichero_2": datos.ficheros[j],
            "frame_2": int(datos.frames[j]),
            "distancia": float(np.linalg.norm(Z[i] - Z[j])),
            "misma_serie": bool(datos.series[i] == datos.series[j]),
            "misma_clase": bool(datos.etiquetas[i] == datos.etiquetas[j]),
        })

    misma_serie = 0
    identicas = 0
    otra_clase = 0
    for fila in filas:
        misma_serie += int(fila["misma_serie"])
        identicas += int(fila["distancia"] < 1e-9)
        otra_clase += int(not fila["misma_clase"])
    lineas.append(f"4. Frames repetidos (distancia < {TOLERANCIA_REPETIDOS} en las 26 columnas estandarizadas)")
    lineas.append(f"  parejas: {len(filas)}  (idénticas: {identicas}; de la misma serie: {misma_serie}; "
                  f"de distinta clase: {otra_clase})")
    for fila in filas:
        if not fila["misma_serie"]:
            lineas.append(f"  de series distintas: {fila['fichero_1']} frame {fila['frame_1']} y "
                          f"{fila['fichero_2']} frame {fila['frame_2']}")
    lineas.append("")
    return filas


def main():
    """Hace los cuatro análisis y guarda las tablas"""
    datos = cl.leer_matriz(RUTA_MATRIZ)
    lineas = []

    filas_h = analizar_h(datos)
    resumir_h(filas_h, lineas)
    filas_svm = analizar_svm(datos, "FLUIDO-p5", lineas)
    filas_empates = contar_empates(datos, lineas)
    filas_hu = analizar_hu(datos, lineas)
    filas_repetidos = buscar_repetidos(datos, lineas)

    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    mt.guardar_csv(CARPETA_SALIDA / "analizar_fallos_h_p10.csv", filas_h)
    mt.guardar_csv(CARPETA_SALIDA / "analizar_fallos_svm.csv", filas_svm)
    mt.guardar_csv(CARPETA_SALIDA / "analizar_fallos_empates.csv", filas_empates)
    mt.guardar_csv(CARPETA_SALIDA / "analizar_fallos_hu_sq.csv", filas_hu)
    mt.guardar_csv(CARPETA_SALIDA / "analizar_fallos_repetidos.csv", filas_repetidos)
    texto = "\n".join(lineas)
    print(texto)
    (CARPETA_SALIDA / "analizar_fallos.txt").write_text(texto + "\n", encoding="utf-8")
    print(f"Guardado en {CARPETA_SALIDA}")


if __name__ == "__main__":
    main()
