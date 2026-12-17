"""
Entrena y evalúa los cuatro clasificadores con los tres conjuntos de descriptores, a partir de matriz.csv

USO (desde la carpeta raíz, después de generar_matriz.py):
    python scripts/clasificacion/clasificar.py                sin pesos de clase
    python scripts/clasificacion/clasificar.py --balanced     class_weight="balanced", solo random forest y SVM
    --solo-figuras (con o sin --balanced): dibuja las matrices de confusión ya guardadas, sin clasificar
Se guarda en resultados/clasificacion/sin_pesos/ (con --balanced, en resultados/clasificacion/balanced/ y con
clasificacion_balanced_ en vez de clasificacion_):
    clasificacion_resumen.csv           métricas globales de cada combinación
    clasificacion_clases.csv            métricas por clase
    clasificacion_series.csv            acierto de cada serie
    clasificacion_predicciones.csv      predicción de cada frame
    clasificacion_hiperparametros.csv   lo elegido en cada partición
    clasificacion_confusion.csv y .png  matrices de confusión
    clasificacion_parametros.json       rejillas, semilla, versiones y entorno
    clasificacion.txt                   tablas (lo que se imprime)
"""

import argparse
import csv
import json
import os
import platform
import time
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")       # solo se guardan las figuras, no hace falta pantalla
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn

from estructuras2d import clasificacion as cl
from estructuras2d import figuras
from estructuras2d import matriz as mt


RAIZ = Path(__file__).resolve().parents[2]
RUTA_MATRIZ = RAIZ / "resultados" / "matriz" / "cpu" / "matriz.csv"
CARPETA_SALIDA = RAIZ / "resultados" / "clasificacion"

SEMILLA = 0
# en Slurm, las CPU asignadas al trabajo; si no, todos los hilos
PROCESOS = int(os.environ.get("SLURM_CPUS_PER_TASK", -1))


def anotar(filas, nombre, conjunto):
    """Añade el clasificador y el conjunto al principio de cada fila"""
    anotadas = []
    for fila in filas:
        anotada = {"clasificador": nombre, "conjunto": conjunto}
        anotada.update(fila)
        anotadas.append(anotada)
    return anotadas


def filas_predicciones(datos, predichas):
    """Una fila por frame con la clase real y la predicha"""
    filas = []
    for i in range(len(predichas)):
        filas.append({
            "fichero": datos.ficheros[i],
            "frame": datos.frames[i],
            "serie": datos.series[i],
            "presion": datos.presiones[i],
            "temperatura": datos.temperaturas[i],
            "etiqueta": datos.etiquetas[i],
            "predicha": predichas[i],
        })
    return filas


def filas_hiperparametros(particiones):
    """Una fila por partición; los hiperparámetros van juntos, porque cambian con el clasificador"""
    filas = []
    for particion in particiones:
        elegidos = {}
        for clave, valor in particion.items():
            if clave not in ("serie", "puntuacion_interna", "converge", "internos_sin_converger"):
                elegidos[clave] = valor
        filas.append({
            "serie": particion["serie"],
            "puntuacion_interna": particion["puntuacion_interna"],
            "hiperparametros": json.dumps(elegidos),
            "converge": particion["converge"],
            "internos_sin_converger": particion["internos_sin_converger"],
        })
    return filas


def filas_confusion(confusion):
    """Una fila por clase real"""
    filas = []
    for i in range(len(cl.ETIQUETAS)):
        fila = {"real": cl.ETIQUETAS[i]}
        for j in range(len(cl.ETIQUETAS)):
            fila[cl.ETIQUETAS[j]] = int(confusion[i, j])
        filas.append(fila)
    return filas


def leer_confusiones(ruta):
    """Lee clasificacion_confusion.csv: {(clasificador, conjunto): matriz de confusión}"""
    confusiones = {}
    with open(ruta, newline="", encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            clave = (fila["clasificador"], fila["conjunto"])
            if clave not in confusiones:
                confusiones[clave] = np.zeros((len(cl.ETIQUETAS), len(cl.ETIQUETAS)), dtype=int)
            i = cl.ETIQUETAS.index(fila["real"])
            for j in range(len(cl.ETIQUETAS)):
                confusiones[clave][i, j] = int(fila[cl.ETIQUETAS[j]])
    return confusiones


def tabla_resumen(resumenes, n_series, lineas):
    """Métricas globales de cada combinación (una partición por serie)"""
    lineas.append(f"Resumen global (predicciones de las {n_series} particiones juntas)")
    lineas.append(f"  {'clasificador':<14}  {'conjunto':<8}  {'exactitud':>9}  {'balanceada':>10}  {'F1 macro':>8}  "
                  f"{'media series':>12}  {'fallos':>6}  {'no conv.':>8}  {'internos':>8}  {'tiempo (s)':>10}")
    for r in resumenes:
        lineas.append(f"  {r['clasificador']:<14}  {r['conjunto']:<8}  {r['exactitud']:>9.4f}  "
                      f"{r['exactitud_balanceada']:>10.4f}  {r['f1_macro']:>8.4f}  {r['acierto_medio_series']:>12.4f}  "
                      f"{r['fallos']:>6}  {r['sin_converger']:>8}  {r['internos_sin_converger']:>8}  "
                      f"{r['tiempo_s']:>10.1f}")
    lineas.append("  (media series: media del acierto de cada serie; no conv.: modelos finales del MLP sin converger;\n"
                  "   internos: ajustes de la búsqueda interna sin converger)")
    lineas.append("")


def tabla_clases(clases, lineas):
    """Precisión, recall y F1 de cada clase"""
    lineas.append("Métricas por clase (precisión / recall / F1)")
    cabecera = f"  {'clasificador':<14}  {'conjunto':<8}"
    for etiqueta in cl.ETIQUETAS:
        cabecera += f"  {etiqueta:^19}"
    lineas.append(cabecera)
    n = len(cl.ETIQUETAS)
    for inicio in range(0, len(clases), n):
        linea = f"  {clases[inicio]['clasificador']:<14}  {clases[inicio]['conjunto']:<8}"
        for fila in clases[inicio:inicio + n]:
            texto = f"{fila['precision']:.3f}/{fila['recall']:.3f}/{fila['f1']:.3f}"
            linea += f"  {texto:^19}"
        lineas.append(linea)
    lineas.append("")


def tabla_series(series, lineas):
    """Series en las que falla algún frame"""
    lineas.append("Series con fallos")
    lineas.append(f"  {'clasificador':<14}  {'conjunto':<8}  {'serie':<11}  {'fallos':>6}  {'frames':>6}  {'acierto':>7}  "
                  f"confundida con")
    for fila in series:
        if fila["fallos"] > 0:
            lineas.append(f"  {fila['clasificador']:<14}  {fila['conjunto']:<8}  {fila['serie']:<11}  "
                          f"{fila['fallos']:>6}  {fila['n_frames']:>6}  {fila['acierto']:>7.3f}  "
                          f"{fila['confundida_con']}")
    lineas.append("")


def tabla_confusion(confusiones, lineas):
    """Matrices de confusión"""
    lineas.append("Matrices de confusión (filas: clase real; columnas: clase predicha)")
    for (nombre, conjunto), confusion in confusiones.items():
        lineas.append(f"  {nombre}, {conjunto}")
        cabecera = f"    {'':<8}"
        for etiqueta in cl.ETIQUETAS:
            cabecera += f"  {etiqueta:>6}"
        lineas.append(cabecera)
        for i in range(len(cl.ETIQUETAS)):
            linea = f"    {cl.ETIQUETAS[i]:<8}"
            for j in range(len(cl.ETIQUETAS)):
                linea += f"  {confusion[i, j]:>6}"
            lineas.append(linea)
    lineas.append("")


def dibujar_confusion(confusiones, clasificadores, ruta):
    """Una matriz por combinación: el color es la fracción de la clase real y el número, los frames"""
    n_filas = len(clasificadores)
    n_columnas = len(cl.CONJUNTOS)
    n = len(cl.ETIQUETAS)
    fig, ejes = plt.subplots(n_filas, n_columnas, figsize=(11, 3.5 * n_filas), layout="constrained")
    for f in range(n_filas):
        for c in range(n_columnas):
            eje = ejes[f, c]
            confusion = confusiones[(clasificadores[f], cl.CONJUNTOS[c])]
            fraccion = confusion / confusion.sum(axis=1, keepdims=True)
            imagen = eje.imshow(fraccion, cmap="Blues", vmin=0, vmax=1)
            for i in range(n):
                for j in range(n):
                    if confusion[i, j] > 0:
                        color = "white" if fraccion[i, j] > 0.5 else "black"
                        eje.text(j, i, confusion[i, j], ha="center", va="center", color=color, fontsize=9)
            eje.set_title(f"{clasificadores[f]}, {cl.CONJUNTOS[c]}", fontsize=10)
            eje.set_xticks(range(n), cl.ETIQUETAS, fontsize=8, rotation=30)
            eje.set_yticks(range(n), cl.ETIQUETAS, fontsize=8)
    fig.supxlabel("Clase predicha")
    fig.supylabel("Clase real")
    fig.colorbar(imagen, ax=ejes, shrink=0.4, label="Fracción de la clase real")
    figuras.guardar_figura(fig, ruta)


def guardar_parametros(ruta, clasificadores, pesos, n_frames, n_series):
    """Guarda en un JSON cómo se ha hecho la evaluación y el entorno, para poder repetirla"""
    rejillas = {}
    for nombre in clasificadores:
        _, rejillas[nombre] = cl.crear_clasificador(nombre, SEMILLA, pesos)
    parametros = {
        "fecha": date.today().isoformat(),
        "n_frames": n_frames,
        "n_series": n_series,
        "validacion_externa": "LeaveOneGroupOut",
        "validacion_interna": f"StratifiedGroupKFold({cl.PARTICIONES_INTERNAS})",
        "criterio": cl.exactitud_balanceada.__name__,
        "class_weight": pesos,
        "rejillas": rejillas,
        "arboles": cl.ARBOLES,
        "max_iter_mlp": cl.MAX_ITER_MLP,
        "semilla": SEMILLA,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "cpu_modelo": mt._modelo_cpu(),
        "cpu_hilos_logicos": os.cpu_count(),
        "procesos": PROCESOS,
        "SLURM_CPUS_PER_TASK": os.environ.get("SLURM_CPUS_PER_TASK"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
    }
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(parametros, f, indent=4, ensure_ascii=False)
        f.write("\n")


def main():
    """Evalúa todas las combinaciones y guarda los resultados"""
    argumentos = argparse.ArgumentParser(description="Entrena y evalúa los clasificadores")
    argumentos.add_argument("--balanced", action="store_true", help="class_weight='balanced' en random forest y SVM")
    argumentos.add_argument("--solo-figuras", action="store_true", help="dibuja las matrices de confusión guardadas")
    opciones = argumentos.parse_args()
    if opciones.balanced:
        pesos = "balanced"
        clasificadores = cl.CON_PESOS
        prefijo = "clasificacion_balanced"
        carpeta = CARPETA_SALIDA / "balanced"
    else:
        pesos = None
        clasificadores = cl.CLASIFICADORES
        prefijo = "clasificacion"
        carpeta = CARPETA_SALIDA / "sin_pesos"

    if opciones.solo_figuras:
        confusiones = leer_confusiones(carpeta / f"{prefijo}_confusion.csv")
        dibujar_confusion(confusiones, clasificadores, carpeta / f"{prefijo}_confusion.png")
        print(f"Figura guardada en {carpeta}")
        return

    carpeta.mkdir(parents=True, exist_ok=True)

    datos = cl.leer_matriz(RUTA_MATRIZ)
    resumenes = []
    clases = []
    series = []
    predicciones = []
    hiperparametros = []
    tablas_confusion = []
    confusiones = {}
    for nombre in clasificadores:
        for conjunto in cl.CONJUNTOS:
            X = datos.X[:, cl.columnas_conjunto(conjunto)]
            t0 = time.perf_counter()
            predichas, particiones = cl.evaluar(X, datos.etiquetas, datos.series, nombre, SEMILLA, PROCESOS, pesos)
            t1 = time.perf_counter()
            print(f"{nombre}, {conjunto}: {t1 - t0:.1f} s", flush=True)

            resumen = cl.resumen_global(datos.etiquetas, predichas, datos.series)
            resumen["sin_converger"] = 0
            resumen["internos_sin_converger"] = 0
            for particion in particiones:
                if not particion["converge"]:
                    resumen["sin_converger"] += 1
                resumen["internos_sin_converger"] += particion["internos_sin_converger"]
            resumen["tiempo_s"] = t1 - t0
            confusion = cl.matriz_confusion(datos.etiquetas, predichas)
            confusiones[(nombre, conjunto)] = confusion

            resumenes += anotar([resumen], nombre, conjunto)
            clases += anotar(cl.metricas_por_clase(datos.etiquetas, predichas), nombre, conjunto)
            series += anotar(cl.resultados_por_serie(datos.etiquetas, predichas, datos.series), nombre, conjunto)
            predicciones += anotar(filas_predicciones(datos, predichas), nombre, conjunto)
            hiperparametros += anotar(filas_hiperparametros(particiones), nombre, conjunto)
            tablas_confusion += anotar(filas_confusion(confusion), nombre, conjunto)

    mt.guardar_csv(carpeta / f"{prefijo}_resumen.csv", resumenes)
    mt.guardar_csv(carpeta / f"{prefijo}_clases.csv", clases)
    mt.guardar_csv(carpeta / f"{prefijo}_series.csv", series)
    mt.guardar_csv(carpeta / f"{prefijo}_predicciones.csv", predicciones)
    mt.guardar_csv(carpeta / f"{prefijo}_hiperparametros.csv", hiperparametros)
    mt.guardar_csv(carpeta / f"{prefijo}_confusion.csv", tablas_confusion)
    dibujar_confusion(confusiones, clasificadores, carpeta / f"{prefijo}_confusion.png")
    n_series = len(np.unique(datos.series))
    guardar_parametros(carpeta / f"{prefijo}_parametros.json", clasificadores, pesos, len(datos.etiquetas),
                       n_series)

    lineas = []
    tabla_resumen(resumenes, n_series, lineas)
    tabla_clases(clases, lineas)
    tabla_series(series, lineas)
    tabla_confusion(confusiones, lineas)
    texto = "\n".join(lineas)
    print("\n" + texto)
    (carpeta / f"{prefijo}.txt").write_text(texto + "\n", encoding="utf-8")
    print(f"Guardado en {carpeta}")


if __name__ == "__main__":
    main()
