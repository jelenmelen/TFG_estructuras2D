"""
Entrena los cuatro clasificadores con toda la matriz de HSSS_2D y predice la matriz de un bloque de HSSS_2D_nuevo

USO (desde la carpeta raíz, después de generar_matriz.py con HSSS_2D y con el bloque):
    python scripts/clasificacion/predecir.py --bloque bloque1_prueba     estados no vistos
    python scripts/clasificacion/predecir.py --bloque bloque3_fusion     fusión
    --matriz-entrenamiento, --matriz, --etiquetas y --salida: otras rutas
    --solo-figuras: dibuja con los CSV ya guardados (en --carpeta; por defecto, la de salida), sin entrenar ni predecir
En el clúster: sbatch slurm/cpu_prediccion.slurm

El frame 0 de cada fichero nuevo se descarta. El acierto solo cuenta los frames con una de las cinco clases; los de
etiqueta "transformado" o "indeterminado" se predicen y se guardan, pero no cuentan.

Se guarda en resultados/clasificacion/prediccion/<bloque>/:
    prediccion_predicciones.csv      clase predicha y probabilidades de cada frame
    prediccion_resumen.csv           métricas globales de cada combinación
    prediccion_clases.csv            métricas por clase
    prediccion_series.csv            acierto de cada serie
    prediccion_temperaturas.csv      por serie y temperatura: clase predicha mayoritaria y probabilidad media
    prediccion_confusion.csv y .png  matrices de confusión, con transformado e indeterminado aparte
    prediccion_hiperparametros.csv   lo elegido en el modelo final
    prediccion_parametros.json       rutas, rejillas, semilla, versiones y entorno
    prediccion.txt                   tablas (lo que se imprime)
    prediccion_clase_T.png           bloque 1: clase predicha frente a T en cada serie
    prediccion_<serie>.png           bloque 3: probabilidad y clase predicha frente a T
"""

import argparse
import csv
import json
import os
import platform
import time
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib
matplotlib.use("Agg")       # solo se guardan las figuras, no hace falta pantalla
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from estructuras2d import clasificacion as cl
from estructuras2d import figuras
from estructuras2d import matriz as mt
from estructuras2d import prediccion as pr
from estructuras2d.figuras import con_coma


RAIZ = Path(__file__).resolve().parents[2]
RUTA_ENTRENAMIENTO = RAIZ / "resultados" / "matriz" / "cpu" / "matriz.csv"
CARPETA_MATRICES = RAIZ / "resultados" / "matriz" / "nuevo"
CARPETA_ETIQUETAS = RAIZ / "datos" / "HSSS_2D_nuevo" / "etiquetas"
CARPETA_SALIDA = RAIZ / "resultados" / "clasificacion" / "prediccion"

# carpeta de cada bloque : fichero de etiquetas
BLOQUES = {"bloque1_prueba": "etiquetas_bloque1.csv", "bloque3_fusion": "etiquetas_bloque3.csv"}

SEMILLA = 0         # la de clasificar.py
# en Slurm, las CPU asignadas al trabajo; si no, todos los hilos
PROCESOS = int(os.environ.get("SLURM_CPUS_PER_TASK", -1))

# un color y un marcador por clase, los de ver_matriz.py; en gris, lo que no es una clase
COLORES = {"FLUIDO": "#257de0", "SQ": "#f47230", "H": "#00b894", "SIGMA": "#6a4ce2", "HEX": "#ec4647",
           "transformado": "#8c8c8c", "indeterminado": "#d0d0d0"}
MARCADORES = {"FLUIDO": "o", "SQ": "s", "H": "^", "SIGMA": "D", "HEX": "v"}
SIGLAS = {"FLUIDO": "FLU", "SQ": "SQ", "H": "H", "SIGMA": "SIG", "HEX": "HEX", "transformado": "tr.",
          "indeterminado": "ind."}
TEXTO_OSCURO = ("SQ", "H", "indeterminado")         # sobre estos colores el texto va en negro
NOMBRES = {"knn": "kNN", "random_forest": "Random forest", "svm": "SVM", "mlp": "MLP"}
NOMBRES_CONJUNTO = {"psi": r"$\psi_k$", "hu": "Hu", "psi+hu": r"$\psi_k$ + Hu"}
GRIS = "#666666"
REJILLA = "#e7e7e7"


def porcentaje(fraccion):
    """Fracción en %, con un decimal y coma. Los empates redondean hacia arriba (76,25 -> 76,3); format los
        redondea al par (76,2)"""
    valor = Decimal(str(round(100 * fraccion, 6)))      # sin el error de redondeo de la multiplicación
    redondeado = valor.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return con_coma(redondeado, "f")


def anotar(filas, nombre, conjunto):
    """Añade el clasificador y el conjunto al principio de cada fila"""
    anotadas = []
    for fila in filas:
        anotada = {"clasificador": nombre, "conjunto": conjunto}
        anotada.update(fila)
        anotadas.append(anotada)
    return anotadas


# ---------------------------------------------------------------------------------------
#   TABLAS
# ---------------------------------------------------------------------------------------
def filas_predicciones(datos, filas, reales, cuenta, predichas, probabilidad):
    """Una fila por frame predicho. filas: posiciones en datos; el resto, ya sin el frame 0"""
    salida = []
    for i in range(len(filas)):
        n = filas[i]
        fila = {
            "fichero": datos.ficheros[n],
            "frame": datos.frames[n],
            "serie": datos.series[n],
            "presion": datos.presiones[n],
            "temperatura": datos.temperaturas[n],
            "clase_partida": datos.etiquetas[n],
            "etiqueta": reales[i],
            "cuenta": int(cuenta[i]),
            "predicha": predichas[i],
        }
        for j in range(len(cl.ETIQUETAS)):
            fila[f"prob_{cl.ETIQUETAS[j]}"] = probabilidad[i, j]
        salida.append(fila)
    return salida


def filas_confusion(confusion):
    """Una fila por etiqueta independiente"""
    filas = []
    for i in range(len(pr.TODAS)):
        fila = {"real": pr.TODAS[i]}
        for j in range(len(cl.ETIQUETAS)):
            fila[cl.ETIQUETAS[j]] = int(confusion[i, j])
        filas.append(fila)
    return filas


def fila_hiperparametros(busqueda):
    """Lo elegido en el modelo final; los hiperparámetros van juntos, porque cambian con el clasificador"""
    elegidos = {}
    for parametro, valor in busqueda.best_params_.items():
        elegidos[parametro.removeprefix("clasificador__")] = valor
    return {
        "puntuacion_interna": float(busqueda.best_score_),
        "hiperparametros": json.dumps(elegidos),
        "converge": cl._converge(busqueda.best_estimator_.named_steps["clasificador"]),
    }


def texto_tablas(bloque, resumenes, series, confusiones, hiperparametros):
    """Las tablas que se imprimen y se guardan en prediccion.txt"""
    lineas = []
    lineas.append(f"Predicción de {bloque}, entrenando con HSSS_2D (solo los frames 1 a 10 con etiqueta de clase)")
    lineas.append(f"  {'clasificador':<14}  {'conjunto':<8}  {'frames':>6}  {'fallos':>6}  {'exactitud':>9}  "
                  f"{'balanceada':>10}  {'F1 macro':>8}  {'prob. distinta':>14}")
    for r in resumenes:
        lineas.append(f"  {r['clasificador']:<14}  {r['conjunto']:<8}  {r['n_frames']:>6}  {r['fallos']:>6}  "
                      f"{r['exactitud']:>9.4f}  {r['exactitud_balanceada']:>10.4f}  {r['f1_macro']:>8.4f}  "
                      f"{r['probabilidad_distinta']:>14}")
    lineas.append("  (prob. distinta: frames, también los que no cuentan, en los que la clase más probable no es la "
                  "predicha)")
    lineas.append("")

    lineas.append("Modelo final (hiperparámetros elegidos con todas las series de HSSS_2D)")
    for fila in hiperparametros:
        aviso = ""
        if not fila["converge"]:
            aviso = "  sin converger"
        lineas.append(f"  {fila['clasificador']:<14}  {fila['conjunto']:<8}  {fila['puntuacion_interna']:.4f}  "
                      f"{fila['hiperparametros']}{aviso}")
    lineas.append("")

    lineas.append("Series con fallos")
    lineas.append(f"  {'clasificador':<14}  {'conjunto':<8}  {'serie':<11}  {'fallos':>6}  {'frames':>6}  "
                  f"{'acierto':>7}")
    for fila in series:
        if fila["fallos"] > 0:
            lineas.append(f"  {fila['clasificador']:<14}  {fila['conjunto']:<8}  {fila['serie']:<11}  "
                          f"{fila['fallos']:>6}  {fila['n_frames']:>6}  {fila['acierto']:>7.3f}")
    lineas.append("")

    lineas.append("Matrices de confusión (filas: etiqueta independiente; columnas: clase predicha)")
    lineas.append("transformado e indeterminado no cuentan para el acierto")
    for (nombre, conjunto), confusion in confusiones.items():
        lineas.append(f"  {nombre}, {conjunto}")
        cabecera = f"    {'':<13}"
        for etiqueta in cl.ETIQUETAS:
            cabecera += f"  {etiqueta:>6}"
        lineas.append(cabecera)
        for i in range(len(pr.TODAS)):
            linea = f"    {pr.TODAS[i]:<13}"
            for j in range(len(cl.ETIQUETAS)):
                linea += f"  {confusion[i, j]:>6}"
            lineas.append(linea)
    return "\n".join(lineas)


def guardar_parametros(ruta, rutas, n_entrenamiento, n_series, n_predichos, n_cuentan):
    """Guarda en un JSON cómo se ha hecho la predicción y el entorno, para poder repetirla"""
    rejillas = {}
    for nombre in cl.CLASIFICADORES:
        _, rejillas[nombre] = cl.crear_clasificador(nombre, SEMILLA)
    parametros = {
        "fecha": date.today().isoformat(),
        "n_frames_entrenamiento": n_entrenamiento,
        "n_series_entrenamiento": n_series,
        "n_frames_predichos": n_predichos,
        "n_frames_acierto": n_cuentan,
        "frame_0": "se usa en el entrenamiento y se descarta en la predicción",
        "validacion_interna": f"StratifiedGroupKFold({cl.PARTICIONES_INTERNAS})",
        "criterio": cl.exactitud_balanceada.__name__,
        "class_weight": None,
        "probabilidad_svm": "CalibratedClassifierCV, sigmoid, ensemble=False, pliegues de la validación interna",
        "rejillas": rejillas,
        "arboles": cl.ARBOLES,
        "max_iter_mlp": cl.MAX_ITER_MLP,
        "semilla": SEMILLA,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "cpu_modelo": mt._modelo_cpu(),
        "procesos": PROCESOS,
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
    }
    for nombre, ruta_usada in rutas.items():
        parametros[nombre] = os.path.relpath(ruta_usada, RAIZ)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(parametros, f, indent=4, ensure_ascii=False)
        f.write("\n")


# ---------------------------------------------------------------------------------------
#   FIGURAS
# ---------------------------------------------------------------------------------------
def dibujar_confusion(confusiones, resumenes, ruta):
    """Una matriz por combinación: el color es la fracción de la fila y el número, los frames. Las filas de debajo de
        la línea (transformado e indeterminado) no cuentan para el acierto del título"""
    n_filas = len(cl.CLASIFICADORES)
    n_columnas = len(cl.CONJUNTOS)
    nombres_filas = list(cl.ETIQUETAS) + ["transf. *", "indet. *"]
    fig, ejes = plt.subplots(n_filas, n_columnas, figsize=(11, 4.2 * n_filas), layout="constrained")
    exactitudes = {}
    for r in resumenes:
        exactitudes[(r["clasificador"], r["conjunto"])] = r["exactitud"]
    for f in range(n_filas):
        for c in range(n_columnas):
            eje = ejes[f, c]
            combinacion = (cl.CLASIFICADORES[f], cl.CONJUNTOS[c])
            confusion = confusiones[combinacion]
            totales = np.maximum(confusion.sum(axis=1, keepdims=True), 1)       # puede haber filas vacías
            fraccion = confusion / totales
            imagen = eje.imshow(fraccion, cmap="Blues", vmin=0, vmax=1)
            for i in range(confusion.shape[0]):
                for j in range(confusion.shape[1]):
                    if confusion[i, j] > 0:
                        color = "white" if fraccion[i, j] > 0.5 else "black"
                        eje.text(j, i, confusion[i, j], ha="center", va="center", color=color, fontsize=9)
            eje.axhline(len(cl.ETIQUETAS) - 0.5, color="black", linewidth=1.2)
            exactitud = porcentaje(exactitudes[combinacion])
            eje.set_title(f"{NOMBRES[combinacion[0]]}, {NOMBRES_CONJUNTO[combinacion[1]]}: {exactitud} %", fontsize=10)
            eje.set_xticks(range(len(cl.ETIQUETAS)), cl.ETIQUETAS, fontsize=8, rotation=30)
            eje.set_yticks(range(len(nombres_filas)), nombres_filas, fontsize=8)
    fig.supxlabel("Clase predicha (* no cuenta para el acierto)")
    fig.supylabel("Etiqueta independiente")
    fig.colorbar(imagen, ax=ejes, shrink=0.4, label="Fracción de la fila")
    figuras.guardar_figura(fig, ruta)


def ordenar_series(datos):
    """Series del bloque, por clase de partida (en el orden de ETIQUETAS) y presión"""
    claves = []
    for serie in np.unique(datos.series):
        primera = np.flatnonzero(datos.series == serie)[0]
        claves.append((cl.ETIQUETAS.index(datos.etiquetas[primera]), datos.presiones[primera], str(serie)))
    series = []
    for clave in sorted(claves):
        series.append(clave[2])
    return series


def filas_de(temperaturas, serie, combinacion):
    """Filas de prediccion_temperaturas.csv de una serie y una combinación (ordenadas por T)"""
    filas = []
    for fila in temperaturas:
        if fila["serie"] == serie and (fila["clasificador"], fila["conjunto"]) == combinacion:
            filas.append(fila)
    return filas


def _rectangulo(eje, x, y, ancho, alto, clase):
    """Celda del color de una clase, con un borde blanco que la separa de las de al lado"""
    eje.add_patch(plt.Rectangle((x, y), ancho, alto, facecolor=COLORES[clase], edgecolor="white", linewidth=0.8))


def _escribir(eje, x, y, texto, clase):
    """Texto en una celda, en negro o en blanco según el color de la clase"""
    color = "black" if clase in TEXTO_OSCURO else "white"
    eje.text(x, y, texto, ha="center", va="center", color=color, fontsize=6)


def _leyenda_clases():
    """Un cuadro de color por clase, más transformado e indeterminado"""
    elementos = []
    for clase in pr.TODAS:
        nombre = clase
        if SIGLAS[clase] != clase:
            nombre = f"{clase} ({SIGLAS[clase]})"
        elementos.append(Patch(facecolor=COLORES[clase], label=nombre))
    return elementos


def dibujar_clase_T(temperaturas, series, ruta):
    """Un panel por serie: arriba la etiqueta independiente y debajo la clase predicha en más frames con cada
        combinación, frente a T. Se escribe la clase si no es la de la etiqueta, y el número de frames si no
        son todos"""
    combinaciones = []
    nombres_filas = ["Etiqueta"]
    for nombre in cl.CLASIFICADORES:
        for conjunto in cl.CONJUNTOS:
            combinaciones.append((nombre, conjunto))
            nombres_filas.append(f"{NOMBRES[nombre]}, {NOMBRES_CONJUNTO[conjunto]}")
    n_columnas = 3
    n_paneles = int(np.ceil(len(series) / n_columnas))
    fig, ejes = plt.subplots(n_paneles, n_columnas, figsize=(13, 3.3 * n_paneles + 0.8), layout="constrained",
                             squeeze=False)
    for p in range(n_paneles * n_columnas):
        eje = ejes[p // n_columnas, p % n_columnas]
        if p >= len(series):
            eje.axis("off")
            continue
        etiquetas_x = []
        for c in range(len(combinaciones)):
            filas = filas_de(temperaturas, series[p], combinaciones[c])
            y = c + 1.3                 # separada de la fila de la etiqueta
            for i in range(len(filas)):
                fila = filas[i]
                if c == 0:
                    _rectangulo(eje, i, 0, 1, 1, fila["etiqueta"])
                    _escribir(eje, i + 0.5, 0.5, SIGLAS[fila["etiqueta"]], fila["etiqueta"])
                    etiquetas_x.append(con_coma(fila["temperatura"]))
                _rectangulo(eje, i, y, 1, 1, fila["predicha"])
                texto = ""
                if fila["predicha"] != fila["etiqueta"]:
                    texto = SIGLAS[fila["predicha"]]
                if fila["n_predicha"] < fila["n_frames"]:
                    texto += f" {fila['n_predicha']}"
                _escribir(eje, i + 0.5, y + 0.5, texto.strip(), fila["predicha"])
        eje.set_xlim(0, len(etiquetas_x))
        eje.set_ylim(len(combinaciones) + 1.3, 0)
        eje.set_xticks(np.arange(len(etiquetas_x)) + 0.5, etiquetas_x, fontsize=7)
        eje.set_yticks([0.5] + list(np.arange(len(combinaciones)) + 1.8), nombres_filas, fontsize=7)
        eje.tick_params(length=0)
        for lado in eje.spines:
            eje.spines[lado].set_visible(False)
        eje.set_title(series[p], fontsize=10)
    fig.supxlabel("Temperatura")
    fig.legend(handles=_leyenda_clases(), loc="outside upper center", ncol=7, frameon=False, fontsize=9)
    figuras.guardar_figura(fig, ruta)


def _bordes(temperaturas):
    """Bordes de la celda de cada temperatura: los puntos medios entre temperaturas seguidas"""
    if len(temperaturas) == 1:
        return np.array([temperaturas[0] - 0.05, temperaturas[0] + 0.05])
    medios = (temperaturas[1:] + temperaturas[:-1]) / 2
    primero = temperaturas[0] - (medios[0] - temperaturas[0])
    ultimo = temperaturas[-1] + (temperaturas[-1] - medios[-1])
    return np.concatenate([[primero], medios, [ultimo]])


def dibujar_probabilidad_T(temperaturas, serie, clase_partida, T_maxima, ruta):
    """Un panel por combinación: probabilidad media de cada clase frente a T y, debajo, dos franjas con la clase
        predicha en más frames y la etiqueta independiente. La línea discontinua es T_maxima, la mayor temperatura de
        clase_partida en el entrenamiento"""
    n_filas = len(cl.CLASIFICADORES)
    n_columnas = len(cl.CONJUNTOS)
    fig, ejes = plt.subplots(n_filas, n_columnas, figsize=(12, 3 * n_filas + 0.8), sharex=True, sharey=True,
                             layout="constrained")
    for f in range(n_filas):
        for c in range(n_columnas):
            eje = ejes[f, c]
            combinacion = (cl.CLASIFICADORES[f], cl.CONJUNTOS[c])
            filas = filas_de(temperaturas, serie, combinacion)
            T = np.empty(len(filas))
            media = np.empty((len(filas), len(cl.ETIQUETAS)))
            for i in range(len(filas)):
                T[i] = filas[i]["temperatura"]
                for j in range(len(cl.ETIQUETAS)):
                    media[i, j] = filas[i][f"prob_{cl.ETIQUETAS[j]}"]
            for j in range(len(cl.ETIQUETAS)):
                clase = cl.ETIQUETAS[j]
                eje.plot(T, media[:, j], color=COLORES[clase], marker=MARCADORES[clase], markersize=4, linewidth=1.5)

            bordes = _bordes(T)
            for i in range(len(filas)):
                ancho = bordes[i + 1] - bordes[i]
                _rectangulo(eje, bordes[i], -0.18, ancho, 0.1, filas[i]["predicha"])
                _rectangulo(eje, bordes[i], -0.32, ancho, 0.1, filas[i]["etiqueta"])
            eje.axvline(T_maxima, color="black", linestyle="--", linewidth=1)
            eje.set_xlim(bordes[0], bordes[-1])
            eje.set_ylim(-0.34, 1.04)
            eje.set_yticks([-0.27, -0.13, 0, 0.25, 0.5, 0.75, 1],
                           ["etiqueta", "predicha", "0", "0,25", "0,5", "0,75", "1"], fontsize=8)
            eje.set_title(f"{NOMBRES[combinacion[0]]}, {NOMBRES_CONJUNTO[combinacion[1]]}", fontsize=10)
            eje.grid(axis="y", color=REJILLA, linewidth=0.8)
            eje.set_axisbelow(True)
            eje.tick_params(colors=GRIS)
            for lado in ("top", "right"):
                eje.spines[lado].set_visible(False)
    elementos = []
    for clase in cl.ETIQUETAS:
        elementos.append(Line2D([], [], color=COLORES[clase], marker=MARCADORES[clase], markersize=5, label=clase))
    for clase in pr.SIN_CLASE:
        elementos.append(Patch(facecolor=COLORES[clase], label=clase))
    elementos.append(Line2D([], [], color="black", linestyle="--", linewidth=1,
                            label=f"T máxima de {clase_partida} en el entrenamiento ({con_coma(T_maxima)})"))
    fig.legend(handles=elementos, loc="outside upper center", ncol=4, frameon=False, fontsize=9, title=serie,
               title_fontsize=11)
    fig.supxlabel("Temperatura")
    fig.supylabel("Probabilidad media (frames 1 a 10)")
    figuras.guardar_figura(fig, ruta)


def dibujar_todo(bloque, datos, entrenamiento, confusiones, resumenes, temperaturas, carpeta):
    """Las figuras de un bloque: matrices de confusión y clase predicha o probabilidad frente a T"""
    dibujar_confusion(confusiones, resumenes, carpeta / "prediccion_confusion.png")
    series = ordenar_series(datos)
    if bloque == "bloque1_prueba":
        dibujar_clase_T(temperaturas, series, carpeta / "prediccion_clase_T.png")
        return
    for serie in series:
        clase_partida = datos.etiquetas[datos.series == serie][0]
        T_maxima = entrenamiento.temperaturas[entrenamiento.etiquetas == clase_partida].max()
        dibujar_probabilidad_T(temperaturas, serie, clase_partida, T_maxima, carpeta / f"prediccion_{serie}.png")


def _leer_csv(ruta):
    """Lee una tabla como lista de diccionarios (todo como texto)"""
    with open(ruta, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def leer_guardado(carpeta):
    """Lo que usan las figuras, de los CSV de una predicción ya hecha: confusiones, resumenes y temperaturas, como en
        main"""
    confusiones = {}
    for fila in _leer_csv(carpeta / "prediccion_confusion.csv"):
        combinacion = (fila["clasificador"], fila["conjunto"])
        if combinacion not in confusiones:
            confusiones[combinacion] = np.zeros((len(pr.TODAS), len(cl.ETIQUETAS)), dtype=int)
        i = pr.TODAS.index(fila["real"])
        for j in range(len(cl.ETIQUETAS)):
            confusiones[combinacion][i, j] = int(fila[cl.ETIQUETAS[j]])

    resumenes = _leer_csv(carpeta / "prediccion_resumen.csv")
    for fila in resumenes:
        fila["exactitud"] = float(fila["exactitud"])

    temperaturas = _leer_csv(carpeta / "prediccion_temperaturas.csv")
    for fila in temperaturas:
        fila["temperatura"] = float(fila["temperatura"])
        fila["n_predicha"] = int(fila["n_predicha"])
        fila["n_frames"] = int(fila["n_frames"])
        for clase in cl.ETIQUETAS:
            fila[f"prob_{clase}"] = float(fila[f"prob_{clase}"])
    return confusiones, resumenes, temperaturas


def main():
    """Entrena con HSSS_2D, predice el bloque y guarda tablas y figuras"""
    argumentos = argparse.ArgumentParser(description="Entrena con HSSS_2D y predice un bloque de HSSS_2D_nuevo")
    argumentos.add_argument("--bloque", choices=list(BLOQUES), required=True)
    argumentos.add_argument("--matriz-entrenamiento", type=Path, default=RUTA_ENTRENAMIENTO)
    argumentos.add_argument("--matriz", type=Path, help="matriz del bloque (resultados/matriz/nuevo/<bloque>/cpu/)")
    argumentos.add_argument("--etiquetas", type=Path, help="CSV de etiquetas (datos/HSSS_2D_nuevo/etiquetas/)")
    argumentos.add_argument("--salida", type=Path, help="carpeta de salida")
    argumentos.add_argument("--solo-figuras", action="store_true", help="dibuja con los CSV ya guardados")
    argumentos.add_argument("--carpeta", type=Path,
                            help="con --solo-figuras, dónde están los CSV (por defecto, --salida)")
    opciones = argumentos.parse_args()
    bloque = opciones.bloque
    rutas = {
        "matriz_entrenamiento": opciones.matriz_entrenamiento,
        "matriz": opciones.matriz or CARPETA_MATRICES / bloque / "cpu" / "matriz.csv",
        "etiquetas": opciones.etiquetas or CARPETA_ETIQUETAS / BLOQUES[bloque],
    }
    carpeta = opciones.salida or CARPETA_SALIDA / bloque
    figuras.comprobar_salida(carpeta)

    entrenamiento = cl.leer_matriz(rutas["matriz_entrenamiento"])
    datos = cl.leer_matriz(rutas["matriz"])
    if opciones.solo_figuras:
        confusiones, resumenes, temperaturas = leer_guardado(opciones.carpeta or carpeta)
        carpeta.mkdir(parents=True, exist_ok=True)
        dibujar_todo(bloque, datos, entrenamiento, confusiones, resumenes, temperaturas, carpeta)
        print(f"Figuras guardadas en {carpeta}")
        return
    etiquetas = pr.unir_etiquetas(datos, pr.leer_etiquetas(rutas["etiquetas"]), bloque)

    # el frame 0 es el final de la temperatura anterior: no se predice
    filas = np.flatnonzero(datos.frames >= 1)
    reales = etiquetas[filas]
    cuenta = pr.cuentan(etiquetas, datos.frames)[filas]

    predicciones = []
    resumenes = []
    clases = []
    por_serie = []
    temperaturas = []
    hiperparametros = []
    tablas_confusion = []
    confusiones = {}
    for nombre in cl.CLASIFICADORES:
        for conjunto in cl.CONJUNTOS:
            columnas = cl.columnas_conjunto(conjunto)
            X = entrenamiento.X[:, columnas]
            X_nuevo = datos.X[filas][:, columnas]
            t0 = time.perf_counter()
            busqueda = pr.entrenar(X, entrenamiento.etiquetas, entrenamiento.series, nombre, SEMILLA, PROCESOS)
            predichas = busqueda.predict(X_nuevo)
            probabilidad = pr.probabilidades(busqueda, nombre, X, entrenamiento.etiquetas, entrenamiento.series,
                                             X_nuevo)
            t1 = time.perf_counter()
            print(f"{nombre}, {conjunto}: {t1 - t0:.1f} s", flush=True)

            resumen = pr.resumen(reales[cuenta], predichas[cuenta])
            mas_probable = np.array(cl.ETIQUETAS)[np.argmax(probabilidad, axis=1)]
            resumen["probabilidad_distinta"] = int(np.sum(mas_probable != predichas))
            resumen["tiempo_s"] = t1 - t0
            confusion = pr.confusion_ampliada(reales, predichas)
            confusiones[(nombre, conjunto)] = confusion

            resumenes += anotar([resumen], nombre, conjunto)
            clases += anotar(cl.metricas_por_clase(reales[cuenta], predichas[cuenta]), nombre, conjunto)
            por_serie += anotar(pr.acierto_por_serie(reales, predichas, datos.series[filas]), nombre, conjunto)
            temperaturas += anotar(pr.por_temperatura(reales, predichas, probabilidad, datos.series[filas],
                                                      datos.temperaturas[filas]), nombre, conjunto)
            predicciones += anotar(filas_predicciones(datos, filas, reales, cuenta, predichas, probabilidad),
                                   nombre, conjunto)
            hiperparametros += anotar([fila_hiperparametros(busqueda)], nombre, conjunto)
            tablas_confusion += anotar(filas_confusion(confusion), nombre, conjunto)

    carpeta.mkdir(parents=True, exist_ok=True)
    mt.guardar_csv(carpeta / "prediccion_predicciones.csv", predicciones)
    mt.guardar_csv(carpeta / "prediccion_resumen.csv", resumenes)
    mt.guardar_csv(carpeta / "prediccion_clases.csv", clases)
    mt.guardar_csv(carpeta / "prediccion_series.csv", por_serie)
    mt.guardar_csv(carpeta / "prediccion_temperaturas.csv", temperaturas)
    mt.guardar_csv(carpeta / "prediccion_confusion.csv", tablas_confusion)
    mt.guardar_csv(carpeta / "prediccion_hiperparametros.csv", hiperparametros)
    guardar_parametros(carpeta / "prediccion_parametros.json", rutas, len(entrenamiento.etiquetas),
                       len(np.unique(entrenamiento.series)), len(filas), int(cuenta.sum()))

    dibujar_todo(bloque, datos, entrenamiento, confusiones, resumenes, temperaturas, carpeta)

    texto = texto_tablas(bloque, resumenes, por_serie, confusiones, hiperparametros)
    print("\n" + texto)
    (carpeta / "prediccion.txt").write_text(texto + "\n", encoding="utf-8")
    print(f"\nGuardado en {carpeta}")


if __name__ == "__main__":
    main()
