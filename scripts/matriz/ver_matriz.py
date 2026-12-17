"""
Figuras de la matriz de características: dispersión por clase y separación de cada característica

La separación se mide con la matriz completa, sin ningún clasificador: es solo descriptiva.
    - eta2: parte de la varianza de la característica que se explica por la clase (entre 0 y 1)
    - separación de dos clases: |diferencia de medias| / raíz(suma de varianzas). Se da la menor de las 10 parejas,
      y de qué pareja es: la peor separada

USO (desde la carpeta raíz, después de generar_matriz.py):    python scripts/matriz/ver_matriz.py
    --solo-figuras: no guarda las tablas
Se guarda en resultados/matriz/analisis/:
    ver_matriz_dispersion.png      parejas de características, con un punto por frame
    ver_matriz_separacion.png      cada característica, por clase
    ver_matriz_separacion.csv      eta2 y peor pareja de cada característica
    ver_matriz.txt                 la misma tabla (lo que se imprime)
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")       # solo se guardan las figuras, no hace falta pantalla
import matplotlib.pyplot as plt
import numpy as np

from estructuras2d import clasificacion as cl
from estructuras2d import figuras
from estructuras2d import matriz as mt
from estructuras2d.figuras import con_coma


RAIZ = Path(__file__).resolve().parents[2]
RUTA_MATRIZ = RAIZ / "resultados" / "matriz" / "cpu" / "matriz.csv"
CARPETA_SALIDA = RAIZ / "resultados" / "matriz" / "analisis"

# un color y un marcador por clase, para que no dependa solo del color
COLORES = {"FLUIDO": "#257de0", "SQ": "#f47230", "H": "#00b894", "SIGMA": "#6a4ce2", "HEX": "#ec4647"}
MARCADORES = {"FLUIDO": "o", "SQ": "s", "H": "^", "SIGMA": "D", "HEX": "v"}

PAREJAS = (
    ("psi4_media", "psi6_media"),
    ("psi5_media", "psi12_media"),
    ("psi4_global", "psi6_global"),
    ("hu1_media", "hu2_media"),
    ("hu3_media", "hu4_media"),
    ("hu1_media", "psi6_media"),
)
COLUMNAS_FIGURA = 5


def separacion(valores, etiquetas):
    """eta2 de una característica y la pareja de clases peor separada, en un diccionario"""
    media_total = valores.mean()
    total = np.sum((valores - media_total)**2)
    entre = 0.0
    medias = []
    varianzas = []
    for etiqueta in cl.ETIQUETAS:
        de_la_clase = valores[etiquetas == etiqueta]
        media = de_la_clase.mean()
        medias.append(media)
        varianzas.append(de_la_clase.var())
        entre += len(de_la_clase) * (media - media_total)**2

    peor = np.inf
    pareja = ""
    for a in range(len(cl.ETIQUETAS)):
        for b in range(a + 1, len(cl.ETIQUETAS)):
            desviacion = np.sqrt(varianzas[a] + varianzas[b])
            distancia = abs(medias[a] - medias[b]) / desviacion
            if distancia < peor:
                peor = distancia
                pareja = f"{cl.ETIQUETAS[a]}-{cl.ETIQUETAS[b]}"
    return {"eta2": float(entre / total), "peor_separacion": float(peor), "peor_pareja": pareja}


def calcular_separaciones(datos):
    """Separación de cada característica: una lista con una fila (diccionario) por característica"""
    nombres = mt.nombres_columnas()
    filas = []
    for j in range(len(nombres)):
        fila = {"caracteristica": nombres[j]}
        fila.update(separacion(datos.X[:, j], datos.etiquetas))
        filas.append(fila)
    return filas


def dibujar_dispersion(datos, ruta):
    """Un punto por frame en varias parejas de características"""
    nombres = mt.nombres_columnas()
    fig, ejes = plt.subplots(2, 3, figsize=(14, 9), layout="constrained")
    for eje, (nombre_x, nombre_y) in zip(ejes.ravel(), PAREJAS):
        x = datos.X[:, nombres.index(nombre_x)]
        y = datos.X[:, nombres.index(nombre_y)]
        for etiqueta in cl.ETIQUETAS:
            de_la_clase = datos.etiquetas == etiqueta
            eje.scatter(x[de_la_clase], y[de_la_clase], s=18, color=COLORES[etiqueta], marker=MARCADORES[etiqueta],
                        linewidth=0, label=etiqueta)
        eje.set_xlabel(nombre_x)
        eje.set_ylabel(nombre_y)
        eje.grid(color="0.9")
        eje.set_axisbelow(True)
    manejadores, textos = ejes[0, 0].get_legend_handles_labels()
    fig.legend(manejadores, textos, loc="outside upper center", ncols=len(textos), frameon=False, markerscale=1.5)
    figuras.guardar_figura(fig, ruta)


def dibujar_separacion(datos, filas, ruta):
    """Un diagrama de cajas por clase en cada característica"""
    n = len(filas)
    n_filas = int(np.ceil(n / COLUMNAS_FIGURA))
    fig, ejes = plt.subplots(n_filas, COLUMNAS_FIGURA, figsize=(16, 2.7 * n_filas), layout="constrained")
    ejes = ejes.ravel()
    for j in range(n):
        grupos = []
        for etiqueta in cl.ETIQUETAS:
            grupos.append(datos.X[datos.etiquetas == etiqueta, j])
        cajas = ejes[j].boxplot(grupos, widths=0.6, patch_artist=True, flierprops={"markersize": 2},
                                medianprops={"color": "black"})
        for caja, etiqueta in zip(cajas["boxes"], cl.ETIQUETAS):
            caja.set_facecolor(COLORES[etiqueta])
        ejes[j].set_xticks(range(1, len(cl.ETIQUETAS) + 1), cl.ETIQUETAS, fontsize=7)
        ejes[j].tick_params(axis="y", labelsize=7)
        ejes[j].set_title(f"{filas[j]['caracteristica']}  (eta2 = {con_coma(filas[j]['eta2'], '.2f')})", fontsize=9)
    for j in range(n, len(ejes)):
        ejes[j].axis("off")
    figuras.guardar_figura(fig, ruta)


def main():
    """Dibuja las figuras y guarda la tabla de separación"""
    argumentos = argparse.ArgumentParser(description="Figuras de la matriz de características")
    argumentos.add_argument("--solo-figuras", action="store_true", help="no guarda las tablas")
    opciones = argumentos.parse_args()
    datos = cl.leer_matriz(RUTA_MATRIZ)
    filas = calcular_separaciones(datos)

    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    dibujar_dispersion(datos, CARPETA_SALIDA / "ver_matriz_dispersion.png")
    dibujar_separacion(datos, filas, CARPETA_SALIDA / "ver_matriz_separacion.png")

    lineas = []
    lineas.append(f"Separación de las clases en cada característica ({len(datos.etiquetas)} frames)")
    lineas.append(f"  {'característica':<14}  {'eta2':>6}  {'peor separación':>15}  pareja")
    for fila in filas:
        lineas.append(f"  {fila['caracteristica']:<14}  {fila['eta2']:>6.3f}  {fila['peor_separacion']:>15.2f}  "
                      f"{fila['peor_pareja']}")
    texto = "\n".join(lineas)
    print(texto)
    if not opciones.solo_figuras:
        mt.guardar_csv(CARPETA_SALIDA / "ver_matriz_separacion.csv", filas)
        (CARPETA_SALIDA / "ver_matriz.txt").write_text(texto + "\n", encoding="utf-8")
    print(f"\nGuardado en {CARPETA_SALIDA}")


if __name__ == "__main__":
    main()
