"""
Compara los tiempos por etapa de la matriz en CPU (1 y 16 núcleos) y en GPU (float64 y float32)

Por etapa: media y mediana por frame, total y aceleración de cada GPU frente a cada CPU (total de la CPU / total de
la GPU). t_arbol (solo CPU) y t_copia (solo GPU) no tienen aceleración propia, pero entran en el total.

USO (desde la carpeta raíz, después de slurm/cpu_tiempos.slurm, con 1 y 16 núcleos, y slurm/gpu_matriz.slurm):
    python scripts/tiempos/comparar_tiempos.py
    --solo-figuras: no guarda las tablas; --cpu-1, --cpu-16, --gpu-float64, --gpu-float32 y --salida: otras rutas
Las configuraciones cuyo fichero no existe se saltan con un aviso (hace falta al menos una de CPU y una de GPU).

Se guarda en resultados/tiempos/:
    comparar_tiempos.txt                  lo que se imprime
    comparar_tiempos.csv                  configuración, etapa, media y mediana por frame (ms) y total (s)
    comparar_tiempos_aceleracion.csv      gpu, cpu, etapa y aceleración
    comparar_tiempos.png                  media por frame de cada etapa (puntos, escala logarítmica)
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")       # solo se guardan las figuras, no hace falta pantalla
import matplotlib.pyplot as plt
import numpy as np

from estructuras2d import figuras
from estructuras2d import matriz as mt
from estructuras2d import tiempos as tp


RAIZ = Path(__file__).resolve().parents[2]
CARPETA_TIEMPOS = RAIZ / "resultados" / "tiempos"
CARPETA_GPU = RAIZ / "resultados" / "matriz" / "gpu"

# colores fijos por configuración (paleta categórica, en orden) y los del texto secundario y la rejilla
COLORES = {
    "CPU 1 núcleo": "#257de0",
    "CPU 16 núcleos": "#f47230",
    "GPU float64": "#00b894",
    "GPU float32": "#f2a600",
}
GRIS = "#666666"
REJILLA = "#e7e7e7"


def leer_configuraciones(rutas):
    """Lee las tablas de tiempos que existen ({nombre: ruta}); avisa de las que faltan"""
    configuraciones = {}
    for nombre in rutas:
        ruta = rutas[nombre]
        if not ruta.exists():
            print(f"Aviso: no existe {ruta}; se salta {nombre}")
            continue
        configuraciones[nombre] = tp.leer_tiempos(ruta)
    return configuraciones


def filas_resumen(resumenes):
    """Filas de comparar_tiempos.csv"""
    filas = []
    for nombre in resumenes:
        for etapa in resumenes[nombre]:
            fila = {"configuracion": nombre, "etapa": etapa}
            fila.update(resumenes[nombre][etapa])
            filas.append(fila)
    return filas


def filas_aceleracion(acelera):
    """Filas de comparar_tiempos_aceleracion.csv"""
    filas = []
    for gpu, cpu in acelera:
        valores = acelera[(gpu, cpu)]
        for etapa in valores:
            filas.append({"gpu": gpu, "cpu": cpu, "etapa": etapa, "aceleracion": valores[etapa]})
    return filas


def dibujar(resumenes, ruta):
    """Media por frame de cada etapa y configuración: un punto por configuración, en escala logarítmica
        (puntos y no barras: en escala logarítmica la longitud de una barra depende del origen que se elija)"""
    lista = tp.etapas(resumenes)
    nombres = list(resumenes)
    alto = 0.6 / len(nombres)
    y = np.arange(len(lista))
    figura, eje = plt.subplots(figsize=(9, 0.45 * len(lista) + 1.8))
    for i in range(len(nombres)):
        nombre = nombres[i]
        desplazamiento = (i - (len(nombres) - 1) / 2) * alto       # cada configuración, un poco más abajo
        posiciones = []
        medias = []
        for j in range(len(lista)):
            if lista[j] in resumenes[nombre]:
                posiciones.append(y[j] + desplazamiento)
                medias.append(resumenes[nombre][lista[j]]["media_ms"])
        eje.plot(medias, posiciones, "o", color=COLORES.get(nombre, GRIS), markersize=7, label=nombre)

    eje.set_yticks(y)
    eje.set_yticklabels(lista)
    eje.invert_yaxis()          # la primera etapa arriba y el total abajo
    eje.set_xscale("log")
    eje.set_xlabel("media por frame (ms)", color=GRIS)
    eje.set_title("Tiempo por etapa de la matriz de características", loc="left", fontsize=11, pad=26)
    eje.grid(axis="x", which="both", color=REJILLA, linewidth=0.8)
    eje.set_axisbelow(True)
    for lado in ("top", "right"):
        eje.spines[lado].set_visible(False)
    eje.tick_params(colors=GRIS)
    eje.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=9, ncol=len(nombres),
               borderaxespad=0.2, handletextpad=0.2)       # debajo del título
    figura.text(0.01, 0.005, "t_arbol solo existe en CPU y t_copia solo en GPU. Tabla: comparar_tiempos.txt.",
                fontsize=8, color=GRIS)
    figura.tight_layout()
    figuras.guardar_figura(figura, ruta)


def main():
    """Lee los tiempos, los resume y guarda la tabla, las aceleraciones y la figura"""
    argumentos = argparse.ArgumentParser(description="Tiempos por etapa: CPU frente a GPU")
    argumentos.add_argument("--cpu-1", type=Path, default=CARPETA_TIEMPOS / "cpu_hilos_1" / "matriz_tiempos.csv")
    argumentos.add_argument("--cpu-16", type=Path, default=CARPETA_TIEMPOS / "cpu_hilos_16" / "matriz_tiempos.csv")
    argumentos.add_argument("--gpu-float64", type=Path, default=CARPETA_GPU / "gpu_matriz_tiempos_float64.csv")
    argumentos.add_argument("--gpu-float32", type=Path, default=CARPETA_GPU / "gpu_matriz_tiempos_float32.csv")
    argumentos.add_argument("--salida", type=Path, default=CARPETA_TIEMPOS)
    argumentos.add_argument("--solo-figuras", action="store_true", help="no guarda las tablas")
    opciones = argumentos.parse_args()
    figuras.comprobar_salida(opciones.salida)

    rutas = {
        "CPU 1 núcleo": opciones.cpu_1,
        "CPU 16 núcleos": opciones.cpu_16,
        "GPU float64": opciones.gpu_float64,
        "GPU float32": opciones.gpu_float32,
    }
    configuraciones = leer_configuraciones(rutas)
    cpus = []
    gpus = []
    for nombre in configuraciones:
        if nombre.startswith("CPU"):
            cpus.append(nombre)
        else:
            gpus.append(nombre)
    if len(cpus) == 0 or len(gpus) == 0:
        raise SystemExit("Hace falta al menos una tabla de tiempos de CPU y una de GPU")

    alineadas = tp.alinear_tiempos(configuraciones)
    resumenes = {}
    for nombre in alineadas:
        resumenes[nombre] = tp.resumir_tiempos(alineadas[nombre])
    acelera = {}
    for gpu in gpus:
        for cpu in cpus:
            acelera[(gpu, cpu)] = tp.aceleraciones(resumenes[cpu], resumenes[gpu])

    n_frames = len(configuraciones[cpus[0]][0])
    texto = f"Tiempos por etapa ({n_frames} frames; sin la lectura de los ficheros)\n\n"
    texto += tp.texto_tabla(resumenes, acelera)
    print(texto)

    salida = opciones.salida
    salida.mkdir(parents=True, exist_ok=True)
    if not opciones.solo_figuras:
        (salida / "comparar_tiempos.txt").write_text(texto + "\n", encoding="utf-8")
        mt.guardar_csv(salida / "comparar_tiempos.csv", filas_resumen(resumenes))
        mt.guardar_csv(salida / "comparar_tiempos_aceleracion.csv", filas_aceleracion(acelera))
    dibujar(resumenes, salida / "comparar_tiempos.png")
    print(f"\nGuardado en {salida}")


if __name__ == "__main__":
    main()
