"""
Compara la matriz de características de CPU con las de GPU (float64 y float32)

1. Por característica: diferencia absoluta y relativa (máxima y mediana) y frames fuera de las tolerancias de los tests
2. Clasificación: la misma validación que clasificar.py (sin pesos) con cada matriz de GPU, frente a las predicciones
   de CPU ya guardadas en resultados/clasificacion/sin_pesos/
3. Figura de las diferencias por característica

USO (desde la carpeta raíz, después de gpu_generar_matriz.py y clasificar.py; no necesita la GPU):
    python scripts/matriz/comparar_cpu_gpu.py
    python scripts/matriz/comparar_cpu_gpu.py --sin-clasificacion     solo diferencias y figura (segundos)
    python scripts/matriz/comparar_cpu_gpu.py --solo-figuras          solo la figura: ni clasifica ni guarda tablas
    --matriz-cpu, --carpeta-gpu, --predicciones-cpu y --salida: otras rutas
En el clúster: sbatch slurm/comparar_cpu_gpu.slurm

Se guarda en resultados/matriz/analisis/:
    comparar_cpu_gpu.txt                            lo que se imprime
    comparar_cpu_gpu_diferencias.csv                una fila por tipo y característica
    comparar_cpu_gpu_clasificacion.csv              exactitud balanceada con CPU y GPU, y predicciones distintas
    comparar_cpu_gpu_predicciones_distintas.csv     los frames que cambian de predicción
    comparar_cpu_gpu.png                            diferencias por característica
"""

import argparse
import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")       # solo se guardan las figuras, no hace falta pantalla
import matplotlib.pyplot as plt
import numpy as np

from estructuras2d import clasificacion as cl
from estructuras2d import comparacion as cmp
from estructuras2d import figuras
from estructuras2d import matriz as mt


RAIZ = Path(__file__).resolve().parents[2]
RUTA_MATRIZ_CPU = RAIZ / "resultados" / "matriz" / "cpu" / "matriz.csv"
CARPETA_GPU = RAIZ / "resultados" / "matriz" / "gpu"
RUTA_PREDICCIONES_CPU = RAIZ / "resultados" / "clasificacion" / "sin_pesos" / "clasificacion_predicciones.csv"
CARPETA_SALIDA = RAIZ / "resultados" / "matriz" / "analisis"

TIPOS = ("float64", "float32")
SEMILLA = 0         # la de clasificar.py
PROCESOS = int(os.environ.get("SLURM_CPUS_PER_TASK", -1))

SUELO = 1e-20       # en la figura (escala logarítmica), las diferencias 0 se dibujan aquí

# colores: serie 1, serie 2, texto secundario y rejilla
AZUL = "#257de0"
NARANJA = "#f47230"
GRIS = "#666666"
REJILLA = "#e7e7e7"


def tabla_diferencias(filas, lineas):
    """Tabla de las diferencias de un tipo, marcando con * las características con frames fuera de tolerancia"""
    lineas.append(f"  {'característica':<14}  {'abs máx':>9}  {'abs mediana':>11}  {'rel máx':>9}  "
                  f"{'rel mediana':>11}  {'fuera':>5}")
    for fila in filas:
        marca = ""
        if fila["fuera_de_tolerancia"] > 0:
            marca = " *"
        lineas.append(f"  {fila['caracteristica']:<14}  {fila['abs_max']:>9.2e}  {fila['abs_mediana']:>11.2e}  "
                      f"{fila['rel_max']:>9.2e}  {fila['rel_mediana']:>11.2e}  {fila['fuera_de_tolerancia']:>5}"
                      f"{marca}")


def tabla_clasificacion(filas, lineas):
    """Tabla de la clasificación de un tipo: exactitud balanceada con CPU y GPU y predicciones distintas"""
    lineas.append(f"  {'clasificador':<14}  {'conjunto':<8}  {'exact. bal. CPU':>15}  {'exact. bal. GPU':>15}  "
                  f"{'distintas':>9}")
    for fila in filas:
        lineas.append(f"  {fila['clasificador']:<14}  {fila['conjunto']:<8}  {fila['exactitud_balanceada_cpu']:>15.4f}  "
                      f"{fila['exactitud_balanceada_gpu']:>15.4f}  {fila['predicciones_distintas']:>9}")


def guardar_cambios(ruta, cambios):
    """Guarda los frames que cambian de predicción (si no cambia ninguno, solo la cabecera)"""
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=list(cmp.COLUMNAS_CAMBIOS))
        escritor.writeheader()
        escritor.writerows(cambios)


def dibujar(diferencias_por_tipo, ruta):
    """Un panel por tipo: diferencia absoluta máxima y mediana de cada característica (escala logarítmica),
        con el atol de psi y de Hu como referencia"""
    nombres = mt.nombres_columnas()
    x = np.arange(len(nombres))
    tipos = list(diferencias_por_tipo)
    figura, ejes = plt.subplots(len(tipos), 1, figsize=(11, 3.4 * len(tipos)), sharex=True, squeeze=False)
    for i in range(len(tipos)):
        tipo = tipos[i]
        filas = diferencias_por_tipo[tipo]
        maxima = np.empty(len(filas))
        mediana = np.empty(len(filas))
        atol = np.empty(len(filas))
        for j in range(len(filas)):
            maxima[j] = max(filas[j]["abs_max"], SUELO)
            mediana[j] = max(filas[j]["abs_mediana"], SUELO)
            atol[j] = filas[j]["atol"]

        eje = ejes[i, 0]
        eje.plot(x, maxima, "o", color=AZUL, markersize=6, label="máxima")
        eje.plot(x, mediana, "o", color=NARANJA, markersize=6, label="mediana")
        eje.step(x, atol, where="mid", color=GRIS, linestyle="--", linewidth=1, label="atol de los tests")
        eje.set_yscale("log")
        eje.set_ylabel("|GPU − CPU|", color=GRIS)
        eje.set_title(f"GPU {tipo} frente a CPU", loc="left", fontsize=11)
        eje.grid(axis="y", color=REJILLA, linewidth=0.8)
        eje.set_axisbelow(True)
        for lado in ("top", "right"):
            eje.spines[lado].set_visible(False)
        eje.tick_params(colors=GRIS)
        eje.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=9, ncol=3)  # junto al título

    ejes[-1, 0].set_xticks(x)
    ejes[-1, 0].set_xticklabels(nombres, rotation=60, ha="right", fontsize=8)
    figura.text(0.01, 0.005, f"Las diferencias nulas se dibujan en {SUELO:.0e}.", fontsize=8, color=GRIS)
    figura.tight_layout()
    figuras.guardar_figura(figura, ruta)


def main():
    """Compara las matrices, clasifica con las de GPU y guarda tablas, figura y resumen"""
    argumentos = argparse.ArgumentParser(description="Compara la matriz de CPU con las de GPU")
    argumentos.add_argument("--sin-clasificacion", action="store_true", help="solo diferencias y figura")
    argumentos.add_argument("--solo-figuras", action="store_true", help="solo la figura: ni clasifica ni guarda tablas")
    argumentos.add_argument("--clasificadores", nargs="+", choices=cl.CLASIFICADORES, default=list(cl.CLASIFICADORES),
                            help="clasificadores que se repiten con la matriz de GPU (por defecto, los cuatro)")
    argumentos.add_argument("--matriz-cpu", type=Path, default=RUTA_MATRIZ_CPU)
    argumentos.add_argument("--carpeta-gpu", type=Path, default=CARPETA_GPU)
    argumentos.add_argument("--predicciones-cpu", type=Path, default=RUTA_PREDICCIONES_CPU)
    argumentos.add_argument("--salida", type=Path, default=CARPETA_SALIDA)
    opciones = argumentos.parse_args()
    figuras.comprobar_salida(opciones.salida)

    datos_cpu = cl.leer_matriz(opciones.matriz_cpu)
    lineas = []
    diferencias = []
    diferencias_por_tipo = {}
    matrices_gpu = {}
    for tipo in TIPOS:
        ruta = opciones.carpeta_gpu / f"gpu_matriz_{tipo}.csv"
        if not ruta.exists():
            lineas.append(f"No está {ruta}: se salta {tipo}")
            lineas.append("")
            continue
        datos_gpu = cl.leer_matriz(ruta)
        orden = cmp.alinear(datos_cpu, datos_gpu)
        matrices_gpu[tipo] = datos_gpu.X[orden]
        filas = cmp.diferencias(datos_cpu.X, matrices_gpu[tipo], tipo)
        diferencias_por_tipo[tipo] = filas
        diferencias += filas

        fuera = 0
        for fila in filas:
            if fila["fuera_de_tolerancia"] > 0:
                fuera += 1
        lineas.append(f"GPU {tipo} frente a CPU ({len(orden)} frames): {fuera} de {len(filas)} características "
                      f"con algún frame fuera de tolerancia (*)")
        tabla_diferencias(filas, lineas)
        lineas.append("")

    if len(matrices_gpu) == 0:
        raise FileNotFoundError(f"No hay ninguna matriz de GPU en {opciones.carpeta_gpu}")

    opciones.salida.mkdir(parents=True, exist_ok=True)
    dibujar(diferencias_por_tipo, opciones.salida / "comparar_cpu_gpu.png")
    if opciones.solo_figuras:
        print(f"Figura guardada en {opciones.salida}")
        return
    mt.guardar_csv(opciones.salida / "comparar_cpu_gpu_diferencias.csv", diferencias)

    if not opciones.sin_clasificacion:
        predicciones_cpu = cmp.leer_predicciones(opciones.predicciones_cpu)
        resumen = []
        cambios = []
        for tipo in matrices_gpu:
            print(f"Clasificando con la matriz de GPU {tipo}...", flush=True)
            filas, distintas = cmp.clasificar_y_comparar(datos_cpu, matrices_gpu[tipo], predicciones_cpu, tipo,
                                                         opciones.clasificadores, SEMILLA, PROCESOS)
            resumen += filas
            cambios += distintas
            lineas.append(f"Clasificación con la matriz de GPU {tipo} (misma validación que clasificar.py, sin pesos)")
            tabla_clasificacion(filas, lineas)
            lineas.append(f"  frames con otra predicción (todas las combinaciones): {len(distintas)}")
            lineas.append("")
        mt.guardar_csv(opciones.salida / "comparar_cpu_gpu_clasificacion.csv", resumen)
        guardar_cambios(opciones.salida / "comparar_cpu_gpu_predicciones_distintas.csv", cambios)

    texto = "\n".join(lineas)
    print(texto)
    (opciones.salida / "comparar_cpu_gpu.txt").write_text(texto + "\n", encoding="utf-8")
    print(f"Guardado en {opciones.salida}")


if __name__ == "__main__":
    main()
