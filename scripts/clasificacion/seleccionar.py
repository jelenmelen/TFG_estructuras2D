"""
Selección de características sobre el conjunto ampliado (decisión 9 de docs/DECISIONES.md)

Para cada clasificador (los cuatro de clasificar.py) y selector (filtro, envolvente e integrado de seleccion.py, más
"completo", sin selección), misma validación que clasificar.py: LeaveOneGroupOut por series y, dentro, la búsqueda
de hiperparámetros, que elige también el número de columnas. VarianceThreshold y el selector van en el Pipeline: se
ajustan solo con las series de entrenamiento de cada partición.

USO (desde la carpeta raíz, después de scripts/matriz/generar_matriz_ampliada.py):
    python scripts/clasificacion/seleccionar.py
    python scripts/clasificacion/seleccionar.py --particiones 2      solo las 2 primeras particiones, para estimar
                                                                     el tiempo (no guarda nada)
    --clasificadores knn svm   y   --selectores filtro completo      para hacer solo una parte
    --solo-figuras      dibuja las frecuencias ya guardadas, sin calcular nada
Se guarda en resultados/clasificacion/seleccion/:
    seleccion_resumen.csv       métricas de cada clasificador y selector (y la de la matriz base, si está)
    seleccion_columnas.csv      columnas e hiperparámetros elegidos en cada partición
    seleccion_frecuencias.csv   veces que se elige cada columna (de las 21 particiones; solo las elegidas alguna vez)
    seleccion_familias.csv      columnas elegidas por partición de cada descriptor (psi_k, Hu, histograma) y radio
    seleccion.txt y seleccion_frecuencias.png   tablas y figura
"""

import argparse
import csv
import json
import os
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")       # solo se guardan las figuras, no hace falta pantalla
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import LeaveOneGroupOut

from estructuras2d import ampliada as am
from estructuras2d import clasificacion as cl
from estructuras2d import figuras
from estructuras2d import matriz as mt
from estructuras2d import seleccion as sl


RAIZ = Path(__file__).resolve().parents[2]
RUTA_AMPLIADA = RAIZ / "resultados" / "matriz" / "ampliada" / "matriz_ampliada.csv"
RUTA_BASE = RAIZ / "resultados" / "clasificacion" / "sin_pesos" / "clasificacion_resumen.csv"
CARPETA_SALIDA = RAIZ / "resultados" / "clasificacion" / "seleccion"

SEMILLA = 0
# como en clasificar.py: en Slurm, las CPU asignadas al trabajo; si no, todos los hilos
PROCESOS = int(os.environ.get("SLURM_CPUS_PER_TASK", -1))
ESTABLE = 0.9           # una columna es estable si se elige en al menos el 90 % de las particiones
N_FIGURA = 30           # columnas en la figura (las más elegidas en total)


def leer_base():
    """Exactitud balanceada y fallos de cada clasificador con la matriz base (psi + Hu) de clasificar.py, si está"""
    base = {}
    if not RUTA_BASE.exists():
        return base
    with open(RUTA_BASE, newline="", encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            if fila["conjunto"] == "psi+hu":
                base[fila["clasificador"]] = (float(fila["exactitud_balanceada"]), int(fila["fallos"]))
    return base


def leer_veces(ruta_frecuencias, ruta_columnas, nombres):
    """De seleccion_frecuencias.csv, {(clasificador, selector): veces de cada columna}; y el número de particiones (series
        de seleccion_columnas.csv)"""
    veces = {}
    with open(ruta_frecuencias, newline="", encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            clave = (fila["clasificador"], fila["selector"])
            if clave not in veces:
                veces[clave] = np.zeros(len(nombres), dtype=int)
            veces[clave][nombres.index(fila["columna"])] = int(fila["veces"])
    series = set()
    with open(ruta_columnas, newline="", encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            series.add(fila["serie"])
    return veces, len(series)


def estimar(datos, clasificadores, selectores, n_particiones, memoria):
    """Tiempo de las n_particiones primeras particiones de cada combinación, y el total extrapolado a todas"""
    n_series = len(np.unique(datos.series))
    total = 0.0
    for nombre in clasificadores:
        for selector in selectores:
            seleccion = sl.crear_selector(selector, semilla=SEMILLA)
            t0 = time.perf_counter()
            divisiones = LeaveOneGroupOut().split(datos.X, datos.etiquetas, datos.series)
            for n, (entrenamiento, _) in enumerate(divisiones):
                if n == n_particiones:
                    break
                cl.ajustar_particion(datos.X, datos.etiquetas, datos.series, entrenamiento, nombre, SEMILLA, PROCESOS,
                                     seleccion=seleccion, memoria=memoria)
            t1 = time.perf_counter()
            previsto = (t1 - t0) * n_series / n_particiones
            total += previsto
            print(f"  {nombre}, {selector}: {t1 - t0:.1f} s en {n_particiones} particiones -> "
                  f"{previsto / 60:.1f} min en {n_series}", flush=True)
    print(f"Total previsto: {total / 60:.1f} min")


def filas_columnas(particiones, nombres, nombre, selector):
    """Una fila por partición: número de columnas, columnas e hiperparámetros"""
    filas = []
    for particion in particiones:
        elegidas = []
        for j in particion["columnas"]:
            elegidas.append(nombres[j])
        hiperparametros = {}
        for clave, valor in particion.items():
            if clave not in ("serie", "puntuacion_interna", "converge", "internos_sin_converger", "columnas"):
                hiperparametros[clave] = valor
        filas.append({"clasificador": nombre, "selector": selector, "serie": particion["serie"],
                      "n_columnas": len(elegidas), "columnas": ";".join(elegidas),
                      "hiperparametros": json.dumps(hiperparametros), "converge": particion["converge"]})
    return filas


def filas_familias(veces, nombres, n_particiones, nombre, selector):
    """Columnas elegidas por partición (media) de cada descriptor y radio"""
    suma = {}
    for j in range(len(nombres)):
        clave = (sl.familia(nombres[j]), sl.parametro(nombres[j]))
        suma[clave] = suma.get(clave, 0) + int(veces[j])
    filas = []
    for (familia, parametro), total in suma.items():
        if total > 0:
            filas.append({"clasificador": nombre, "selector": selector, "familia": familia, "parametro": parametro,
                          "columnas_por_particion": total / n_particiones})
    return filas


def texto(resumenes, veces, nombres, n_particiones, clasificadores, selectores, familias, n_frames):
    """Tablas de seleccion.txt"""
    lineas = [f"Selección de características: {len(nombres)} candidatas, {n_particiones} particiones "
              f"(LeaveOneGroupOut por series)", ""]
    lineas.append(f"1. Exactitud balanceada (fallos de {n_frames}) y columnas usadas (media por partición)")
    lineas.append(f"  {'clasificador':<14}  {'selector':<10}  {'balanceada':>10}  {'fallos':>6}  {'columnas':>8}  "
                  f"{'base 26':>14}  {'tiempo (min)':>12}")
    for r in resumenes:
        base = ""
        if r["balanceada_base"] is not None:
            base = f"{r['balanceada_base']:.4f} ({r['fallos_base']})"
        lineas.append(f"  {r['clasificador']:<14}  {r['selector']:<10}  {r['exactitud_balanceada']:>10.4f}  "
                      f"{r['fallos']:>6}  {r['columnas_media']:>8.1f}  {base:>14}  {r['tiempo_s'] / 60:>12.1f}")
    lineas.append("  (base 26: la matriz base, psi + Hu, de clasificar.py)")
    lineas.append("")

    lineas.append(f"2. Estabilidad: columnas elegidas en al menos el {100 * ESTABLE:.0f} % de las particiones")
    for nombre in clasificadores:
        for selector in selectores:
            if selector == sl.COMPLETO:
                continue
            frecuencia = veces[(nombre, selector)] / n_particiones
            estables = np.flatnonzero(frecuencia >= ESTABLE)
            distintas = int(np.sum(veces[(nombre, selector)] > 0))
            lista = []
            for j in estables:
                lista.append(nombres[j])
            lineas.append(f"  {nombre:<14}  {selector:<10}  {len(estables):>3} estables de {distintas:>3} distintas: "
                          f"{', '.join(lista)}")
    lineas.append("")

    lineas.append("3. Columnas más elegidas por cada selector (veces de "
                  f"{n_particiones} con cada clasificador: {', '.join(clasificadores)})")
    for selector in selectores:
        if selector == sl.COMPLETO:
            continue
        total = np.zeros(len(nombres))
        for nombre in clasificadores:
            total += veces[(nombre, selector)]
        orden = np.argsort(-total, kind="stable")
        lineas.append(f"  {selector}")
        for j in orden[:15]:
            if total[j] == 0:
                break
            cuentas = []
            for nombre in clasificadores:
                cuentas.append(f"{veces[(nombre, selector)][j]:>2}")
            lineas.append(f"    {nombres[j]:<22}  {' '.join(cuentas)}")
    lineas.append("")

    lineas.append("4. Columnas elegidas por partición de cada descriptor y radio (media de los clasificadores)")
    for selector in selectores:
        if selector == sl.COMPLETO:
            continue
        suma = {}
        for fila in familias:
            if fila["selector"] == selector:
                clave = f"{fila['familia']} {fila['parametro']}".strip()
                suma[clave] = suma.get(clave, 0.0) + fila["columnas_por_particion"] / len(clasificadores)
        ordenadas = sorted(suma.items(), key=lambda par: -par[1])
        partes = []
        for clave, valor in ordenadas[:12]:
            partes.append(f"{clave} {valor:.1f}")
        lineas.append(f"  {selector:<10}  {'; '.join(partes)}")
    lineas.append("")
    return "\n".join(lineas)


def dibujar(veces, nombres, n_particiones, clasificadores, selectores, ruta):
    """Fracción de particiones en las que se elige cada columna (las N_FIGURA más elegidas) en cada combinación"""
    combinaciones = []
    for selector in selectores:
        if selector == sl.COMPLETO:
            continue
        for nombre in clasificadores:
            combinaciones.append((nombre, selector))
    total = np.zeros(len(nombres))
    for combinacion in combinaciones:
        total += veces[combinacion]
    orden = np.argsort(-total, kind="stable")[:N_FIGURA]
    orden = orden[total[orden] > 0]
    if len(orden) == 0:
        return          # solo "completo": no hay nada que dibujar

    fraccion = np.empty((len(orden), len(combinaciones)))
    for c in range(len(combinaciones)):
        fraccion[:, c] = veces[combinaciones[c]][orden] / n_particiones
    fig, eje = plt.subplots(figsize=(2 + 0.75 * len(combinaciones), 2 + 0.3 * len(orden)), layout="constrained")
    imagen = eje.imshow(fraccion, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(len(orden)):
        for c in range(len(combinaciones)):
            cuenta = veces[combinaciones[c]][orden[i]]
            if cuenta > 0:
                color = "white" if fraccion[i, c] > 0.6 else "black"
                eje.text(c, i, cuenta, ha="center", va="center", color=color, fontsize=7)
    etiquetas_x = []
    for nombre, selector in combinaciones:
        etiquetas_x.append(f"{selector}\n{nombre}")
    etiquetas_y = []
    for j in orden:
        etiquetas_y.append(nombres[j].replace(".", ","))       # solo en la figura: psi6_rc1,30_media
    eje.set_xticks(range(len(combinaciones)), etiquetas_x, fontsize=7, rotation=90)
    eje.set_yticks(range(len(orden)), etiquetas_y, fontsize=7)
    eje.set_title(f"Veces que se elige cada columna (de {n_particiones} particiones)", fontsize=10)
    fig.colorbar(imagen, ax=eje, shrink=0.5, label="Fracción de particiones")
    figuras.guardar_figura(fig, ruta)


def main():
    """Evalúa la selección con cada clasificador y selector y guarda los resultados"""
    argumentos = argparse.ArgumentParser(description="Selección de características sobre el conjunto ampliado")
    argumentos.add_argument("--particiones", type=int, default=None, help="solo las N primeras, para estimar")
    argumentos.add_argument("--clasificadores", nargs="+", default=list(cl.CLASIFICADORES))
    argumentos.add_argument("--selectores", nargs="+", default=[sl.COMPLETO] + list(sl.SELECTORES))
    argumentos.add_argument("--solo-figuras", action="store_true", help="dibuja las frecuencias guardadas")
    opciones = argumentos.parse_args()

    nombres = am.nombres_ampliados()
    if opciones.solo_figuras:
        veces, n_particiones = leer_veces(CARPETA_SALIDA / "seleccion_frecuencias.csv",
                                          CARPETA_SALIDA / "seleccion_columnas.csv", nombres)
        dibujar(veces, nombres, n_particiones, opciones.clasificadores, opciones.selectores,
                CARPETA_SALIDA / "seleccion_frecuencias.png")
        print(f"Figura guardada en {CARPETA_SALIDA}")
        return

    datos = am.leer_matriz_ampliada(RUTA_AMPLIADA)
    malos = int(np.sum(~np.isfinite(datos.X)))
    if malos > 0:
        raise ValueError(f"La matriz ampliada tiene {malos} valores NaN o infinitos: hay que decidir antes qué hacer "
                         f"(ver matriz_ampliada_resumen.txt)")

    with tempfile.TemporaryDirectory() as memoria:
        if opciones.particiones is not None:
            estimar(datos, opciones.clasificadores, opciones.selectores, opciones.particiones, memoria)
            return

        CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
        base = leer_base()
        n_particiones = len(np.unique(datos.series))
        resumenes = []
        columnas = []
        frecuencias = []
        familias = []
        veces = {}
        for nombre in opciones.clasificadores:
            for selector in opciones.selectores:
                seleccion = sl.crear_selector(selector, semilla=SEMILLA)
                t0 = time.perf_counter()
                predichas, particiones = cl.evaluar(datos.X, datos.etiquetas, datos.series, nombre, SEMILLA, PROCESOS,
                                                    seleccion=seleccion, memoria=memoria)
                t1 = time.perf_counter()
                print(f"{nombre}, {selector}: {t1 - t0:.1f} s", flush=True)

                resumen = {"clasificador": nombre, "selector": selector}
                resumen.update(cl.resumen_global(datos.etiquetas, predichas, datos.series))
                n_columnas = []
                for particion in particiones:
                    n_columnas.append(len(particion["columnas"]))
                resumen["columnas_media"] = float(np.mean(n_columnas))
                resumen["balanceada_base"] = None
                resumen["fallos_base"] = None
                if nombre in base:
                    resumen["balanceada_base"], resumen["fallos_base"] = base[nombre]
                resumen["tiempo_s"] = t1 - t0
                resumenes.append(resumen)

                veces[(nombre, selector)] = sl.frecuencias(particiones, len(nombres))
                columnas += filas_columnas(particiones, nombres, nombre, selector)
                for j in np.flatnonzero(veces[(nombre, selector)]):
                    frecuencias.append({"clasificador": nombre, "selector": selector, "columna": nombres[j],
                                        "familia": sl.familia(nombres[j]), "parametro": sl.parametro(nombres[j]),
                                        "veces": int(veces[(nombre, selector)][j])})
                familias += filas_familias(veces[(nombre, selector)], nombres, n_particiones, nombre, selector)

    mt.guardar_csv(CARPETA_SALIDA / "seleccion_resumen.csv", resumenes)
    mt.guardar_csv(CARPETA_SALIDA / "seleccion_columnas.csv", columnas)
    mt.guardar_csv(CARPETA_SALIDA / "seleccion_frecuencias.csv", frecuencias)
    mt.guardar_csv(CARPETA_SALIDA / "seleccion_familias.csv", familias)
    dibujar(veces, nombres, n_particiones, opciones.clasificadores, opciones.selectores,
            CARPETA_SALIDA / "seleccion_frecuencias.png")
    tablas = texto(resumenes, veces, nombres, n_particiones, opciones.clasificadores, opciones.selectores, familias,
                    len(datos.X))
    print("\n" + tablas)
    (CARPETA_SALIDA / "seleccion.txt").write_text(tablas + "\n", encoding="utf-8")
    print(f"Guardado en {CARPETA_SALIDA}")


if __name__ == "__main__":
    main()
