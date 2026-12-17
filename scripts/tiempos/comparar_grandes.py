"""
Sistemas grandes (bloque 2, unas 520 000 partículas, y validación nvt, 2,1 millones): tiempos por frame en CPU (1 y 16
núcleos) y en GPU (float64 y float32), aceleración y escalado con N. En el bloque 2, también las características
frente a las del fichero de origen

USO (desde la carpeta raíz, después de slurm/cpu_grandes.slurm, con 1 y 16 núcleos, y slurm/gpu_grandes.slurm):
    python scripts/tiempos/comparar_grandes.py [--carpeta resultados/tiempos/grandes]
    --mosaico: carpeta de la escalabilidad por mosaico, para dibujar los sistemas reales sobre su curva (SIGMA)
    --matriz-origen: matriz de HSSS_2D; --etiquetas: etiquetas por frame del bloque 2
    --salida: otra carpeta de salida; --solo-figuras: solo la figura (ni tablas ni características)
Si falta alguna configuración o algún conjunto, se avisa y se sigue con lo demás.

El frame 0 es la réplica de partida: no entra en los tiempos y en las características se compara aparte.
Las características de nvt no se comparan: no sale de ningún frame de HSSS_2D (DECISIONES, apartado 11).

Se guarda en --salida (por defecto, --carpeta):
    comparar_grandes.txt                  lo que se imprime
    comparar_grandes.csv                  media, mediana y total por conjunto, clase, configuración y etapa
    comparar_grandes_aceleracion.csv      CPU / GPU de las medianas por frame
    comparar_grandes_caracteristicas.csv  bloque 2: cada característica frente al último frame del fichero de origen
    comparar_grandes.png                  tiempo por frame frente a N (log–log)
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")       # solo se guardan las figuras, no hace falta pantalla
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from estructuras2d import clasificacion as cl
from estructuras2d import escalabilidad as es
from estructuras2d import figuras
from estructuras2d import grandes as gr
from estructuras2d import matriz as mt
from estructuras2d import tiempos as tp


RAIZ = Path(__file__).resolve().parents[2]
CARPETA = RAIZ / "resultados" / "tiempos" / "grandes"
CARPETA_MOSAICO = RAIZ / "resultados" / "tiempos" / "escalabilidad"
RUTA_ORIGEN = RAIZ / "resultados" / "matriz" / "cpu" / "matriz.csv"
RUTA_ETIQUETAS = RAIZ / "datos" / "HSSS_2D_nuevo" / "etiquetas" / "etiquetas_bloque2_por_frame.csv"

BLOQUE2 = "bloque2_grande"
CONJUNTOS = (BLOQUE2, "nvt")
# configuración : (tiempos y matriz dentro de la carpeta del conjunto, tabla del mosaico, color)
CONFIGURACIONES = {
    "CPU 1 núcleo": ("cpu_hilos_1/matriz_tiempos.csv", "cpu_hilos_1/matriz.csv",
                     "escalabilidad_SIGMA_cpu_hilos_1.csv", "#257de0"),
    "CPU 16 núcleos": ("cpu_hilos_16/matriz_tiempos.csv", "cpu_hilos_16/matriz.csv",
                       "escalabilidad_SIGMA_cpu_hilos_16.csv", "#f47230"),
    "GPU float64": ("gpu/gpu_matriz_tiempos_float64.csv", "gpu/gpu_matriz_float64.csv",
                    "gpu_escalabilidad_SIGMA_float64.csv", "#00b894"),
    "GPU float32": ("gpu/gpu_matriz_tiempos_float32.csv", "gpu/gpu_matriz_float32.csv",
                    "gpu_escalabilidad_SIGMA_float32.csv", "#f2a600"),
}
GRIS = "#666666"
REJILLA = "#e7e7e7"


# ---------------------------------------------------------------------------------------
#   TIEMPOS
# ---------------------------------------------------------------------------------------
def leer_conjunto(carpeta):
    """Tiempos de las configuraciones que existen de un conjunto, con los mismos frames en el mismo orden
        Devuelve las claves "fichero|frame", {configuración: tiempos} y la información de cada frame (clase, N)"""
    leidas = {}
    informacion = None
    for nombre in CONFIGURACIONES:
        ruta_tiempos, ruta_matriz, _, _ = CONFIGURACIONES[nombre]
        if not (carpeta / ruta_tiempos).exists():
            print(f"Aviso: no existe {carpeta / ruta_tiempos}; se salta {nombre}")
            continue
        leidas[nombre] = tp.leer_tiempos(carpeta / ruta_tiempos)
        if informacion is None:
            informacion = gr.leer_informacion(carpeta / ruta_matriz)
    if len(leidas) == 0:
        return [], {}, {}
    claves = leidas[next(iter(leidas))][0]
    return claves, tp.alinear_tiempos(leidas), informacion


def resumir_conjunto(conjunto, claves, configuraciones, informacion):
    """Un diccionario por grupo (todas las clases y cada una): conjunto, clase, N mínimo y máximo, número de frames,
        resumen y tiempo por partícula de cada configuración y aceleraciones (cociente de medianas por frame)"""
    n_particulas = np.empty(len(claves), dtype=np.int64)
    for i in range(len(claves)):
        n_particulas[i] = informacion[claves[i]][1]

    resumidos = []
    mascaras = gr.grupos(claves, informacion)
    for clase in mascaras:
        mascara = mascaras[clase]
        resumenes = {}
        por_particula = {}
        for nombre in configuraciones:
            resumenes[nombre], por_particula[nombre] = gr.resumir_grupo(configuraciones[nombre], n_particulas, mascara)
        acelera = {}
        for gpu in resumenes:
            for cpu in resumenes:
                if gpu.startswith("GPU") and cpu.startswith("CPU"):
                    acelera[(gpu, cpu)] = tp.aceleraciones(resumenes[cpu], resumenes[gpu], "mediana_ms")
        resumidos.append({
            "conjunto": conjunto,
            "clase": clase,
            "n_min": int(n_particulas[mascara].min()),
            "n_max": int(n_particulas[mascara].max()),
            "frames": int(mascara.sum()),
            "resumenes": resumenes,
            "por_particula": por_particula,
            "acelera": acelera,
        })
    return resumidos


def _identificacion(grupo):
    """Columnas que identifican un grupo en las tablas"""
    return {"conjunto": grupo["conjunto"], "clase": grupo["clase"], "n_min": grupo["n_min"], "n_max": grupo["n_max"],
            "frames": grupo["frames"]}


def filas_tiempos(grupos):
    """Filas de comparar_grandes.csv"""
    filas = []
    for grupo in grupos:
        for nombre in grupo["resumenes"]:
            for etapa in grupo["resumenes"][nombre]:
                fila = _identificacion(grupo)
                fila.update({"configuracion": nombre, "etapa": etapa})
                fila.update(grupo["resumenes"][nombre][etapa])
                filas.append(fila)
    return filas


def filas_aceleracion(grupos):
    """Filas de comparar_grandes_aceleracion.csv"""
    filas = []
    for grupo in grupos:
        for gpu, cpu in grupo["acelera"]:
            valores = grupo["acelera"][(gpu, cpu)]
            for etapa in valores:
                fila = _identificacion(grupo)
                fila.update({"gpu": gpu, "cpu": cpu, "etapa": etapa, "aceleracion": valores[etapa]})
                filas.append(fila)
    return filas


def _celda(valores, clave, ancho, formato):
    """Valor de una tabla con su formato, o un guion si no está"""
    if clave in valores:
        return f"  {valores[clave]:>{ancho}{formato}}"
    return f"  {'-':>{ancho}}"


def _nombre_grupo(grupo):
    """Conjunto, clase, N y frames de un grupo, para empezar una línea de una tabla"""
    n = str(grupo["n_min"])
    if grupo["n_max"] != grupo["n_min"]:
        n = f"{grupo['n_min']}-{grupo['n_max']}"
    return f"  {grupo['conjunto']:<15}  {grupo['clase']:<7}  {n:>15}  {grupo['frames']:>6}"


def texto_tiempos(grupos):
    """Tablas de los tiempos: total por frame, por partícula, aceleración y, por conjunto, cada etapa"""
    cabecera = f"  {'conjunto':<15}  {'clase':<7}  {'N':>15}  {'frames':>6}"
    de_configuraciones = cabecera
    for nombre in CONFIGURACIONES:
        de_configuraciones += f"  {nombre:>14}"

    lineas = ["Tiempo total por frame, mediana de los frames 1 a 10 (ms; sin la lectura)", de_configuraciones]
    for grupo in grupos:
        linea = _nombre_grupo(grupo)
        medianas = {}
        for nombre in grupo["resumenes"]:
            medianas[nombre] = grupo["resumenes"][nombre][tp.TOTAL]["mediana_ms"]
        for nombre in CONFIGURACIONES:
            linea += _celda(medianas, nombre, 14, ".2f")
        lineas.append(linea)

    lineas += ["", "Tiempo por partícula, mediana (µs)", de_configuraciones]
    for grupo in grupos:
        linea = _nombre_grupo(grupo)
        for nombre in CONFIGURACIONES:
            linea += _celda(grupo["por_particula"], nombre, 14, ".4f")
        lineas.append(linea)

    parejas = []
    for grupo in grupos:
        for pareja in grupo["acelera"]:
            if pareja not in parejas:
                parejas.append(pareja)
    de_parejas = ""
    for gpu, cpu in parejas:
        de_parejas += f"  {gpu + ' / ' + cpu:>28}"
    lineas += ["", "Aceleración de la GPU en el total (mediana de la CPU / mediana de la GPU)", cabecera + de_parejas]
    for grupo in grupos:
        linea = _nombre_grupo(grupo)
        totales = {}
        for pareja in grupo["acelera"]:
            totales[pareja] = grupo["acelera"][pareja][tp.TOTAL]
        for pareja in parejas:
            linea += _celda(totales, pareja, 28, ".2f")
        lineas.append(linea)

    # por etapa, solo el primer grupo de cada conjunto (el que los junta todos); las clases están en los CSV
    vistos = []
    for grupo in grupos:
        if grupo["conjunto"] in vistos:
            continue
        vistos.append(grupo["conjunto"])
        lineas += ["", f"{grupo['conjunto']}, por etapa: mediana por frame (ms) y aceleración"]
        linea = f"  {'etapa':<18}"
        for nombre in CONFIGURACIONES:
            linea += f"  {nombre:>14}"
        lineas.append(linea + de_parejas)
        for etapa in tp.etapas(grupo["resumenes"]):
            linea = f"  {etapa:<18}"
            for nombre in CONFIGURACIONES:
                medianas = {}
                if nombre in grupo["resumenes"] and etapa in grupo["resumenes"][nombre]:
                    medianas[nombre] = grupo["resumenes"][nombre][etapa]["mediana_ms"]
                linea += _celda(medianas, nombre, 14, ".2f")
            for pareja in parejas:
                linea += _celda(grupo["acelera"].get(pareja, {}), etapa, 28, ".2f")
            lineas.append(linea)
    return "\n".join(lineas)


# ---------------------------------------------------------------------------------------
#   CARACTERÍSTICAS
# ---------------------------------------------------------------------------------------
def comparar_caracteristicas(carpeta, ruta_origen, ruta_etiquetas):
    """Filas de comparar_grandes_caracteristicas.csv (bloque 2), con la primera matriz en float64 que exista
        Sin ninguna matriz, ninguna fila"""
    ruta = None
    for nombre in ("CPU 1 núcleo", "CPU 16 núcleos", "GPU float64"):
        candidata = carpeta / BLOQUE2 / CONFIGURACIONES[nombre][1]
        if ruta is None and candidata.exists():
            ruta = candidata
    if ruta is None:
        return []
    etiquetas = gr.leer_etiquetas_por_frame(ruta_etiquetas)
    return gr.comparar_con_origen(cl.leer_matriz(ruta), cl.leer_matriz(ruta_origen), etiquetas)


def texto_caracteristicas(filas):
    """Tabla de la comparación del bloque 2 con sus ficheros de origen, por clase y grupo de características"""
    lineas = ["", f"{BLOQUE2}: características frente al último frame del fichero de origen en HSSS_2D (N ~ 2000)",
              "  frame 0: la misma configuración replicada; 1 a 10: |media - origen|, sin frames que cambian de clase",
              "  fluctuación: desviación típica de los frames 1 a 10 del origen. psi_global baja con N si no hay orden",
              f"  {'clase o fichero':<46}  {'características':<19}  {'frame 0, máx':>12}  {'1 a 10, mediana':>15}  "
              f"{'1 a 10, máx':>11}  {'fluct., mediana':>15}  {'fluct., máx':>11}"]
    for fila in gr.resumir_comparacion(filas):
        lineas.append(f"  {fila['nombre']:<46}  {fila['grupo']:<19}  {fila['dif_frame_0_max']:>12.2e}  "
                      f"{fila['dif_media_mediana']:>15.2e}  {fila['dif_media_max']:>11.2e}  "
                      f"{fila['fluctuacion_mediana']:>15.2e}  {fila['fluctuacion_max']:>11.2e}")
    return "\n".join(lineas)


# ---------------------------------------------------------------------------------------
#   FIGURA
# ---------------------------------------------------------------------------------------
def dibujar(grupos, carpeta_mosaico, ruta):
    """Log–log de la mediana del tiempo total por frame frente a N: la curva del mosaico de SIGMA (línea) y los
        sistemas reales, un rombo por clase. Si no están las tablas del mosaico, solo los rombos"""
    figura, eje = plt.subplots(figsize=(7.5, 5.2))
    manejadores = []
    for nombre in CONFIGURACIONES:
        _, _, tabla, color = CONFIGURACIONES[nombre]
        if (carpeta_mosaico / tabla).exists():
            por_m = es.leer_escalabilidad(carpeta_mosaico / tabla)
            n = []
            t = []
            for m in sorted(por_m):
                n.append(por_m[m][0])
                t.append(tp.resumir_tiempos(por_m[m][1])[tp.TOTAL]["mediana_ms"] / 1000)
            eje.plot(n, t, "-o", color=color, linewidth=1.5, markersize=4)
        else:
            print(f"Aviso: no existe {carpeta_mosaico / tabla}; la figura va sin esa curva")
        for grupo in grupos:
            if grupo["clase"] != gr.TODAS and nombre in grupo["resumenes"]:
                segundos = grupo["resumenes"][nombre][tp.TOTAL]["mediana_ms"] / 1000
                eje.plot(grupo["n_min"], segundos, "D", color=color, markersize=8, markeredgecolor="black",
                         markeredgewidth=0.8, zorder=3)
        manejadores.append(Line2D([], [], color=color, linewidth=3, label=nombre))
    manejadores.append(Line2D([], [], color=GRIS, marker="o", linewidth=1.5, markersize=4, label="mosaico (SIGMA)"))
    manejadores.append(Line2D([], [], color="white", marker="D", linewidth=0, markersize=8, markerfacecolor="white",
                              markeredgecolor="black", label="sistemas reales"))

    eje.set_xscale("log")
    eje.set_yscale("log")
    eje.grid(which="major", color=REJILLA, linewidth=0.8)
    eje.set_axisbelow(True)
    for lado in ("top", "right"):
        eje.spines[lado].set_visible(False)
    eje.tick_params(colors=GRIS)
    eje.set_xlabel("número de partículas N", color=GRIS)
    eje.set_ylabel("tiempo por frame (s), mediana", color=GRIS)
    eje.legend(handles=manejadores, loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=9, ncol=3)
    figura.tight_layout()
    figuras.guardar_figura(figura, ruta)


def main():
    """Lee las medidas de los dos conjuntos y guarda las tablas, el texto y la figura"""
    argumentos = argparse.ArgumentParser(description="Sistemas grandes: CPU frente a GPU y dependencia con N")
    argumentos.add_argument("--carpeta", type=Path, default=CARPETA, help="carpeta de las medidas")
    argumentos.add_argument("--salida", type=Path, help="carpeta de salida (por defecto, la de las medidas)")
    argumentos.add_argument("--solo-figuras", action="store_true", help="solo la figura")
    argumentos.add_argument("--mosaico", type=Path, default=CARPETA_MOSAICO, help="escalabilidad por mosaico")
    argumentos.add_argument("--matriz-origen", type=Path, default=RUTA_ORIGEN, help="matriz de CPU de HSSS_2D")
    argumentos.add_argument("--etiquetas", type=Path, default=RUTA_ETIQUETAS, help="etiquetas por frame del bloque 2")
    opciones = argumentos.parse_args()
    carpeta = opciones.carpeta
    salida = opciones.salida or carpeta
    figuras.comprobar_salida(salida)

    grupos = []
    for conjunto in CONJUNTOS:
        claves, configuraciones, informacion = leer_conjunto(carpeta / conjunto)
        if len(configuraciones) == 0:
            print(f"Aviso: no hay medidas de {conjunto}; se salta")
            continue
        grupos += resumir_conjunto(conjunto, claves, configuraciones, informacion)
    if len(grupos) == 0:
        raise SystemExit(f"No hay medidas en {carpeta}")

    salida.mkdir(parents=True, exist_ok=True)
    dibujar(grupos, opciones.mosaico, salida / "comparar_grandes.png")
    if opciones.solo_figuras:
        print(f"Figura guardada en {salida}")
        return

    texto = texto_tiempos(grupos)
    caracteristicas = comparar_caracteristicas(carpeta, opciones.matriz_origen, opciones.etiquetas)
    if len(caracteristicas) > 0:
        texto += "\n" + texto_caracteristicas(caracteristicas)
    print(texto)
    (salida / "comparar_grandes.txt").write_text(texto + "\n", encoding="utf-8")
    mt.guardar_csv(salida / "comparar_grandes.csv", filas_tiempos(grupos))
    aceleraciones = filas_aceleracion(grupos)
    if len(aceleraciones) > 0:
        mt.guardar_csv(salida / "comparar_grandes_aceleracion.csv", aceleraciones)
    if len(caracteristicas) > 0:
        mt.guardar_csv(salida / "comparar_grandes_caracteristicas.csv", caracteristicas)
    print(f"\nGuardado en {salida}")


if __name__ == "__main__":
    main()
