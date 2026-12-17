"""
Escalabilidad por mosaico: compara CPU (1 y 16 núcleos) y GPU (float64 y float32) frente al número de partículas

Lee las tablas de scripts/tiempos/escalabilidad.py y gpu_escalabilidad.py de una clase (las que falten se saltan
con un aviso) y resume, para cada m, las repeticiones con tiempos.resumir_tiempos: media y mediana por frame y total
de cada etapa. La aceleración de cada GPU frente a cada CPU es el cociente de las medianas por frame (el número de
repeticiones puede ser distinto en cada configuración).

USO (desde la carpeta raíz, después de cpu_escalabilidad.slurm y gpu_escalabilidad.slurm):
    python scripts/tiempos/comparar_escalabilidad.py [--clase SIGMA]
    --solo-figuras: no guarda las tablas; --carpeta: las medidas; --salida: otra carpeta de salida

Se guarda en resultados/tiempos/escalabilidad/ (o en --salida):
    escalabilidad_<clase>.txt                  lo que se imprime: tiempo total, aceleración y comprobación por m
    escalabilidad_<clase>.csv                  configuración, m, N, etapa, media y mediana por frame (ms) y total (s)
    escalabilidad_<clase>_aceleracion.csv      gpu, cpu, m, N, etapa y aceleración
    escalabilidad_<clase>.png                  log–log del tiempo total por frame frente a N
    escalabilidad_<clase>_etapas.png           lo mismo, por etapa
    escalabilidad_<clase>_comprobacion.png     diferencia máxima con m = 1 frente a m
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")       # solo se guardan las figuras, no hace falta pantalla
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

from estructuras2d import escalabilidad as es
from estructuras2d import figuras
from estructuras2d import matriz as mt
from estructuras2d import tiempos as tp


RAIZ = Path(__file__).resolve().parents[2]
CARPETA = RAIZ / "resultados" / "tiempos" / "escalabilidad"

# colores fijos: las CPU por el orden de --hilos-cpu (la primera azul y la segunda naranja) y cada GPU el suyo
COLORES_CPU = ("#257de0", "#f47230")
COLORES_GPU = {"GPU float64": "#00b894", "GPU float32": "#f2a600"}
GRIS = "#666666"
REJILLA = "#e7e7e7"
SUELO = 1e-20       # en la figura de la comprobación (escala logarítmica), las diferencias 0 se dibujan aquí


def configuraciones(clase, hilos_cpu):
    """{nombre: (base de los ficheros, color)}: las CPU de hilos_cpu (como mucho dos) y las dos GPU"""
    if len(hilos_cpu) > len(COLORES_CPU):
        raise SystemExit(f"Como mucho {len(COLORES_CPU)} valores en --hilos-cpu")
    nombres = {}
    for i in range(len(hilos_cpu)):
        hilos = hilos_cpu[i]
        nucleos = "núcleo" if hilos == 1 else "núcleos"
        nombres[f"CPU {hilos} {nucleos}"] = (f"escalabilidad_{clase}_cpu_hilos_{hilos}", COLORES_CPU[i])
    nombres["GPU float64"] = (f"gpu_escalabilidad_{clase}_float64", COLORES_GPU["GPU float64"])
    nombres["GPU float32"] = (f"gpu_escalabilidad_{clase}_float32", COLORES_GPU["GPU float32"])
    return nombres


def leer(carpeta, bases):
    """Tiempos y comprobación de las configuraciones que existen; avisa de las que faltan
        Devuelve {nombre: {m: (N, resumen)}}, {nombre: {m: comprobación}} y {nombre: color}"""
    resumenes = {}
    comprobaciones = {}
    colores = {}
    for nombre in bases:
        base, color = bases[nombre]
        ruta = carpeta / f"{base}.csv"
        if not ruta.exists():
            print(f"Aviso: no existe {ruta}; se salta {nombre}")
            continue
        por_m = es.leer_escalabilidad(ruta)
        resumenes[nombre] = {}
        for m in sorted(por_m):
            n, tiempos = por_m[m]
            resumenes[nombre][m] = (n, tp.resumir_tiempos(tiempos))
        ruta_comprobacion = carpeta / f"{base}_comprobacion.csv"
        if ruta_comprobacion.exists():
            comprobaciones[nombre] = es.leer_comprobacion(ruta_comprobacion)
        colores[nombre] = color
    return resumenes, comprobaciones, colores


def lista_m(resumenes):
    """Todos los m de todas las configuraciones, ordenados, y el N de cada uno"""
    n_por_m = {}
    for nombre in resumenes:
        for m in resumenes[nombre]:
            n_por_m[m] = resumenes[nombre][m][0]
    return sorted(n_por_m), n_por_m


def calcular_aceleraciones(resumenes, cpus, gpus):
    """{(gpu, cpu): {m: aceleraciones por etapa}}, con las medianas por frame, en los m que tienen las dos"""
    acelera = {}
    for gpu in gpus:
        for cpu in cpus:
            por_m = {}
            for m in resumenes[gpu]:
                if m in resumenes[cpu]:
                    por_m[m] = tp.aceleraciones(resumenes[cpu][m][1], resumenes[gpu][m][1], "mediana_ms")
            acelera[(gpu, cpu)] = por_m
    return acelera


def texto(clase, resumenes, acelera, comprobaciones):
    """Tablas por m: mediana del tiempo total por frame, aceleración en el total y diferencia con m = 1"""
    ms, n_por_m = lista_m(resumenes)
    nombres = list(resumenes)
    lineas = []
    lineas.append(f"Escalabilidad por mosaico, {clase}: tiempo total por frame (mediana de las repeticiones, ms)")
    cabecera = f"  {'m':>3}  {'N':>9}"
    for nombre in nombres:
        cabecera += f"  {nombre:>15}"
    lineas.append(cabecera)
    for m in ms:
        linea = f"  {m:>3}  {n_por_m[m]:>9}"
        for nombre in nombres:
            if m in resumenes[nombre]:
                linea += f"  {resumenes[nombre][m][1][tp.TOTAL]['mediana_ms']:>15.2f}"
            else:
                linea += f"  {'-':>15}"
        lineas.append(linea)

    lineas.append("")
    lineas.append("Aceleración de la GPU en el total (mediana de la CPU / mediana de la GPU)")
    cabecera = f"  {'m':>3}  {'N':>9}"
    for gpu, cpu in acelera:
        cabecera += f"  {gpu + ' / ' + cpu:>28}"
    lineas.append(cabecera)
    for m in ms:
        linea = f"  {m:>3}  {n_por_m[m]:>9}"
        for pareja in acelera:
            if m in acelera[pareja]:
                linea += f"  {acelera[pareja][m][tp.TOTAL]:>28.2f}"
            else:
                linea += f"  {'-':>28}"
        lineas.append(linea)

    lineas.append("")
    lineas.append("Comprobación (informativa): diferencia absoluta máxima de las 26 características con m = 1")
    lineas.append("  (entre paréntesis, los valores por encima de las tolerancias de comparacion.TOLERANCIAS;")
    lineas.append("  en float32 se espera que la diferencia crezca con m: las coordenadas llegan a ~m·L)")
    cabecera = f"  {'m':>3}"
    for nombre in comprobaciones:
        cabecera += f"  {nombre:>18}"
    lineas.append(cabecera)
    for m in ms:
        linea = f"  {m:>3}"
        for nombre in comprobaciones:
            if m in comprobaciones[nombre]:
                fila = comprobaciones[nombre][m]
                valor = f"{fila['abs_max']:.2e} ({fila['por_encima_de_tolerancia']})"
                linea += f"  {valor:>18}"
            else:
                linea += f"  {'-':>18}"
        lineas.append(linea)
    lineas.append("")
    lineas.append("Cada etapa por separado: escalabilidad_<clase>.csv y escalabilidad_<clase>_etapas.png")
    return "\n".join(lineas)


def filas_resumen(resumenes):
    """Filas de escalabilidad_<clase>.csv"""
    filas = []
    for nombre in resumenes:
        for m in resumenes[nombre]:
            n, resumen = resumenes[nombre][m]
            for etapa in resumen:
                fila = {"configuracion": nombre, "m": m, "n_particulas": n, "etapa": etapa}
                fila.update(resumen[etapa])
                filas.append(fila)
    return filas


def filas_aceleracion(acelera, n_por_m):
    """Filas de escalabilidad_<clase>_aceleracion.csv"""
    filas = []
    for gpu, cpu in acelera:
        por_m = acelera[(gpu, cpu)]
        for m in por_m:
            for etapa in por_m[m]:
                filas.append({"gpu": gpu, "cpu": cpu, "m": m, "n_particulas": n_por_m[m], "etapa": etapa,
                              "aceleracion": por_m[m][etapa]})
    return filas


def _serie(resumenes, nombre, etapa):
    """N y mediana por frame (s) de una etapa en una configuración, en los m en que está"""
    n = []
    t = []
    for m in resumenes[nombre]:
        numero, resumen = resumenes[nombre][m]
        if etapa in resumen:
            n.append(numero)
            t.append(resumen[etapa]["mediana_ms"] / 1000)
    return np.array(n), np.array(t)


def _formato(eje):
    """Ejes en escala log–log, rejilla y colores recesivos"""
    eje.set_xscale("log")
    eje.set_yscale("log")
    eje.grid(which="major", color=REJILLA, linewidth=0.8)
    eje.set_axisbelow(True)
    for lado in ("top", "right"):
        eje.spines[lado].set_visible(False)
    eje.tick_params(colors=GRIS)
    eje.yaxis.set_minor_formatter(NullFormatter())     # sin números en las marcas menores


def dibujar_total(clase, resumenes, colores, ruta):
    """Log–log de la mediana del tiempo total por frame frente a N, una línea por configuración, y una recta ∝ N"""
    figura, eje = plt.subplots(figsize=(7.5, 5.2))
    referencia = None
    for nombre in resumenes:
        n, t = _serie(resumenes, nombre, tp.TOTAL)
        eje.plot(n, t, "-o", color=colores[nombre], linewidth=2, markersize=6, label=nombre)
        if referencia is None:
            referencia = (n, t)
    n, t = referencia
    eje.plot(n, t[0] * n / n[0], "--", color=GRIS, linewidth=1, label="∝ N (desde el primer punto)")
    _formato(eje)
    eje.set_xlabel("número de partículas N", color=GRIS)
    eje.set_ylabel("tiempo por frame (s), mediana", color=GRIS)
    eje.set_title(f"Escalabilidad por mosaico ({clase})", loc="left", fontsize=11, pad=44)
    eje.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=9, ncol=3,
               borderaxespad=0.2, handletextpad=0.4)       # debajo del título
    figura.text(0.01, 0.005, f"Tabla: escalabilidad_{clase}.txt.", fontsize=8, color=GRIS)
    figura.tight_layout()
    figuras.guardar_figura(figura, ruta)


def dibujar_etapas(clase, resumenes, colores, ruta):
    """Un panel por etapa (y el total): mediana por frame frente a N, log–log"""
    etapas = tp.etapas(_ultimos_resumenes(resumenes))
    columnas = 5
    filas = int(np.ceil(len(etapas) / columnas))
    figura, ejes = plt.subplots(filas, columnas, figsize=(3.0 * columnas, 2.6 * filas + 0.8), squeeze=False,
                                sharex=True)
    for k in range(filas * columnas):
        eje = ejes[k // columnas, k % columnas]
        if k >= len(etapas):
            eje.set_visible(False)
            continue
        for nombre in resumenes:
            n, t = _serie(resumenes, nombre, etapas[k])
            if len(n) > 0:
                eje.plot(n, t, "-o", color=colores[nombre], linewidth=1.5, markersize=4, label=nombre)
        _formato(eje)
        eje.set_title(etapas[k], loc="left", fontsize=9)
    for c in range(columnas):
        ejes[-1, c].set_xlabel("N", color=GRIS)
    for f in range(filas):
        ejes[f, 0].set_ylabel("s por frame", color=GRIS)
    # la leyenda, con todas las configuraciones (no todas están en cada panel)
    manejadores = []
    for nombre in resumenes:
        manejadores.append(Line2D([], [], color=colores[nombre], marker="o", linewidth=1.5, markersize=4, label=nombre))
    figura.legend(handles=manejadores, loc="upper left", ncol=len(manejadores), frameon=False, fontsize=9,
                  bbox_to_anchor=(0.01, 0.97))
    figura.suptitle(f"Escalabilidad por etapa ({clase}), mediana por frame", x=0.01, ha="left", fontsize=11)
    figura.tight_layout(rect=(0, 0, 1, 0.92))
    figuras.guardar_figura(figura, ruta)


def _ultimos_resumenes(resumenes):
    """{configuración: resumen del mayor m}, para sacar la lista de etapas con tiempos.etapas"""
    ultimos = {}
    for nombre in resumenes:
        m = max(resumenes[nombre])
        ultimos[nombre] = resumenes[nombre][m][1]
    return ultimos


def dibujar_comprobacion(clase, comprobaciones, colores, ruta):
    """Diferencia absoluta máxima con m = 1 frente a m (escala logarítmica), una línea por configuración
        m = 1 no se dibuja: es la referencia (diferencia 0)"""
    figura, eje = plt.subplots(figsize=(7.5, 4.2))
    todos = []
    for nombre in comprobaciones:
        ms = []
        for m in sorted(comprobaciones[nombre]):
            if m > 1:
                ms.append(m)
                if m not in todos:
                    todos.append(m)
        diferencias = np.empty(len(ms))
        for i in range(len(ms)):
            diferencias[i] = max(comprobaciones[nombre][ms[i]]["abs_max"], SUELO)
        eje.plot(ms, diferencias, "-o", color=colores[nombre], linewidth=2, markersize=6, label=nombre)
    eje.set_xscale("log", base=2)
    eje.set_xticks(sorted(todos))
    eje.set_xticklabels(sorted(todos))
    eje.xaxis.set_minor_formatter(NullFormatter())
    eje.set_yscale("log")
    eje.grid(which="major", color=REJILLA, linewidth=0.8)
    eje.set_axisbelow(True)
    for lado in ("top", "right"):
        eje.spines[lado].set_visible(False)
    eje.tick_params(colors=GRIS)
    eje.set_xlabel("m (mosaico m × m)", color=GRIS)
    eje.set_ylabel("|mosaico − original|, máximo", color=GRIS)
    eje.set_title(f"Características del mosaico frente al frame original ({clase})", loc="left", fontsize=11,
                  pad=26)
    eje.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=9, ncol=len(comprobaciones),
               borderaxespad=0.2, handletextpad=0.4)
    figura.text(0.01, 0.005, f"Diferencias nulas en {SUELO:.0e}. Si dos configuraciones coinciden, una línea tapa "
                f"a la otra. Tabla: escalabilidad_{clase}.txt.", fontsize=8, color=GRIS)
    figura.tight_layout()
    figuras.guardar_figura(figura, ruta)


def main():
    """Lee las medidas de una clase, las resume y guarda las tablas y las figuras"""
    argumentos = argparse.ArgumentParser(description="Escalabilidad por mosaico: CPU frente a GPU")
    argumentos.add_argument("--clase", choices=es.CLASES_MOSAICO, default=es.CLASES_MOSAICO[0])
    argumentos.add_argument("--hilos-cpu", type=int, nargs="+", default=[1, 16], help="hilos de las medidas de CPU")
    argumentos.add_argument("--carpeta", type=Path, default=CARPETA, help="carpeta de las medidas")
    argumentos.add_argument("--salida", type=Path, help="carpeta de salida (por defecto, la de las medidas)")
    argumentos.add_argument("--solo-figuras", action="store_true", help="no guarda las tablas")
    opciones = argumentos.parse_args()
    clase = opciones.clase
    carpeta = opciones.carpeta
    salida = opciones.salida or carpeta
    figuras.comprobar_salida(salida)

    resumenes, comprobaciones, colores = leer(carpeta, configuraciones(clase, opciones.hilos_cpu))
    cpus = []
    gpus = []
    for nombre in resumenes:
        if nombre.startswith("CPU"):
            cpus.append(nombre)
        else:
            gpus.append(nombre)
    if len(cpus) == 0 or len(gpus) == 0:
        raise SystemExit("Hace falta al menos una tabla de escalabilidad de CPU y una de GPU")

    acelera = calcular_aceleraciones(resumenes, cpus, gpus)
    resultado = texto(clase, resumenes, acelera, comprobaciones)
    print(resultado)
    salida.mkdir(parents=True, exist_ok=True)
    if not opciones.solo_figuras:
        (salida / f"escalabilidad_{clase}.txt").write_text(resultado + "\n", encoding="utf-8")
        _, n_por_m = lista_m(resumenes)
        mt.guardar_csv(salida / f"escalabilidad_{clase}.csv", filas_resumen(resumenes))
        mt.guardar_csv(salida / f"escalabilidad_{clase}_aceleracion.csv", filas_aceleracion(acelera, n_por_m))
    dibujar_total(clase, resumenes, colores, salida / f"escalabilidad_{clase}.png")
    dibujar_etapas(clase, resumenes, colores, salida / f"escalabilidad_{clase}_etapas.png")
    dibujar_comprobacion(clase, comprobaciones, colores, salida / f"escalabilidad_{clase}_comprobacion.png")
    print(f"\nGuardado en {salida}")


if __name__ == "__main__":
    main()
