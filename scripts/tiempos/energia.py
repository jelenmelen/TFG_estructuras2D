"""
Energía por configuración: medida en la GPU y estimada en la CPU

GPU: potencia de la tarjeta leída con nvidia-smi cada 100 ms (slurm/gpu_energia.slurm) e integrada por trapecios entre el
inicio y el fin de cada cálculo. La ventana es el proceso entero: arranque, compilación de los kernels, lectura, cálculo y
escritura. Las repeticiones de un mismo cálculo se suman.
CPU: ESTIMACIÓN con el TDP del Xeon Gold 6548Y+ (250 W por procesador de 32 núcleos), proporcional a los núcleos usados,
por el tiempo ya medido de cálculo y lectura. Se presenta como cota superior (DECISIONES, apartado 13, con sus reservas).

USO (desde la carpeta raíz, después de slurm/gpu_energia.slurm):
    python scripts/tiempos/energia.py [--carpeta resultados/tiempos/energia] [--tiempos resultados/tiempos]
    --tiempos: carpeta con los tiempos de CPU (cpu_hilos_N/ y grandes/bloque2_grande/cpu_hilos_N/)
    --salida: otra carpeta de salida; --solo-figuras: solo la figura, sin tablas
Si falta algún tiempo de CPU, se avisa y se sigue con lo demás.

Lee de --carpeta:
    gpu_potencia.csv    hora local y potencia (W), sin cabecera
    marcas.csv          conjunto, tipo, repetición, inicio y fin (segundos Unix) y desfase de la hora local (+0100)
    <conjunto>/rep_<n>/ matriz y tiempos de cada cálculo (gpu_generar_matriz.py)
Se guarda en --salida (por defecto, --carpeta):
    energia.txt         lo que se imprime
    energia.csv         una fila por conjunto y configuración
    energia.png         energía por configuración
"""

import argparse
import csv
import json
from datetime import datetime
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
CARPETA = CARPETA_TIEMPOS / "energia"

TDP = 250.0                 # W por procesador (Xeon Gold 6548Y+)
NUCLEOS_PROCESADOR = 32
JULIOS_KWH = 3.6e6
HUECO_MAXIMO = 1.0          # s entre dos muestras de potencia; con más se avisa

REPOSO = "reposo"
MEDIDA = "medida"
ESTIMACION = "estimación (cota superior)"
# conjunto : (nombre en la figura, tiempos de CPU dentro de --tiempos)
CONJUNTOS = {
    "bloque2_grande": ("Bloque 2 (unas 520 000 partículas)", "grandes/bloque2_grande"),
    "original": ("Conjunto original (unas 2000 partículas)", "."),
}
NUCLEOS_CPU = (1, 16)
COLORES = {
    "CPU 1 núcleo": "#257de0",
    "CPU 16 núcleos": "#f47230",
    "GPU float64": "#00b894",
    "GPU float32": "#f2a600",
}
GRIS = "#666666"
REJILLA = "#e7e7e7"


# ---------------------------------------------------------------------------------------
#   CÁLCULO
# ---------------------------------------------------------------------------------------
def segundos_unix(hora, desfase):
    """Hora local de nvidia-smi (2026/12/20 13:27:58.123) en segundos Unix. desfase: el de date +%z (+0100)"""
    return datetime.strptime(f"{hora.strip()} {desfase}", "%Y/%m/%d %H:%M:%S.%f %z").timestamp()


def integrar(t, potencia, inicio, fin):
    """Energía (J) entre inicio y fin por trapecios: t en s, en orden, y potencia en W
        En los bordes de la ventana la potencia se interpola. Error si las muestras no cubren la ventana"""
    if fin <= inicio:
        raise ValueError(f"La ventana no vale: inicio = {inicio}, fin = {fin}")
    if len(t) == 0 or t[0] > inicio or t[-1] < fin:
        raise ValueError("Las muestras de potencia no cubren la ventana")
    dentro = (t > inicio) & (t < fin)
    bordes = np.interp([inicio, fin], t, potencia)
    tiempos = np.concatenate(([inicio], t[dentro], [fin]))
    valores = np.concatenate((bordes[:1], potencia[dentro], bordes[1:]))
    if np.diff(tiempos).max() > HUECO_MAXIMO:
        print(f"Aviso: hay huecos de más de {HUECO_MAXIMO} s entre las muestras de potencia")
    return float(np.trapezoid(valores, tiempos))


def por_configuracion(energia, n):
    """Energía por configuración (J) y configuraciones por kWh"""
    julios = energia / n
    return julios, JULIOS_KWH / julios


def potencia_cpu(nucleos):
    """Potencia estimada de la CPU (W): la parte del TDP que corresponde a los núcleos usados"""
    return TDP * nucleos / NUCLEOS_PROCESADOR


# ---------------------------------------------------------------------------------------
#   LECTURA
# ---------------------------------------------------------------------------------------
def leer_marcas(ruta):
    """Filas de marcas.csv, con inicio y fin como números"""
    marcas = []
    with open(ruta, newline="", encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            fila["inicio"] = float(fila["inicio"])
            fila["fin"] = float(fila["fin"])
            marcas.append(fila)
    return marcas


def leer_potencia(ruta, desfase):
    """Muestras de gpu_potencia.csv: segundos Unix y potencia (W), en orden
        Solo la última línea puede estar cortada (nvidia-smi se para a mitad); en las demás es un error"""
    lineas = ruta.read_text(encoding="utf-8").strip().split("\n")
    t = []
    potencia = []
    for i in range(len(lineas)):
        try:
            hora, vatios = lineas[i].split(",")
            segundos = segundos_unix(hora, desfase)
            valor = float(vatios)
        except ValueError:
            if i == len(lineas) - 1:
                break
            raise ValueError(f"Línea {i + 1} de {ruta} no válida: {lineas[i]!r}") from None
        t.append(segundos)
        potencia.append(valor)
    t = np.array(t)
    potencia = np.array(potencia)
    orden = np.argsort(t, kind="stable")
    return t[orden], potencia[orden]


def leer_calculo(ruta_tiempos, ruta_parametros):
    """Número de configuraciones y segundos de cálculo y de lectura de una matriz (con el frame 0)"""
    claves, tiempos = tp.leer_tiempos(ruta_tiempos)
    with open(ruta_parametros, encoding="utf-8") as f:
        lectura = json.load(f)["t_lectura_total_s"]
    return len(claves), tp.resumir_tiempos(tiempos)[tp.TOTAL]["total_s"], lectura


# ---------------------------------------------------------------------------------------
#   FILAS DE LA TABLA
# ---------------------------------------------------------------------------------------
def filas_gpu(carpeta):
    """Una fila por conjunto y precisión, con las repeticiones sumadas"""
    marcas = leer_marcas(carpeta / "marcas.csv")
    t, potencia = leer_potencia(carpeta / "gpu_potencia.csv", marcas[0]["desfase"])

    reposo = None
    sumas = {}
    for marca in marcas:
        segundos = marca["fin"] - marca["inicio"]
        energia = integrar(t, potencia, marca["inicio"], marca["fin"])
        if marca["conjunto"] == REPOSO:
            reposo = energia / segundos
            continue
        clave = (marca["conjunto"], marca["tipo"])
        if clave not in sumas:
            sumas[clave] = {"n": 0, "lanzamientos": 0, "segundos": 0.0, "calculo": 0.0, "lectura": 0.0, "energia": 0.0}
        de_la_matriz = carpeta / marca["conjunto"] / f"rep_{marca['repeticion']}"
        n, calculo, lectura = leer_calculo(de_la_matriz / f"gpu_matriz_tiempos_{marca['tipo']}.csv",
                                           de_la_matriz / f"gpu_matriz_parametros_{marca['tipo']}.json")
        suma = sumas[clave]
        suma["n"] += n
        suma["lanzamientos"] += 1
        suma["segundos"] += segundos
        suma["calculo"] += calculo
        suma["lectura"] += lectura
        suma["energia"] += energia
    if reposo is None:
        raise ValueError("Falta la medida en reposo en marcas.csv")

    filas = []
    for conjunto, tipo in sumas:
        suma = sumas[(conjunto, tipo)]
        sobre_reposo = suma["energia"] - reposo * suma["segundos"]
        julios, por_kwh = por_configuracion(suma["energia"], suma["n"])
        filas.append({
            "conjunto": conjunto,
            "configuracion": f"GPU {tipo}",
            "origen": MEDIDA,
            "lanzamientos": suma["lanzamientos"],
            "configuraciones": suma["n"],
            "segundos": suma["segundos"],
            "segundos_calculo": suma["calculo"],
            "segundos_lectura": suma["lectura"],
            "potencia_reposo_w": reposo,
            "potencia_media_w": suma["energia"] / suma["segundos"],
            "energia_j": suma["energia"],
            "energia_sobre_reposo_j": sobre_reposo,
            "j_por_configuracion": julios,
            "j_sobre_reposo_por_configuracion": sobre_reposo / suma["n"],
            "configuraciones_por_kwh": por_kwh,
        })
    return filas


def filas_cpu(carpeta_tiempos):
    """Una fila por conjunto y número de núcleos: estimación con el TDP. El reposo no se conoce (vacío)"""
    filas = []
    for conjunto in CONJUNTOS:
        for nucleos in NUCLEOS_CPU:
            carpeta = carpeta_tiempos / CONJUNTOS[conjunto][1] / f"cpu_hilos_{nucleos}"
            if not (carpeta / "matriz_tiempos.csv").exists():
                print(f"Aviso: no existe {carpeta / 'matriz_tiempos.csv'}; se sigue sin esa estimación")
                continue
            n, calculo, lectura = leer_calculo(carpeta / "matriz_tiempos.csv", carpeta / "matriz_parametros.json")
            nombre = "CPU 1 núcleo"
            if nucleos > 1:
                nombre = f"CPU {nucleos} núcleos"
            segundos = calculo + lectura
            energia = potencia_cpu(nucleos) * segundos
            julios, por_kwh = por_configuracion(energia, n)
            filas.append({
                "conjunto": conjunto,
                "configuracion": nombre,
                "origen": ESTIMACION,
                "lanzamientos": 1,
                "configuraciones": n,
                "segundos": segundos,
                "segundos_calculo": calculo,
                "segundos_lectura": lectura,
                "potencia_reposo_w": "",
                "potencia_media_w": potencia_cpu(nucleos),
                "energia_j": energia,
                "energia_sobre_reposo_j": "",
                "j_por_configuracion": julios,
                "j_sobre_reposo_por_configuracion": "",
                "configuraciones_por_kwh": por_kwh,
            })
    return filas


def texto_energia(filas):
    """Texto de energia.txt: una tabla por conjunto y las notas"""
    # campo : (cabecera, ancho, formato)
    columnas = {
        "configuraciones": ("config.", 8, "d"),
        "segundos": ("tiempo (s)", 10, ".1f"),
        "segundos_calculo": ("cálculo (s)", 11, ".1f"),
        "segundos_lectura": ("lectura (s)", 11, ".1f"),
        "potencia_reposo_w": ("reposo (W)", 10, ".1f"),
        "potencia_media_w": ("media (W)", 9, ".1f"),
        "energia_j": ("energía (J)", 11, ".0f"),
        "energia_sobre_reposo_j": ("sobre reposo (J)", 16, ".0f"),
        "j_por_configuracion": ("J/config.", 10, ".3f"),
        "j_sobre_reposo_por_configuracion": ("sobre reposo", 12, ".3f"),
        "configuraciones_por_kwh": ("config./kWh", 12, ".0f"),
    }
    lineas = ["Energía por configuración"]
    for conjunto in CONJUNTOS:
        cabecera = f"  {'':<16}"
        for campo in columnas:
            titulo, ancho, _ = columnas[campo]
            cabecera += f"  {titulo:>{ancho}}"
        lineas += ["", CONJUNTOS[conjunto][0], cabecera + "  origen"]
        for fila in filas:
            if fila["conjunto"] != conjunto:
                continue
            linea = f"  {fila['configuracion']:<16}"
            for campo in columnas:
                _, ancho, formato = columnas[campo]
                if fila[campo] == "":
                    linea += f"  {'-':>{ancho}}"
                else:
                    linea += f"  {fila[campo]:>{ancho}{formato}}"
            lineas.append(linea + f"  {fila['origen']}")
    lineas += [
        "",
        "GPU: medida con nvidia-smi (solo la tarjeta). El tiempo es el del proceso entero: arranque, compilación de los",
        "  kernels, lectura, cálculo y escritura, sumando los lanzamientos. Config./kWh, con la energía total.",
        f"CPU: ESTIMACIÓN y cota superior, no una medida: {TDP:.0f} W (TDP) por procesador de {NUCLEOS_PROCESADOR} núcleos, "
        "proporcional",
        "  a los núcleos usados, por el tiempo de cálculo y lectura (sin el arranque). Con 1 núcleo, que sea cota superior",
        "  es discutible: con turbo y la parte común del procesador puede gastar más que su parte del TDP.",
    ]
    return "\n".join(lineas)


# ---------------------------------------------------------------------------------------
#   FIGURA
# ---------------------------------------------------------------------------------------
def dibujar(filas, ruta):
    """Energía por configuración: un panel por conjunto, en escala logarítmica. Huecos, los estimados"""
    nombres = list(COLORES)
    figura, ejes = plt.subplots(1, len(CONJUNTOS), figsize=(10, 3.4), sharey=True)
    for eje, conjunto in zip(ejes, CONJUNTOS):
        for fila in filas:
            if fila["conjunto"] != conjunto:
                continue
            julios = fila["j_por_configuracion"]
            color = COLORES[fila["configuracion"]]
            relleno = color
            if fila["origen"] == ESTIMACION:
                relleno = "white"
            y = nombres.index(fila["configuracion"])
            eje.plot(julios, y, "o", color=color, markersize=9, markerfacecolor=relleno, markeredgewidth=2)
            eje.annotate(figuras.con_coma(julios, ".3g" if julios < 100 else ".0f"), (julios, y), xytext=(0, 9),
                         textcoords="offset points", ha="center", fontsize=9, color=GRIS)
        eje.set_xscale("log")
        eje.margins(x=0.15)
        eje.set_title(CONJUNTOS[conjunto][0], loc="left", fontsize=10)
        eje.set_xlabel("energía por configuración (J)", color=GRIS)
        eje.grid(axis="x", color=REJILLA, linewidth=0.8)
        eje.set_axisbelow(True)
        for lado in ("top", "right"):
            eje.spines[lado].set_visible(False)
        eje.tick_params(colors=GRIS)
    ejes[0].set_yticks(range(len(nombres)), nombres)
    ejes[0].set_ylim(len(nombres) - 0.5, -0.7)      # la CPU arriba
    figura.text(0.01, 0.01, "Relleno: medido (nvidia-smi). Hueco: estimación con el TDP, cota superior.", fontsize=8,
                color=GRIS)
    figura.tight_layout(rect=(0, 0.05, 1, 1))
    figuras.guardar_figura(figura, ruta)


def main():
    """Calcula la energía de cada configuración y guarda las tablas y la figura"""
    argumentos = argparse.ArgumentParser(description="Energía por configuración: GPU medida y CPU estimada")
    argumentos.add_argument("--carpeta", type=Path, default=CARPETA, help="medidas de slurm/gpu_energia.slurm")
    argumentos.add_argument("--tiempos", type=Path, default=CARPETA_TIEMPOS, help="carpeta de los tiempos de CPU")
    argumentos.add_argument("--salida", type=Path, help="carpeta de salida (por defecto, --carpeta)")
    argumentos.add_argument("--solo-figuras", action="store_true", help="solo la figura")
    opciones = argumentos.parse_args()
    salida = opciones.salida or opciones.carpeta
    figuras.comprobar_salida(salida)
    if not (opciones.carpeta / "marcas.csv").exists():
        raise SystemExit(f"No hay medidas de energía en {opciones.carpeta}")

    filas = filas_cpu(opciones.tiempos) + filas_gpu(opciones.carpeta)
    salida.mkdir(parents=True, exist_ok=True)
    dibujar(filas, salida / "energia.png")
    if opciones.solo_figuras:
        print(f"Figura guardada en {salida}")
        return

    texto = texto_energia(filas)
    print(texto)
    (salida / "energia.txt").write_text(texto + "\n", encoding="utf-8")
    mt.guardar_csv(salida / "energia.csv", filas)
    print(f"\nGuardado en {salida}")


if __name__ == "__main__":
    main()
