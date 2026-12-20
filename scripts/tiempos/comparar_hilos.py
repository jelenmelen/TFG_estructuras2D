"""
Escalado fuerte de la CPU: el bloque 2 (unas 520 000 partículas) con 1, 2, 4, 8 y 16 núcleos

Con la mediana por frame (frames 1 a 10, sin la lectura), en el total y en cada etapa:
    - aceleración S(p) = T1 / Tp y eficiencia E(p) = S(p) / p
    - ajuste de la ley de Amdahl, S(p) = 1 / (f + (1 - f) / p), a la aceleración del total: fracción secuencial f

USO (desde la carpeta raíz, después de slurm/cpu_grandes.slurm con cada número de núcleos):
    python scripts/tiempos/comparar_hilos.py [--carpeta resultados/tiempos/grandes/bloque2_grande]
    --salida: otra carpeta de salida; --solo-figuras: solo la figura, sin tablas
Si falta algún número de núcleos, se avisa y se sigue con los demás (el de 1 hace falta siempre: es T1).

Se guarda en --salida (por defecto, <carpeta>/hilos/):
    comparar_hilos.txt          lo que se imprime
    comparar_hilos.csv          mediana, aceleración y eficiencia por número de núcleos y etapa
    comparar_hilos_amdahl.csv   fracción secuencial, su error típico y la aceleración máxima 1 / f
    comparar_hilos.png          S(p) y E(p) del total, con la curva de Amdahl ajustada
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")       # solo se guardan las figuras, no hace falta pantalla
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from estructuras2d import figuras
from estructuras2d import grandes as gr
from estructuras2d import matriz as mt
from estructuras2d import tiempos as tp


RAIZ = Path(__file__).resolve().parents[2]
CARPETA = RAIZ / "resultados" / "tiempos" / "grandes" / "bloque2_grande"
NUCLEOS = (1, 2, 4, 8, 16)

AZUL = "#257de0"
NARANJA = "#f47230"
GRIS = "#666666"
REJILLA = "#e7e7e7"


# ---------------------------------------------------------------------------------------
#   CÁLCULO
# ---------------------------------------------------------------------------------------
def amdahl(p, f):
    """Aceleración con p núcleos según la ley de Amdahl, con una fracción secuencial f"""
    return 1 / (f + (1 - f) / p)


def ajustar_amdahl(nucleos, aceleraciones):
    """Fracción secuencial por mínimos cuadrados sobre S(p) y su error típico
        Solo entran los p > 1: S(1) = 1 por definición y contarlo bajaría el error sin aportar información
        Con un solo punto f sale exacta, sin error (NaN). Sin ninguno, las dos son NaN"""
    p = np.asarray(nucleos, dtype=float)
    s = np.asarray(aceleraciones, dtype=float)
    usar = p > 1
    p = p[usar]
    s = s[usar]
    if len(p) == 0:
        return np.nan, np.nan
    if len(p) == 1:
        # se despeja f de la ley
        f = (1 / s[0] - 1 / p[0]) / (1 - 1 / p[0])
        return float(f), np.nan
    parametros, covarianza = curve_fit(amdahl, p, s, p0=[0.5])
    return float(parametros[0]), float(np.sqrt(covarianza[0, 0]))


def leer_hilos(carpeta):
    """Tiempos de los números de núcleos que existen, solo con los frames 1 a 10
        Devuelve {p: resumen por etapa (tiempos.resumir_tiempos)} y el número de frames"""
    leidos = {}
    for p in NUCLEOS:
        ruta = carpeta / f"cpu_hilos_{p}" / "matriz_tiempos.csv"
        if not ruta.exists():
            print(f"Aviso: no existe {ruta}; se sigue sin {p} núcleos")
            continue
        leidos[p] = tp.leer_tiempos(ruta)
    if 1 not in leidos:
        raise SystemExit(f"Hace falta la medida con 1 núcleo en {carpeta}: sin T1 no hay aceleración")

    claves = leidos[1][0]
    alineados = tp.alinear_tiempos(leidos)
    grupos = gr.grupos(claves, gr.leer_informacion(carpeta / "cpu_hilos_1" / "matriz.csv"))
    mascara = grupos[next(iter(grupos))]        # el primero junta todas las clases, sin el frame 0
    resumenes = {}
    for p in alineados:
        medidos = {}
        for etapa in alineados[p]:
            medidos[etapa] = alineados[p][etapa][mascara]
        resumenes[p] = tp.resumir_tiempos(medidos)
    return resumenes, int(mascara.sum())


def leer_nodos(carpeta, nucleos):
    """Nodo de cada medida (primera línea de lscpu.txt), o "desconocido" si no está"""
    nodos = {}
    for p in nucleos:
        nodos[p] = "desconocido"
        ruta = carpeta / f"cpu_hilos_{p}" / "lscpu.txt"
        if ruta.exists():
            primera = ruta.read_text(encoding="utf-8").split("\n")[0]
            if primera.startswith("Nodo:"):
                nodos[p] = primera.split(":")[1].strip()
    return nodos


def calcular_escalado(resumenes):
    """Filas de comparar_hilos.csv: mediana, S(p) y E(p) de cada etapa y del total"""
    filas = []
    for p in resumenes:
        acelera = tp.aceleraciones(resumenes[1], resumenes[p], "mediana_ms")
        for etapa in resumenes[p]:
            filas.append({
                "nucleos": p,
                "etapa": etapa,
                "mediana_ms": resumenes[p][etapa]["mediana_ms"],
                "aceleracion": acelera[etapa],
                "eficiencia": acelera[etapa] / p,
            })
    return filas


def del_total(filas):
    """Núcleos, aceleración y eficiencia del total, como arrays"""
    nucleos = []
    aceleracion = []
    eficiencia = []
    for fila in filas:
        if fila["etapa"] == tp.TOTAL:
            nucleos.append(fila["nucleos"])
            aceleracion.append(fila["aceleracion"])
            eficiencia.append(fila["eficiencia"])
    return np.array(nucleos), np.array(aceleracion), np.array(eficiencia)


# ---------------------------------------------------------------------------------------
#   TABLA
# ---------------------------------------------------------------------------------------
def _tabla(titulo, filas, campo, formato, nucleos, etapas):
    """Tabla de texto de un campo: una fila por etapa y una columna por número de núcleos"""
    valores = {}
    for fila in filas:
        valores[(fila["nucleos"], fila["etapa"])] = fila[campo]
    cabecera = f"  {'etapa':<18}"
    for p in nucleos:
        cabecera += f"  {'p = ' + str(p):>10}"
    lineas = ["", titulo, cabecera]
    for etapa in etapas:
        linea = f"  {etapa:<18}"
        for p in nucleos:
            linea += f"  {valores[(p, etapa)]:>10{formato}}"
        lineas.append(linea)
    return lineas


def texto_escalado(filas, resumenes, n_frames, nodos, f, error):
    """Texto de comparar_hilos.txt"""
    nucleos = list(resumenes)
    etapas = tp.etapas(resumenes)
    lineas = [f"Escalado fuerte de la CPU: mediana de {n_frames} frames (1 a 10 de cada fichero; sin la lectura)"]
    for p in nucleos:
        lineas.append(f"  p = {p:<2}  nodo {nodos[p]}")
    if len(set(nodos.values())) > 1:
        lineas.append("  Aviso: las medidas no son todas del mismo nodo")
    lineas += _tabla("Tiempo por frame, mediana (ms)", filas, "mediana_ms", ".2f", nucleos, etapas)
    lineas += _tabla("Aceleración S(p) = T1 / Tp", filas, "aceleracion", ".3f", nucleos, etapas)
    lineas += _tabla("Eficiencia E(p) = S(p) / p", filas, "eficiencia", ".3f", nucleos, etapas)

    lineas += ["", "Ley de Amdahl ajustada al total: S(p) = 1 / (f + (1 - f) / p), mínimos cuadrados con p > 1"]
    if np.isnan(f):
        lineas.append("  sin ajuste: solo hay medida con 1 núcleo")
    elif np.isnan(error):
        lineas.append(f"  fracción secuencial f = {f:.4f} (con un solo punto no hay incertidumbre)")
    else:
        lineas.append(f"  fracción secuencial f = {f:.4f} ± {error:.4f} (error típico)")
    if f > 0:
        lineas.append(f"  aceleración máxima 1 / f = {1 / f:.3f}")
    return "\n".join(lineas)


# ---------------------------------------------------------------------------------------
#   FIGURA
# ---------------------------------------------------------------------------------------
def dibujar(nucleos, aceleracion, eficiencia, f, error, ruta):
    """S(p) y E(p) del total frente a p, con la curva de Amdahl ajustada"""
    figura, ejes = plt.subplots(1, 2, figsize=(9, 4))
    ejes[0].plot(nucleos, aceleracion, "o", color=AZUL, markersize=7, label="medido", zorder=3)
    ejes[1].plot(nucleos, eficiencia, "o", color=AZUL, markersize=7, label="medido", zorder=3)
    if not np.isnan(f):
        etiqueta = f"Amdahl, f = {figuras.con_coma(f, '.3f')}"
        if not np.isnan(error):
            etiqueta += f" ± {figuras.con_coma(error, '.3f')}"
        p = np.linspace(1, max(NUCLEOS), 200)
        ejes[0].plot(p, amdahl(p, f), color=NARANJA, linewidth=1.5, label=etiqueta)
        ejes[1].plot(p, amdahl(p, f) / p, color=NARANJA, linewidth=1.5, label=etiqueta)

    ejes[0].set_ylabel("aceleración S(p)", color=GRIS)
    ejes[1].set_ylabel("eficiencia E(p)", color=GRIS)
    ejes[1].set_ylim(0, 1.05)
    for eje in ejes:
        eje.set_xscale("log", base=2)
        eje.set_xticks(NUCLEOS, NUCLEOS)
        eje.set_xlabel("núcleos p", color=GRIS)
        eje.grid(color=REJILLA, linewidth=0.8)
        eje.set_axisbelow(True)
        for lado in ("top", "right"):
            eje.spines[lado].set_visible(False)
        eje.tick_params(colors=GRIS)
        eje.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=9, ncol=2)
    figura.tight_layout()
    figuras.guardar_figura(figura, ruta)


def main():
    """Lee las medidas de cada número de núcleos y guarda las tablas y la figura"""
    argumentos = argparse.ArgumentParser(description="Escalado fuerte de la CPU y ley de Amdahl")
    argumentos.add_argument("--carpeta", type=Path, default=CARPETA, help="carpeta con las cpu_hilos_N")
    argumentos.add_argument("--salida", type=Path, help="carpeta de salida (por defecto, <carpeta>/hilos)")
    argumentos.add_argument("--solo-figuras", action="store_true", help="solo la figura")
    opciones = argumentos.parse_args()
    salida = opciones.salida or opciones.carpeta / "hilos"
    figuras.comprobar_salida(salida)

    resumenes, n_frames = leer_hilos(opciones.carpeta)
    filas = calcular_escalado(resumenes)
    nucleos, aceleracion, eficiencia = del_total(filas)
    f, error = ajustar_amdahl(nucleos, aceleracion)

    salida.mkdir(parents=True, exist_ok=True)
    dibujar(nucleos, aceleracion, eficiencia, f, error, salida / "comparar_hilos.png")
    if opciones.solo_figuras:
        print(f"Figura guardada en {salida}")
        return

    texto = texto_escalado(filas, resumenes, n_frames, leer_nodos(opciones.carpeta, resumenes), f, error)
    print(texto)
    (salida / "comparar_hilos.txt").write_text(texto + "\n", encoding="utf-8")
    mt.guardar_csv(salida / "comparar_hilos.csv", filas)
    if not np.isnan(f):
        mt.guardar_csv(salida / "comparar_hilos_amdahl.csv", [{
            "fraccion_secuencial": f,
            "error_tipico": error,
            "aceleracion_maxima": 1 / f,
            "puntos": int(np.sum(nucleos > 1)),
        }])
    print(f"\nGuardado en {salida}")


if __name__ == "__main__":
    main()
