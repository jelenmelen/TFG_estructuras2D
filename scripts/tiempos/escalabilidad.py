"""
Escalabilidad en CPU: tiempo por etapa de la fila de la matriz con un mosaico m x m de un frame real

USO (desde la carpeta raíz):
    python scripts/tiempos/escalabilidad.py [--hilos 1] [--clase SIGMA] [--m 1 2 4 8 16 24 32] [--repeticiones 3]
En el clúster: sbatch --cpus-per-task=1 slurm/cpu_escalabilidad.slurm y sbatch slurm/cpu_escalabilidad.slurm (16)
Los hilos de BLAS se fijan con OMP_NUM_THREADS y OPENBLAS_NUM_THREADS (el slurm los pone iguales a --hilos).

Para cada m: un cálculo de calentamiento sin medir y --repeticiones medidos. Los momentos de Hu van por lotes de
--lote partículas (el mismo que en GPU), porque con m = 32 las imágenes de todas a la vez no caben en memoria.

Se guarda en resultados/tiempos/escalabilidad/, con base = escalabilidad_<clase>_cpu_hilos_<N>:
    <base>.csv                  tiempos por etapa de cada m y repetición, y pico de memoria del proceso (MB)
    <base>_caracteristicas.csv  las 26 características de cada m (primera repetición)
    <base>_comprobacion.csv     diferencia con m = 1 (informativa)
    <base>_parametros.json      frame, m, repeticiones, lote, hilos y entorno
    <base>_resumen.txt          lo que se imprime
"""

import argparse
import time
from functools import partial
from pathlib import Path

from estructuras2d import escalabilidad as es
from estructuras2d import matriz as mt
from estructuras2d.lectura import leer_frames, listar_ficheros


RAIZ = Path(__file__).resolve().parents[2]
CARPETA_DATOS = RAIZ / "datos" / "HSSS_2D"
CARPETA_SALIDA = RAIZ / "resultados" / "tiempos" / "escalabilidad"
LOTE = 65536        # el mismo que gpu_matriz.LOTE (no se importa: ese módulo necesita CuPy)


def main():
    """Mide los tiempos de cada mosaico y guarda las tablas, los parámetros y el resumen"""
    argumentos = argparse.ArgumentParser(description="Escalabilidad por mosaico en CPU")
    argumentos.add_argument("--hilos", type=int, default=mt.HILOS, help="hilos de cKDTree (al menos 1)")
    argumentos.add_argument("--clase", choices=es.CLASES_MOSAICO, default=es.CLASES_MOSAICO[0])
    argumentos.add_argument("--m", type=int, nargs="+", default=list(es.M_MOSAICO), help="lados del mosaico")
    argumentos.add_argument("--repeticiones", type=int, default=3, help="cálculos medidos por cada m")
    argumentos.add_argument("--lote", type=int, default=LOTE, help="partículas por lote en los momentos de Hu")
    argumentos.add_argument("--salida", type=Path, default=CARPETA_SALIDA)
    opciones = argumentos.parse_args()
    if opciones.hilos < 1:
        argumentos.error("--hilos debe ser al menos 1")

    info = es.elegir_frame(listar_ficheros(CARPETA_DATOS), opciones.clase)
    t0 = time.perf_counter()
    config = leer_frames(info.ruta, frames=[-1])[0]
    t_lectura = time.perf_counter() - t0
    print(f"{info.ruta.name}, último frame, N = {config.n_particulas}", flush=True)

    calcular = partial(mt.calcular_fila, hilos=opciones.hilos, lote=opciones.lote)
    filas = []
    caracteristicas = {}
    for m in opciones.m:
        filas_m, caracteristicas_m = es.medir(config, calcular, [m], opciones.repeticiones)
        filas.extend(filas_m)
        caracteristicas.update(caracteristicas_m)
        print(f"  m = {m:>2}: N = {filas_m[0]['n_particulas']}, memoria máx. {es.memoria_max_mb():.0f} MB", flush=True)
    if 1 not in caracteristicas:
        caracteristicas[1] = calcular(config)[0]     # la referencia de la comprobación

    base = f"escalabilidad_{opciones.clase}_cpu_hilos_{opciones.hilos}"
    salida = opciones.salida
    comprobacion = es.guardar_medidas(salida, base, filas, caracteristicas, config.n_particulas, "float64")
    extra = {
        "escalabilidad_clase": opciones.clase,
        "escalabilidad_fichero": info.ruta.name,
        "escalabilidad_frame": "último",
        "escalabilidad_n_original": config.n_particulas,
        "escalabilidad_m": opciones.m,
        "escalabilidad_repeticiones": opciones.repeticiones,
        "calentamiento": "un cálculo sin medir antes de las repeticiones de cada m",
        "lote_hu": opciones.lote,
    }
    mt.guardar_parametros(salida / f"{base}_parametros.json", len(filas), t_lectura, extra, hilos=opciones.hilos)

    texto = f"CPU, hilos = {opciones.hilos}, {opciones.clase} ({info.ruta.name}, último frame)\n"
    texto += es.texto_medidas(filas, comprobacion)
    print(texto)
    (salida / f"{base}_resumen.txt").write_text(texto + "\n", encoding="utf-8")
    print(f"\nGuardado en {salida}")


if __name__ == "__main__":
    main()
