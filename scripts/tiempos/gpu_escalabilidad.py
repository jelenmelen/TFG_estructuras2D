"""
Escalabilidad en GPU: tiempo por etapa de la fila de la matriz con un mosaico m x m de un frame real

USO (desde la carpeta raíz, en un nodo de GPU):
    python scripts/tiempos/gpu_escalabilidad.py --tipo float64 [--clase SIGMA] [--m 1 2 4 8 16 24 32] [--repeticiones 3]
En el clúster: sbatch slurm/gpu_escalabilidad.slurm (float64 y float32)

Para cada m: un cálculo de calentamiento sin medir y --repeticiones medidos (con la GPU sincronizada en cada etapa,
como en gpu_matriz). Los momentos de Hu van por lotes de --lote partículas.

Se guarda en resultados/tiempos/escalabilidad/, con base = gpu_escalabilidad_<clase>_<tipo>:
    <base>.csv                  tiempos por etapa de cada m y repetición, pico de memoria del proceso y del pool de
                                CuPy en la GPU (MB)
    <base>_caracteristicas.csv  las 26 características de cada m (primera repetición)
    <base>_comprobacion.csv     diferencia con m = 1 (informativa)
    <base>_parametros.json      frame, m, repeticiones, lote, GPU y entorno
    <base>_resumen.txt          lo que se imprime
"""

import argparse
import time
from functools import partial
from pathlib import Path

import numpy as np

from estructuras2d import escalabilidad as es
from estructuras2d import gpu_matriz as gm
from estructuras2d import matriz as mt
from estructuras2d.lectura import leer_frames, listar_ficheros


RAIZ = Path(__file__).resolve().parents[2]
CARPETA_DATOS = RAIZ / "datos" / "HSSS_2D"
CARPETA_SALIDA = RAIZ / "resultados" / "tiempos" / "escalabilidad"
TIPOS = {"float64": np.float64, "float32": np.float32}


def main():
    """Mide los tiempos de cada mosaico en la GPU y guarda las tablas, los parámetros y el resumen"""
    argumentos = argparse.ArgumentParser(description="Escalabilidad por mosaico en GPU")
    argumentos.add_argument("--tipo", choices=list(TIPOS), default="float64", help="precisión del cálculo")
    argumentos.add_argument("--clase", choices=es.CLASES_MOSAICO, default=es.CLASES_MOSAICO[0])
    argumentos.add_argument("--m", type=int, nargs="+", default=list(es.M_MOSAICO), help="lados del mosaico")
    argumentos.add_argument("--repeticiones", type=int, default=3, help="cálculos medidos por cada m")
    argumentos.add_argument("--lote", type=int, default=gm.LOTE, help="partículas por lote en los momentos de Hu")
    argumentos.add_argument("--salida", type=Path, default=CARPETA_SALIDA)
    opciones = argumentos.parse_args()
    tipo = TIPOS[opciones.tipo]

    info = es.elegir_frame(listar_ficheros(CARPETA_DATOS), opciones.clase)
    t0 = time.perf_counter()
    config = leer_frames(info.ruta, frames=[-1])[0]
    t_lectura = time.perf_counter() - t0
    print(f"{info.ruta.name}, último frame, N = {config.n_particulas}", flush=True)

    calcular = partial(gm.calcular_fila, tipo=tipo, lote=opciones.lote)
    filas = []
    caracteristicas = {}
    for m in opciones.m:
        filas_m, caracteristicas_m = es.medir(config, calcular, [m], opciones.repeticiones, gm.memoria_gpu)
        filas.extend(filas_m)
        caracteristicas.update(caracteristicas_m)
        print(f"  m = {m:>2}: N = {filas_m[0]['n_particulas']}, memoria del pool de la GPU "
              f"{filas_m[-1]['gpu_memoria_pool_mb']:.0f} MB", flush=True)
    if 1 not in caracteristicas:
        caracteristicas[1] = calcular(config)[0]     # la referencia de la comprobación

    base = f"gpu_escalabilidad_{opciones.clase}_{opciones.tipo}"
    salida = opciones.salida
    comprobacion = es.guardar_medidas(salida, base, filas, caracteristicas, config.n_particulas, opciones.tipo)
    extra = gm.parametros_gpu(tipo, opciones.lote)
    extra.update({
        "escalabilidad_clase": opciones.clase,
        "escalabilidad_fichero": info.ruta.name,
        "escalabilidad_frame": "último",
        "escalabilidad_n_original": config.n_particulas,
        "escalabilidad_m": opciones.m,
        "escalabilidad_repeticiones": opciones.repeticiones,
        "calentamiento": "un cálculo sin medir antes de las repeticiones de cada m",
    })
    mt.guardar_parametros(salida / f"{base}_parametros.json", len(filas), t_lectura, extra)

    texto = f"GPU, {opciones.tipo}, lote de Hu = {opciones.lote}, {opciones.clase} ({info.ruta.name}, último frame)\n"
    texto += es.texto_medidas(filas, comprobacion)
    print(texto)
    (salida / f"{base}_resumen.txt").write_text(texto + "\n", encoding="utf-8")
    print(f"\nGuardado en {salida}")


if __name__ == "__main__":
    main()
