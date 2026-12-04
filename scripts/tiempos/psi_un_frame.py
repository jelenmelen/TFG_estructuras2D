"""
Referencia en CPU: psi_k en un frame de cada clase y tiempos de la búsqueda de vecinos

Para cada clase se coge el fichero de menor presión y temperatura (sin los de compresión) y su último frame
Se calcula:
    1. psi_4, psi_5, psi_6 y psi_12 con el Radio de Corte (rc = 1.3 * d1)
    2. lo mismo con un número fijo de vecinas (4, 5 y 6), para comparar criterios
    3. el tiempo de cada método de búsqueda de vecinos en ese frame

USO (desde la carpeta raíz):    python scripts/tiempos/psi_un_frame.py
La tabla se guardará en:        resultados/tiempos/psi_un_frame.txt
"""

import time
from pathlib import Path

import numpy as np

from estructuras2d import parametros_orden as po
from estructuras2d import vecinos as v
from estructuras2d.lectura import CLASES, leer_frames, listar_ficheros


RAIZ = Path(__file__).resolve().parents[2]
CARPETA_DATOS = RAIZ / "datos" / "HSSS_2D"
SALIDA = RAIZ / "resultados" / "tiempos" / "psi_un_frame.txt"


def elegir_ficheros(infos):
    """Un fichero por clase: el de menos presión (si hay empate: el de menor temperatura)
        Se saltan los ficheros de compresión (p12 -> p14)"""
    elegidos = {}
    for info in infos:
        if info.ruta.name.count("-l") > 1:      # fichero de compresión (p12 -> p14): se salta
            continue
        actual = elegidos.get(info.etiqueta)
        if actual is None or (info.presion, info.temperatura) < (actual.presion, actual.temperatura):
            elegidos[info.etiqueta] = info
    return elegidos


def cronometrar(funcion, repeticiones=5):
    """Mejor tiempo de varias ejecuciones, en milisegundos"""
    mejor = np.inf
    for _ in range(repeticiones):
        t0 = time.perf_counter()
        funcion()
        t = (time.perf_counter() - t0) * 1000
        mejor = min(mejor, t)
    return mejor


def fila_psi(nombre, vec):
    """Una línea de la tabla con la media de |psi_k| de cada parámetro de orden (4, 5, 6, 12)"""
    fila = po.resumir(vec)
    texto = f"  {nombre:<14}"
    for k in po.ORDENES:
        texto += f"  {fila[f'psi{k}_media']:6.3f}"
    return texto


def main():
    """Calcula las tablas y los tiempos y los guarda en resultados/tiempos/"""
    infos = listar_ficheros(CARPETA_DATOS)
    elegidos = elegir_ficheros(infos)
    lineas = []

    # psi_k con cada criterio:
    cabecera = f"  {'criterio':<14}"
    for k in po.ORDENES:
        cabecera += f"  {'psi' + str(k):>6}"

    for etiqueta in CLASES.values():        # FLUIDO, SQ, H, SIGMA, HEX
        info = elegidos[etiqueta]
        frames = leer_frames(info.ruta, frames=[-1])
        c = frames[0]
        d1 = v.distancia_primera_vecina(c.posiciones, c.caja)
        rc = v.FACTOR_RC * d1
        vec = v.radio_kdtree(c.posiciones, c.caja, rc)

        lineas.append(f"{etiqueta}  ({info.ruta.name}, N = {c.n_particulas}, d1 = {d1:.3f}, rc = {rc:.3f})")
        lineas.append(f"  vecinas por partícula: media {vec.n_vecinas.mean():.2f}, "
                      f"mín {vec.n_vecinas.min()}, máx {vec.n_vecinas.max()}")
        lineas.append(cabecera)
        lineas.append(fila_psi(f"radio {v.FACTOR_RC}*d1", vec))

        # nj = vecinas por partícula. No es el orden k de psi
        # 4, 5 y 6 vecinas como en la primera capa de cada clase. Con 12 se cogería la segunda capa
        for nj in (4, 5, 6):
            vec_fijas = v.fijas_kdtree(c.posiciones, c.caja, nj)
            lineas.append(fila_psi(f"{nj} fijas", vec_fijas))
        lineas.append("")

    # tiempos de la búsqueda con radio de corte (frame de SIGMA)
    frames = leer_frames(elegidos["SIGMA"].ruta, frames=[-1])
    c = frames[0]
    pos = c.posiciones
    caja = c.caja
    rc = v.radio_relativo(pos, caja)
    lineas.append(f"Tiempos de la búsqueda de vecinos (SIGMA, N = {c.n_particulas}, mejor de 5; los bucles, 1 vez)")

    t = cronometrar(lambda: v.radio_bucles(pos, caja, rc), repeticiones=1)   # muy lento: solo 1 vez
    lineas.append(f"  {'bucles Python':<22} {t:10.1f} ms")
    t = cronometrar(lambda: v.radio_fuerza_bruta(pos, caja, rc))
    lineas.append(f"  {'fuerza bruta NumPy':<22} {t:10.1f} ms")
    t = cronometrar(lambda: v.radio_celdas(pos, caja, rc))
    lineas.append(f"  {'listas de celdas':<22} {t:10.1f} ms")
    t = cronometrar(lambda: v.radio_kdtree(pos, caja, rc, hilos=1))
    lineas.append(f"  {'cKDTree, 1 hilo':<22} {t:10.1f} ms")
    t = cronometrar(lambda: v.radio_kdtree(pos, caja, rc, hilos=-1))
    lineas.append(f"  {'cKDTree, todos':<22} {t:10.1f} ms")

    texto = "\n".join(lineas)
    print(texto)
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    SALIDA.write_text(texto + "\n", encoding="utf-8")
    print(f"\nGuardado en {SALIDA}")


if __name__ == "__main__":
    main()
