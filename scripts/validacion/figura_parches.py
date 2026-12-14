"""
Figuras de los parches de Hu para la memoria, con los parámetros de la matriz (R = 2,5 * d1, sigma = 0,35 * d1,
P = 32 y la ventana ampliada [-(R + 3 sigma), R + 3 sigma]; decisión 2 de docs/DECISIONES.md)

1. Un parche por clase (2 x 5): último frame de un fichero de cada clase (los de validar_hu.py) y la partícula más
   cercana al centro de la caja. Arriba, las partículas de alrededor (con la periodicidad aplicada), la central en
   rojo y la circunferencia de radio R; abajo, su imagen P x P y phi1 a phi3 (sin logaritmo).
2. Ventana de la imagen: la misma partícula de H con la ventana [-R, R] de la carta (las gaussianas del borde quedan
   cortadas por los lados del cuadrado) y con la ventana ampliada.

USO (desde la carpeta raíz):    python scripts/validacion/figura_parches.py
Se guarda en resultados/validacion/: parches_por_clase.png y parches_ventana.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")       # solo se guardan las figuras, no hace falta pantalla
import matplotlib.pyplot as plt
import numpy as np

from estructuras2d import matriz as mt
from estructuras2d import momentos_hu as mh
from estructuras2d import vecinos as v
from estructuras2d.lectura import leer_frames
from estructuras2d.periodicidad import imagen_minima


RAIZ = Path(__file__).resolve().parents[2]
CARPETA_DATOS = RAIZ / "datos" / "HSSS_2D"
CARPETA_SALIDA = RAIZ / "resultados" / "validacion"

# un fichero por clase (los de validar_hu.py), en el orden de las columnas de la figura
FICHEROS = {
    "FLUIDO": "movie-l1.40-FLU-p5-T0.2.nc",
    "SQ": "movie-l1.40-SQ-p6-T0.1.nc",
    "HEX": "movie-l1.40-HEX-p40-T0.1.nc",
    "H": "movie-l1.40-H-p8-T0.1.nc",
    "SIGMA": "movie-l1.40-SIG-p10-T0.1.nc",
}
CLASE_VENTANA = "H"
# nombre de cada clase en los títulos de la figura (la etiqueta del código va entre paréntesis)
NOMBRES = {
    "FLUIDO": "Fluido",
    "SQ": "Cuadrada",
    "HEX": "Hexagonal",
    "H": "Fase H",
    "SIGMA": r"Fase $\sigma$",
}


def con_coma(numero, formato):
    """Número con coma decimal, como en la memoria"""
    return format(numero, formato).replace(".", ",")


def parche_central(nombre):
    """Último frame de un fichero, d1, vecinas del parche y la partícula más cercana al centro de la caja"""
    ruta = next(CARPETA_DATOS.rglob(nombre))
    config = leer_frames(ruta, frames=[-1])[0]
    d1 = v.distancia_primera_vecina(config.posiciones, config.caja)
    vecinos = mt.buscar_vecinos_parche(config, d1)
    distancia_centro = np.linalg.norm(config.posiciones - config.caja / 2, axis=1)
    i = int(np.argmin(distancia_centro))
    return config, d1, mh.filas_lote(vecinos, i, i + 1), i


def borde_ventana(margen=mh.MARGEN):
    """Mitad del lado de la ventana de la imagen, en unidades de d1: R + margen * sigma"""
    return mh.RADIO_PARCHE + margen * mh.SIGMA


def etiquetar_ejes(eje):
    """Etiquetas de los ejes: posiciones relativas a la partícula central, en unidades de d1"""
    eje.set_xlabel("x / $d_1$")
    eje.set_ylabel("y / $d_1$")


def dibujar_alrededor(eje, config, i, d1):
    """Partículas en la ventana alrededor de la i (azul), la i (rojo) y la circunferencia de radio R, en unidades
        de d1"""
    borde = borde_ventana()
    relativas = imagen_minima(config.posiciones - config.posiciones[i], config.caja)
    relativas = relativas / d1
    dentro = np.all(np.abs(relativas) <= borde, axis=1)
    dentro[i] = False
    eje.scatter(relativas[dentro, 0], relativas[dentro, 1], s=18, color="tab:blue")
    eje.scatter([0.0], [0.0], s=30, color="red", zorder=3)
    eje.add_patch(plt.Circle((0.0, 0.0), mh.RADIO_PARCHE, fill=False, color="red", lw=1.5))
    eje.set_xlim(-borde, borde)
    eje.set_ylim(-borde, borde)
    eje.set_aspect("equal")
    etiquetar_ejes(eje)


def dibujar_imagen(eje, imagen, borde):
    """Imagen del parche en grises, con la misma extensión que las posiciones (en unidades de d1, y hacia arriba)"""
    eje.imshow(imagen, cmap="gray", origin="lower", extent=(-borde, borde, -borde, borde))
    eje.set_aspect("equal")
    etiquetar_ejes(eje)


def figura_por_clase(ruta):
    """Un parche por clase: posiciones arriba e imagen abajo"""
    fig, ejes = plt.subplots(2, len(FICHEROS), figsize=(16, 8), layout="constrained")
    columna = 0
    for clase, nombre in FICHEROS.items():
        config, d1, vecinos, i = parche_central(nombre)
        imagenes = mh.imagenes_parche(vecinos, d1)
        h = mh.momentos_hu(imagenes)[0]
        n = int(vecinos.mascara.sum()) + 1      # las vecinas y la central

        arriba = ejes[0, columna]
        dibujar_alrededor(arriba, config, i, d1)
        arriba.set_title(f"{NOMBRES[clase]} ({clase})\nparche: R = 2,5$\\cdot d_1$ ($d_1$ = {con_coma(d1, '.3f')})", fontsize=10)

        abajo = ejes[1, columna]
        dibujar_imagen(abajo, imagenes[0], borde_ventana())
        abajo.set_title(f"imagen {mh.PIXELES} x {mh.PIXELES} ({n} partículas)\n"
                        rf"$\varphi_1$ = {con_coma(h[0], '.2e')}, $\varphi_2$ = {con_coma(h[1], '.2e')}" "\n"
                        rf"$\varphi_3$ = {con_coma(h[2], '.2e')}", fontsize=9)
        columna += 1
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def figura_ventana(ruta):
    """La misma partícula con la ventana [-R, R] y con la ampliada [-(R + 3 sigma), R + 3 sigma]"""
    _, d1, vecinos, _ = parche_central(FICHEROS[CLASE_VENTANA])
    radio = mh.RADIO_PARCHE
    fig, ejes = plt.subplots(1, 2, figsize=(9, 4.6), layout="constrained")
    margenes = (0, mh.MARGEN)
    borde_ampliado = con_coma(borde_ventana(), ".2f")
    titulos = ("ventana [-R, R]: las gaussianas del borde\nquedan cortadas por los lados del cuadrado",
               r"ventana ampliada [-(R + 3$\sigma_g$), R + 3$\sigma_g$]" "\n"
               rf"(R + 3$\sigma_g$ = {borde_ampliado}$\cdot d_1$; en naranja, la ventana [-R, R])")
    for i in range(len(margenes)):
        imagen = mh.imagenes_parche(vecinos, d1, margen=margenes[i])[0]
        borde = borde_ventana(margenes[i])
        dibujar_imagen(ejes[i], imagen, borde)
        ejes[i].add_patch(plt.Circle((0.0, 0.0), radio, fill=False, color="red", lw=1.2))
        ejes[i].set_title(titulos[i], fontsize=10)
    # en la ampliada, el cuadrado [-R, R] de la otra ventana
    ejes[1].add_patch(plt.Rectangle((-radio, -radio), 2 * radio, 2 * radio, fill=False, color="tab:orange",
                                    lw=1.2, ls="--", label="ventana [-R, R] del panel izquierdo"))
    ejes[1].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"{CLASE_VENTANA}, una partícula: imagen {mh.PIXELES} x {mh.PIXELES} con R = 2,5$\\cdot d_1$ "
                 f"(circunferencia roja; $d_1$ = {con_coma(d1, '.3f')})")
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def main():
    """Dibuja y guarda las dos figuras"""
    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    figura_por_clase(CARPETA_SALIDA / "parches_por_clase.png")
    figura_ventana(CARPETA_SALIDA / "parches_ventana.png")
    print(f"Guardado en {CARPETA_SALIDA}")


if __name__ == "__main__":
    main()
