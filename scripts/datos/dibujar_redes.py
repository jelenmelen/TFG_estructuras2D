"""
Dibuja las redes perfectas de redes.py para comprobar a ojo que están bien

Para la partícula del centro y para una de la esquina se marcan sus vecinas,
incluidas las que están al otro lado de la caja (condiciones periódicas)

USO (desde la carpeta raíz):    python scripts/datos/dibujar_redes.py
La figura se guardará en:       resultados/validacion/redes.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from estructuras2d import figuras
from estructuras2d.periodicidad import imagen_minima
from estructuras2d.redes import agitar, red_cuadrada, red_hexagonal


RAIZ = Path(__file__).resolve().parents[2]
RUIDO = 0.08        # desviación del ruido de las redes agitadas


def vecinas_a_mano(config, i, nj):
    """Desplazamientos de la partícula i a sus nj vecinas más cercanas, mirando todas (solo para dibujar)"""
    desplazamientos = imagen_minima(config.posiciones - config.posiciones[i], config.caja)
    distancias = np.linalg.norm(desplazamientos, axis=1)
    distancias[i] = np.inf                      # ella misma no cuenta
    indices = np.argsort(distancias)[:nj]
    return desplazamientos[indices]


def dibujar(ax, config, nj, titulo):
    """Dibuja una red y los enlaces de dos partículas con sus nj vecinas"""
    lx, ly = config.caja
    # borde de la caja
    ax.plot([0, lx, lx, 0, 0], [0, 0, ly, ly, 0], color="gray", linewidth=1)
    # partículas
    ax.scatter(config.posiciones[:, 0], config.posiciones[:, 1], s=25, color="steelblue")

    # partícula del centro y partícula de la esquina, con líneas a sus vecinas
    centro = np.argmin(np.linalg.norm(config.posiciones - config.caja / 2, axis=1))
    esquina = np.argmin(np.linalg.norm(config.posiciones, axis=1))
    for i, color in [(centro, "tab:red"), (esquina, "tab:orange")]:
        p = config.posiciones[i]
        for d in vecinas_a_mano(config, i, nj):
            ax.plot([p[0], p[0] + d[0]], [p[1], p[1] + d[1]], color=color, linewidth=2)
        ax.scatter(p[0], p[1], s=60, color=color, zorder=3)

    ax.set_title(titulo)
    ax.set_aspect("equal")       # misma escala en x e y, si no la red se deforma


def main():
    """Dibuja las cuatro redes y guarda la figura"""
    fig, ejes = plt.subplots(2, 2, figsize=(10, 10))
    dibujar(ejes[0, 0], red_cuadrada(8), 4, "Red cuadrada (4 vecinas)")
    dibujar(ejes[0, 1], red_hexagonal(8, 8), 6, "Red hexagonal (6 vecinas)")
    dibujar(ejes[1, 0], agitar(red_cuadrada(8), RUIDO), 4, f"Cuadrada agitada (sigma = {figuras.con_coma(RUIDO)})")
    dibujar(ejes[1, 1], agitar(red_hexagonal(8, 8), RUIDO), 6, f"Hexagonal agitada (sigma = {figuras.con_coma(RUIDO)})")
    fig.tight_layout()

    salida = RAIZ / "resultados" / "validacion" / "redes.png"
    salida.parent.mkdir(parents=True, exist_ok=True)
    figuras.guardar_figura(fig, salida)
    print(f"Figura guardada en {salida}")


if __name__ == "__main__":
    main()
