"""
Formato común de las figuras de la memoria: 300 dpi y coma decimal en todos los números (decisión 12 de
docs/DECISIONES.md)

Los scripts de figuras usan con_coma para los números que escriben (títulos, leyendas y anotaciones) y guardar_figura
para guardar, que pone la coma en los ejes.

Se ejecuta en: CPU.
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.ticker import ScalarFormatter


DPI = 300
PUNTO_DECIMAL = re.compile(r"\d\.\d")


def con_coma(numero, formato="g"):
    """Número con coma decimal, como en la memoria"""
    return format(numero, formato).replace(".", ",")


class FormatoComa(ScalarFormatter):
    """El formato numérico por defecto de matplotlib, con coma decimal (sin depender del idioma del sistema)"""

    def __call__(self, x, pos=None):
        """Número de una marca del eje"""
        return super().__call__(x, pos).replace(".", ",")

    def get_offset(self):
        """Factor de escala o desplazamiento que se escribe al final del eje"""
        return super().get_offset().replace(".", ",")


def ejes_con_coma(figura):
    """Coma decimal en los ejes con el formato numérico por defecto (también las barras de color)
        Los logarítmicos y los que tienen las etiquetas puestas a mano no se tocan"""
    for ejes in figura.axes:
        for eje in (ejes.xaxis, ejes.yaxis):
            if type(eje.get_major_formatter()) is ScalarFormatter:
                eje.set_major_formatter(FormatoComa())


def numeros_con_punto(figura):
    """Textos de la figura ya dibujada que tienen un punto entre dos cifras"""
    encontrados = []
    for elemento in figura.findobj(Text):
        texto = elemento.get_text()
        if elemento.get_visible() and PUNTO_DECIMAL.search(texto):
            encontrados.append(texto)
    return encontrados


def comprobar_salida(carpeta):
    """Error si la carpeta está en resultados/ladon/: lo que se trae de Ladón no se sobrescribe"""
    partes = Path(carpeta).resolve().parts
    for i in range(len(partes) - 1):
        if partes[i] == "resultados" and partes[i + 1] == "ladon":
            raise ValueError(f"No se escribe en resultados/ladon/: {carpeta}. Hay que dar otra carpeta con --salida")


def guardar_figura(figura, ruta):
    """Guarda la figura con el formato de la memoria y la cierra. Avisa si queda algún número con punto"""
    comprobar_salida(Path(ruta).parent)
    ejes_con_coma(figura)
    figura.savefig(ruta, dpi=DPI)
    for texto in numeros_con_punto(figura):
        print(f"Aviso: número con punto en {ruta}: {texto!r}")
    plt.close(figura)
