"""
LECTURA DEL CONJUNTO DE DATOS

Cada fichero .nc es una simulación de LAMMPS: varios frames (instantáneas)
de las mismas partículas a una presión y una temperatura fijas.
El nombre del fichero indica la estructura, la presión y la temperatura:
    movie-l1.40-H-p12-T0.1.nc               estructura H, p = 12, T = 0.1
    movie-l1.40-H-p12-l1.40-H-p14-T0.1.nc   estructura H, p = 12 se comprime a p = 14, T = 0.1

Se ejecuta en: CPU.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import netCDF4
import numpy as np

from .periodicidad import envolver

# Código que aparece en el nombre del fichero : etiqueta de la clase
CLASES = {"FLU": "FLUIDO", "SQ": "SQ", "H": "H", "SIG": "SIGMA", "HEX": "HEX"}

# variables del fichero .nc que se usan
VARIABLES = ("coordinates", "cell_origin", "cell_lengths", "id")

# expresión regular para extraer la información del nombre del fichero ((?P<nombre>...) es un grupo con nombre)
# ayuda visual: movie-l[1.40]-[H]-p[12]-T[0.1].nc
# delta: diámetro de la corona / del núcleo (1.40 en el dataset HSSS_2D)
_PATRON = re.compile(
    r"movie-l(?P<delta>[\d.]+)-(?P<clase>[A-Z]+)-p(?P<p>[\d.]+)"    # movie-l1.40-H-p12
    r"(?:-l[\d.]+-[A-Z]+-p(?P<p_final>[\d.]+))?"                    # -l1.40-H-p14 (opcional, si se comprime)
    r"-T(?P<T>[\d.]+)\.nc$"                                         # -T0.1.nc
)

# Series mal etiquetadas en la simulación original. HEX-p40 se simuló en realidad a p = 60: su densidad
# coincide con la de HEX-p60 en las 9 temperaturas (cotutor, 03/12/2026; ver docs/DECISIONES.md, apartado 8).
# Solo cambia la serie, para no repartirlas entre entrenamiento y prueba; la presión sigue siendo la del nombre
SERIES_CORREGIDAS = {"HEX-p40": "HEX-p60"}


@dataclass
class InfoFichero:
    """Información que se saca del nombre de un fichero"""
    ruta: Path
    etiqueta: str        # SQ, HEX, H, SIGMA o FLUIDO
    presion: float       # la presión final, si se comprime
    temperatura: float
    serie: str           # grupo para la validación cruzada, p. ej. "H-p12"


@dataclass
class Configuracion:
    """Un frame: posiciones 2D dentro de la caja"""
    posiciones: np.ndarray   # (N, 2), dentro de [0, Lx) x [0, Ly)
    caja: np.ndarray         # (2,) = (Lx, Ly)

    @property
    def n_particulas(self):
        """Número de partículas, número de filas del array posiciones"""
        return self.posiciones.shape[0]


def info_fichero(ruta, corregir_series=True):
    """Extrae la información del nombre del fichero. La serie es "<etiqueta>-p<presión inicial>".
       Así, los ficheros H-p12 -> H-p14 caen en la serie H-p12, porque parten de su configuración.
       HEX-p40 va a la serie HEX-p60, porque se simuló a p = 60 (SERIES_CORREGIDAS). En total 21 series
       corregir_series: False para los datos que no son HSSS_2D (en HSSS_2D_nuevo, HEX-p40 sí está a p = 40)"""
    ruta = Path(ruta)
    m = _PATRON.match(ruta.name)    # ruta.name es el nombre del fichero, sin las carpetas
    if m is None:
        raise ValueError(f"Nombre de fichero no reconocido: {ruta.name}")
    if m["clase"] not in CLASES:
        raise ValueError(f"Clase no reconocida en el nombre: {ruta.name}")
    etiqueta = CLASES[m["clase"]]       # SQ, HEX, H, SIGMA o FLUIDO
    p_inicial = float(m["p"])           # presión inicial
    p_final = float(m["p_final"]) if m["p_final"] else p_inicial  # si no se comprime, p_final = p_inicial
    serie = f"{etiqueta}-p{m['p']}"
    if corregir_series and serie in SERIES_CORREGIDAS:
        serie = SERIES_CORREGIDAS[serie]
    return InfoFichero(
        ruta=ruta,
        etiqueta=etiqueta,
        presion=p_final,
        temperatura=float(m["T"]),
        serie=serie,
    )


def listar_ficheros(carpeta_datos, corregir_series=True):
    """Devuelve la información de todos los ficheros .nc que hay dentro de la carpeta
        (buscando también en las subcarpetas), ordenada por ruta (carpeta y nombre)
        corregir_series, como en info_fichero"""
    rutas = sorted(Path(carpeta_datos).rglob("*.nc"))   # rglob busca dentro de la carpeta y sus subcarpetas
    infos = []
    for ruta in rutas:
        infos.append(info_fichero(ruta, corregir_series))
    return infos                                         # devuelve una lista ordenada por ruta


def _leer_variables(ruta):
    """Lee las variables del fichero .nc que se usan y las devuelve en un diccionario"""
    datos = {}
    with netCDF4.Dataset(ruta) as ds:   # with cierra el fichero al salir del bloque
        ds.set_auto_mask(False)         # arrays normales de NumPy, no enmascarados
        for nombre in VARIABLES:
            datos[nombre] = ds.variables[nombre][:]  # [:] lee toda la variable
    return datos


def leer_frames(ruta, frames=None):
    """Lee los frames de un fichero y devuelve una lista de Configuracion.
       frames: None para leerlos todos, o una lista de índices, p. ej. [0] o [-1] (el último)."""
    datos = _leer_variables(ruta)
    coordenadas = datos["coordinates"]       # (n_frames, N, 3)

    if frames is None:
        frames = range(coordenadas.shape[0])

    configuraciones = []
    for f in frames:
        caja = datos["cell_lengths"][f, :2].astype(np.float64)    # (Lx, Ly)
        origen = datos["cell_origin"][f, :2].astype(np.float64)   # la caja no empieza en 0, sino aquí
        pos = coordenadas[f, :, :2].astype(np.float64)            # x, y (2D) de todas las partículas

        pos = pos - origen                       # la caja pasa a empezar en 0 (en LAMMPS no empieza en 0)
        orden = np.argsort(datos["id"][f])       # en este dataset ya vienen ordenadas, pero LAMMPS no lo garantiza
        pos = pos[orden]                         # se ordenan por id: la partícula i es la misma en todos los frames
        pos = envolver(pos, caja)                # todas dentro de la caja [0, Lx) x [0, Ly)

        configuraciones.append(Configuracion(posiciones=pos, caja=caja))
    return configuraciones
