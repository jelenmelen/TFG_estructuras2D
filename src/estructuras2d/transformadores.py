"""
TRANSFORMADORES DE SCIKIT-LEARN (versión en CPU)

Reciben una lista de configuraciones y devuelven una matriz de NumPy con una fila por configuración:
    - TransformadorPsi: las 12 características de psi_k
    - TransformadorHu:  las 14 características de los momentos de Hu
    - crear_union:      las 26, en el mismo orden que la matriz de características

No aprenden nada de los datos: fit no guarda nada. Dan lo mismo que la matriz precalculada, que es la que se usa
en los experimentos.

Se ejecuta en: CPU.
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import FeatureUnion

from . import matriz as mt
from . import momentos_hu as mh
from . import parametros_orden as po
from . import vecinos as v
from .lectura import Configuracion


# auto_wrap_output_keys=None: la salida es siempre un array de NumPy, aunque se configure pandas en scikit-learn
# (no se hereda: hay que ponerlo en cada clase)
class _TransformadorConfiguraciones(TransformerMixin, BaseEstimator, auto_wrap_output_keys=None):
    """Parte común: recorre las configuraciones y monta la matriz.
        Las clases que heredan definen _nombres y _calcular"""

    def __sklearn_tags__(self):
        """Indica a scikit-learn que no hace falta fit y que la entrada no es una matriz"""
        tags = super().__sklearn_tags__()
        tags.requires_fit = False
        tags.input_tags.two_d_array = False
        return tags

    def fit(self, X, y=None):
        """No aprende nada: solo está para poder usarlo en un Pipeline"""
        return self

    def transform(self, X):
        """Lista de Configuracion -> matriz (número de configuraciones, número de características)"""
        _comprobar_configuraciones(X)
        nombres = self._nombres()
        matriz = np.empty((len(X), len(nombres)), dtype=np.float64)
        for i in range(len(X)):
            config = X[i]
            d1 = v.distancia_primera_vecina(config.posiciones, config.caja, mt.HILOS)
            fila = self._calcular(config, d1)
            for j in range(len(nombres)):
                matriz[i, j] = fila[nombres[j]]
        return matriz

    def set_output(self, *, transform=None):
        """No cambia nada: la salida es siempre NumPy. Existe para que no falle set_output en un Pipeline o en la unión"""
        return self

    def get_feature_names_out(self, input_features=None):
        """Nombres de las columnas, en el orden en que salen"""
        return np.array(self._nombres(), dtype=object)


class TransformadorPsi(_TransformadorConfiguraciones, auto_wrap_output_keys=None):
    """Las 12 características de los parámetros de orden"""

    def _nombres(self):
        """Nombres de las columnas"""
        return mt.nombres_psi()

    def _calcular(self, config, d1):
        """Características de una configuración, en un diccionario"""
        vecinos_psi = mt.buscar_vecinos_psi(config, d1)
        return po.resumir(vecinos_psi)


class TransformadorHu(_TransformadorConfiguraciones, auto_wrap_output_keys=None):
    """Las 14 características de los momentos de Hu"""

    def _nombres(self):
        """Nombres de las columnas"""
        return mt.nombres_hu()

    def _calcular(self, config, d1):
        """Características de una configuración, en un diccionario"""
        vecinos_parche = mt.buscar_vecinos_parche(config, d1)
        return mh.resumir_hu(vecinos_parche, d1)


def _comprobar_configuraciones(X):
    """Error si no es una lista (o tupla) de Configuracion"""
    if not isinstance(X, (list, tuple)):
        raise TypeError(f"Se espera una lista de Configuracion, no {type(X).__name__}")
    for config in X:
        if not isinstance(config, Configuracion):
            raise TypeError(f"La lista solo puede tener Configuracion, no {type(config).__name__}")


def crear_union():
    """Une los dos transformadores: las 26 columnas, con los nombres de la matriz"""
    pasos = [("psi", TransformadorPsi()), ("hu", TransformadorHu())]
    union = FeatureUnion(pasos, verbose_feature_names_out=False)
    union.set_output(transform="default")       # NumPy, también si se configura pandas en scikit-learn
    return union
