import importlib.util
from pathlib import Path

import numpy as np
import pytest

from estructuras2d import momentos_hu as mh
from estructuras2d import vecinos as v
from estructuras2d.redes import agitar, red_cuadrada

RUTA_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "validacion" / "sensibilidad_hu.py"


def _script():
    """Carga scripts/validacion/sensibilidad_hu.py como módulo"""
    especificacion = importlib.util.spec_from_file_location("sensibilidad_hu", RUTA_SCRIPT)
    modulo = importlib.util.module_from_spec(especificacion)
    especificacion.loader.exec_module(modulo)
    return modulo


# ---------------------------------------------------------------------------------------
#   ANCHURA DE LA GAUSSIANA EN PÍXELES
# ---------------------------------------------------------------------------------------
def test_sigma_en_pixeles_valores():
    # sigma / (2 (R + 3 sigma) / P): 0,35 * 32 / (2 * 3,55) en la referencia
    assert mh.sigma_en_pixeles() == pytest.approx(0.35 * 32 / 7.1)
    assert mh.sigma_en_pixeles() > 1
    # el aviso del cotutor: con P = 16 y R = 2,5 o 3,5 baja de un píxel
    assert mh.sigma_en_pixeles(3.5, 16) == pytest.approx(0.6154, abs=1e-4)
    assert mh.sigma_en_pixeles(2.5, 16) < 1
    assert mh.sigma_en_pixeles(1.5, 16) > 1


def test_sigma_en_pixeles_igual_que_la_imagen():
    # imagen de una sola gaussiana (sin vecinas): su desviación en píxeles, sqrt(mu20 / m00)
    caja = np.array([50.0, 50.0])
    pos = np.array([[10.0, 10.0], [30.0, 30.0]])
    d1 = 0.4
    vec = v.radio_kdtree(pos, caja, mh.RADIO_PARCHE * d1)
    imagen = mh.imagenes_parche(vec, d1)[0]
    c = np.arange(mh.PIXELES) - (mh.PIXELES - 1) / 2
    perfil = imagen.sum(axis=0)
    mu20 = np.sum(perfil * c**2)
    medida = np.sqrt(mu20 / perfil.sum())
    assert medida == pytest.approx(mh.sigma_en_pixeles(), rel=1e-6)


# ---------------------------------------------------------------------------------------
#   FUNCIONES DEL SCRIPT
# ---------------------------------------------------------------------------------------
def test_cambio_frente_referencia():
    sensibilidad = _script()
    X_ref = np.array([[0.0, 1.0], [2.0, 1.0], [4.0, 4.0]])
    mediana, maximo = sensibilidad.cambio_frente_referencia(X_ref, X_ref)
    assert np.all(mediana == 0) and np.all(maximo == 0)
    # una columna desplazada en su desviación da 1 en todos los frames
    X = X_ref.copy()
    X[:, 0] += np.std(X_ref[:, 0])
    mediana, maximo = sensibilidad.cambio_frente_referencia(X, X_ref)
    assert mediana[0] == pytest.approx(1.0) and maximo[0] == pytest.approx(1.0)
    assert mediana[1] == 0


def test_referencia_igual_que_resumir_hu():
    # la combinación (2,5, 32) es la de la matriz
    sensibilidad = _script()
    config = agitar(red_cuadrada(12), 0.08)
    caracteristicas, _ = sensibilidad.calcular_frame(config)
    d1 = v.distancia_primera_vecina(config.posiciones, config.caja)
    vecinos = v.radio_kdtree(config.posiciones, config.caja, mh.RADIO_PARCHE * d1)
    assert caracteristicas[sensibilidad.REFERENCIA] == mh.resumir_hu(vecinos, d1)
    assert len(caracteristicas) == 9


def test_girar_no_cambia_las_vecinas_originales():
    sensibilidad = _script()
    config = agitar(red_cuadrada(8), 0.08)
    d1 = v.distancia_primera_vecina(config.posiciones, config.caja)
    vecinos = v.radio_kdtree(config.posiciones, config.caja, mh.RADIO_PARCHE * d1)
    antes = vecinos.desplazamientos.copy()
    girados = sensibilidad.girar(vecinos, 0.4)
    assert np.array_equal(vecinos.desplazamientos, antes)
    assert np.allclose(np.linalg.norm(girados.desplazamientos, axis=2), vecinos.distancias)
