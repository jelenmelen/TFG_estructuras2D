import numpy as np
import pytest

from estructuras2d import ampliada as am
from estructuras2d import matriz as mt
from estructuras2d import momentos_hu as mh
from estructuras2d import vecinos as v
from estructuras2d.lectura import Configuracion
from estructuras2d.redes import agitar, red_cuadrada, red_hexagonal


def _histograma(config):
    """Histograma de |psi6| de una configuración, como array"""
    d1 = v.distancia_primera_vecina(config.posiciones, config.caja)
    vecinos = mt.buscar_vecinos_psi(config, d1)
    fila = am.histograma_psi6(vecinos)
    valores = []
    for b in range(am.TRAMOS_HISTOGRAMA):
        valores.append(fila[am.nombre_tramo(b)])
    return np.array(valores)


def test_nombres_y_columnas():
    fila = am.calcular_fila_ampliada(agitar(red_cuadrada(12), 0.05))
    nombres = am.nombres_ampliados()
    assert list(fila.keys()) == nombres
    assert len(set(nombres)) == len(nombres)
    # 3 radios x 8 órdenes x 8 estadísticos + 3 radios x 7 invariantes x 7 estadísticos + 10 tramos
    assert len(nombres) == 192 + 147 + 10
    assert np.all(np.isfinite(list(fila.values())))


def test_histograma_red_hexagonal_todo_en_el_ultimo_tramo():
    h = _histograma(red_hexagonal(12, 12))
    assert h[-1] == 1.0
    assert np.all(h[:-1] == 0)


def test_histograma_suma_1():
    h = _histograma(agitar(red_hexagonal(12, 12), 0.1))
    assert h.sum() == pytest.approx(1.0)
    assert np.all(h >= 0)


def test_histograma_sin_vecinas_no_cuenta():
    # dos partículas lejos: no tienen vecinas, psi6 es NaN y no se cuentan
    config = Configuracion(posiciones=np.array([[10.0, 10.0], [30.0, 30.0]]), caja=np.array([50.0, 50.0]))
    vecinos = v.radio_kdtree(config.posiciones, config.caja, 1.0)
    fila = am.histograma_psi6(vecinos)
    assert sum(fila.values()) == 0


def test_percentiles_en_red_perfecta():
    # en la red cuadrada todas las partículas tienen |psi4| = 1: los percentiles valen lo mismo que la media
    fila = am.calcular_fila_ampliada(red_cuadrada(12))
    for factor in am.FACTORES_RC:
        media = fila[am.nombre_psi(4, factor, "media")]
        assert media == pytest.approx(1.0)
        for q in am.PERCENTILES:
            assert fila[am.nombre_psi(4, factor, f"p{q}")] == pytest.approx(media)


def test_percentiles_ordenados():
    fila = am.calcular_fila_ampliada(agitar(red_hexagonal(12, 12), 0.1))
    for i in range(1, mh.N_HU + 1):
        anterior = -np.inf
        for q in am.PERCENTILES:
            valor = fila[am.nombre_hu(i, am.RADIOS_PARCHE[1], f"p{q}")]
            assert valor >= anterior
            anterior = valor


def test_columnas_comunes_iguales_que_la_matriz_base():
    config = agitar(red_cuadrada(12), 0.08)
    fila = am.calcular_fila_ampliada(config)
    base, _ = mt.calcular_fila(config)
    for nombre_base, nombre in am.columnas_base():
        assert fila[nombre] == pytest.approx(base[nombre_base], rel=1e-12, abs=1e-12)
    assert len(am.columnas_base()) == 26
