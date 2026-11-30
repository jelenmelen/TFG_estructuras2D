import numpy as np
import pytest

from estructuras2d import distribucion_radial as dr
from estructuras2d import vecinos as v
from estructuras2d.lectura import Configuracion
from estructuras2d.redes import agitar, red_cuadrada, red_hexagonal


def test_gas_ideal_g_es_1():
    # partículas al azar: g(r) = 1 a todas las distancias, salvo el ruido
    rng = np.random.default_rng(0)
    caja = np.array([80.0, 60.0])
    c = Configuracion(rng.uniform(0, 1, (20000, 2)) * caja, caja)
    r, g = dr.calcular_g_r(c)
    lejos = r > 1.0             # cerca hay pocas parejas y mucho ruido
    assert g[lejos].mean() == pytest.approx(1.0, abs=0.02)


def test_picos_de_la_red_cuadrada():
    # 4 vecinas a distancia 1 y otras 4 a distancia raíz de 2, y ninguna más hasta 2
    a = 1.5
    c = red_cuadrada(20, a=a)
    r, g = dr.calcular_g_r(c)
    densidad = 1 / a**2
    anillo = 2 * np.pi * r * dr.INTERVALO * a**2            # área aproximada de cada anillo
    n_vecinas = g * densidad * anillo                       # vecinas en cada intervalo

    primera = (r > 0.9) & (r < 1.1)
    segunda = (r > 1.3) & (r < 1.5)
    hueco = (r > 1.1) & (r < 1.3)
    assert n_vecinas[primera].sum() == pytest.approx(4.0, abs=0.05)
    assert n_vecinas[segunda].sum() == pytest.approx(4.0, abs=0.05)
    assert np.all(g[hueco] == 0)


def test_g_no_cambia_al_escalar():
    c = agitar(red_hexagonal(20, 20), 0.05)
    grande = Configuracion(1.7 * c.posiciones, 1.7 * c.caja)
    _, g = dr.calcular_g_r(c)
    _, g_grande = dr.calcular_g_r(grande)
    assert np.allclose(g, g_grande, rtol=1e-6, atol=0.2)    # una pareja en el borde puede cambiar de intervalo


def test_primer_minimo_esta_entre_las_dos_capas():
    # en la cuadrada las capas están en 1 y 1.41: el mínimo debe caer entre ellas, sin vecinas
    c = agitar(red_cuadrada(30), 0.04)
    r, g = dr.calcular_g_r(c)
    posicion, altura = dr.primer_minimo(r, g)
    assert 1.1 < posicion < 1.4
    assert altura < dr.HUECO


def test_valor_en_interpola():
    # en una recta, el valor en 1.3 (entre los centros 1.295 y 1.305) es el de la recta
    r = np.arange(0.005, 3.0, 0.01)
    g = 2 * r + 1
    assert dr.valor_en(r, g, 1.3) == pytest.approx(3.6, abs=1e-6)


def test_porcentaje_esperadas():
    # en la cuadrada perfecta: con 1.3 entran las 4 vecinas, y con 1.5 también las de la diagonal
    porcentajes = dr.porcentaje_esperadas(red_cuadrada(12), [1.3, 1.5], 4)
    assert np.allclose(porcentajes, [100.0, 0.0])


def test_sobrantes_y_perdidas():
    n_vecinas = np.array([4, 5, 6])
    sobran, faltan = dr.sobrantes_y_perdidas(n_vecinas, 5)
    assert sobran == pytest.approx(100 * 1 / 15)            # a la primera le sobra 1 de las 15 elegidas
    assert faltan == pytest.approx(100 * 1 / 15)            # a la última le falta 1 de las 15 de dentro


def test_porcentaje_cambian():
    # la 1 tiene dos vecinas (0 y 2). Si se aleja cambian las tres, y la 1 solo cuenta una vez
    caja = np.array([20.0, 20.0])
    pos = np.array([[1.0, 1.0], [2.0, 1.0], [1.5, 1.8], [10.0, 10.0], [11.0, 10.0]])
    movida = pos.copy()
    movida[1] = [6.0, 1.0]
    antes = v.radio_kdtree(pos, caja, 1.5)
    despues = v.radio_kdtree(movida, caja, 1.5)
    assert dr.porcentaje_cambian(antes, antes) == 0
    assert dr.porcentaje_cambian(antes, despues) == 60
