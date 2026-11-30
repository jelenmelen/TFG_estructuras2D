import numpy as np
import pytest

from estructuras2d import vecinos as v
from estructuras2d.lectura import leer_frames
from estructuras2d.redes import agitar, red_cuadrada, red_hexagonal


def _mismas_vecinas(a, b):
    """Comprueba que dos búsquedas dan las mismas vecinas para cada partícula"""
    assert a.mascara.shape[0] == b.mascara.shape[0]
    for i in range(a.mascara.shape[0]):
        vecinas_a = set(a.indices[i][a.mascara[i]])     # vecinas de la partícula i (sin las casillas vacías)
        vecinas_b = set(b.indices[i][b.mascara[i]])
        assert vecinas_a == vecinas_b


def _fluido(n=400, semilla=3):
    """Configuración desordenada (como un fluido) en una caja rectangular"""
    rng = np.random.default_rng(semilla)
    caja = np.array([20.0, 15.0])
    pos = rng.uniform(0, 1, (n, 2)) * caja
    return pos, caja


# ---------------------------------------------------------------------------------------
#   RESULTADOS CONOCIDOS EN REDES PERFECTAS
# ---------------------------------------------------------------------------------------
def test_red_cuadrada_tiene_4_vecinas_a_distancia_a():
    c = red_cuadrada(10, a=1.5)
    rc = v.radio_relativo(c.posiciones, c.caja)         # 1.3 * 1.5
    vec = v.radio_kdtree(c.posiciones, c.caja, rc)
    assert np.all(vec.n_vecinas == 4)
    assert np.allclose(vec.distancias[vec.mascara], 1.5)


def test_red_hexagonal_tiene_6_vecinas():
    c = red_hexagonal(12, 12)
    rc = v.radio_relativo(c.posiciones, c.caja)         # 1.3 * d1 = 1.3 (d1 = 1)
    vec = v.radio_kdtree(c.posiciones, c.caja, rc)
    assert np.all(vec.n_vecinas == 6)                   # dentro de 1.3 solo entran las 6 primeras vecinas


def test_d1_de_las_redes_perfectas():
    # en una red perfecta, d1 es exactamente la distancia a
    c = red_cuadrada(10, a=2.0)
    assert v.distancia_primera_vecina(c.posiciones, c.caja) == pytest.approx(2.0)
    c = red_hexagonal(10, 10, a=0.7)
    assert v.distancia_primera_vecina(c.posiciones, c.caja) == pytest.approx(0.7)


def test_vecina_al_otro_lado_de_la_caja():
    # dos partículas pegadas a bordes opuestos: son vecinas gracias a la caja periódica
    caja = np.array([10.0, 10.0])
    pos = np.array([[0.2, 5.0], [9.9, 5.0], [5.0, 5.0]])
    vec = v.radio_kdtree(pos, caja, 1.0)
    assert set(vec.indices[0][vec.mascara[0]]) == {1}
    assert np.allclose(vec.desplazamientos[0][vec.mascara[0]], [[-0.3, 0.0]])   # hacia la izquierda, no 9.7
    # la partícula 2 está sola en el centro: no tiene vecinas, su fila está vacía
    assert vec.n_vecinas[2] == 0
    assert np.all(vec.indices[2] == -1)


def test_distancias_coinciden_con_desplazamientos():
    pos, caja = _fluido()
    rc = v.radio_relativo(pos, caja)
    vec = v.radio_kdtree(pos, caja, rc)
    assert np.allclose(vec.distancias, np.linalg.norm(vec.desplazamientos, axis=2))
    assert np.all(vec.distancias[vec.mascara] < rc)                 # todas las vecinas a menos de rc
    assert np.all(vec.distancias[~vec.mascara] == 0)                # casillas vacías a 0


# ---------------------------------------------------------------------------------------
#   TODOS LOS MÉTODOS DAN LAS MISMAS VECINAS
# ---------------------------------------------------------------------------------------
def test_radio_bucles_igual_que_fuerza_bruta():
    c = agitar(red_cuadrada(8), 0.08)                   # red pequeña: los bucles son lentos
    rc = v.radio_relativo(c.posiciones, c.caja)
    _mismas_vecinas(v.radio_bucles(c.posiciones, c.caja, rc),
                    v.radio_fuerza_bruta(c.posiciones, c.caja, rc))


def test_radio_fuerza_bruta_igual_que_kdtree():
    pos, caja = _fluido()
    rc = v.radio_relativo(pos, caja)
    _mismas_vecinas(v.radio_fuerza_bruta(pos, caja, rc),
                    v.radio_kdtree(pos, caja, rc))


@pytest.mark.parametrize("factor", [1.3, 2.0, 3.1])    # varios radios: las celdas no encajan exacto en la caja
def test_radio_celdas_igual_que_fuerza_bruta(factor):
    pos, caja = _fluido()
    rc = v.radio_relativo(pos, caja, factor=factor)
    _mismas_vecinas(v.radio_celdas(pos, caja, rc),
                    v.radio_fuerza_bruta(pos, caja, rc))


def test_a_distancia_rc_exacta_no_es_vecina():
    # el corte es r < rc: en la red cuadrada, con rc = a, ninguna es vecina
    c = red_cuadrada(8, a=1.0)
    for buscar in (v.radio_bucles, v.radio_fuerza_bruta, v.radio_celdas, v.radio_kdtree):
        vec = buscar(c.posiciones, c.caja, 1.0)
        assert np.all(vec.n_vecinas == 0)


def test_radio_celdas_caja_demasiado_pequena():
    pos, caja = _fluido()
    with pytest.raises(ValueError):                     # el test pasa si salta el error
        v.radio_celdas(pos, caja, rc=6.0)               # 15 / 6 = 2 celdas en y: no hay 3


@pytest.mark.parametrize("nj", [4, 5, 6])               # el test se ejecuta 3 veces, una con cada nj
def test_fijas_fuerza_bruta_igual_que_kdtree(nj):
    c = agitar(red_hexagonal(14, 16), 0.08)             # agitada: las distancias ya no empatan
    _mismas_vecinas(v.fijas_fuerza_bruta(c.posiciones, c.caja, nj),
                    v.fijas_kdtree(c.posiciones, c.caja, nj))


def test_fijas_con_particulas_en_el_mismo_punto():
    # 0, 1 y 2 coinciden: ninguna puede salir como vecina de sí misma
    caja = np.array([10.0, 5.0])
    pos = np.array([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [3.0, 1.0], [4.0, 2.0]])
    for buscar in (v.fijas_fuerza_bruta, v.fijas_kdtree):
        vec = buscar(pos, caja, 1)
        for i in range(len(pos)):
            assert vec.indices[i, 0] != i


@pytest.mark.parametrize("nj", [0, 3, 4])               # con 3 partículas solo valen nj = 1 y nj = 2
def test_fijas_nj_no_valido(nj):
    caja = np.array([10.0, 5.0])
    pos = np.array([[1.0, 1.0], [5.0, 2.0], [8.0, 4.0]])
    with pytest.raises(ValueError):
        v.fijas_fuerza_bruta(pos, caja, nj)
    with pytest.raises(ValueError):
        v.fijas_kdtree(pos, caja, nj)


def test_varios_hilos_da_lo_mismo():
    c = agitar(red_cuadrada(30), 0.05)
    rc = v.radio_relativo(c.posiciones, c.caja)
    _mismas_vecinas(v.radio_kdtree(c.posiciones, c.caja, rc, hilos=1),
                    v.radio_kdtree(c.posiciones, c.caja, rc, hilos=-1))    # -1 = todos los núcleos


def test_con_un_frame_real(carpeta_datos):
    ruta = next(carpeta_datos.rglob("movie-l1.40-SIG-p10-T0.1.nc"))
    c = leer_frames(ruta, frames=[0])[0]
    rc = v.radio_relativo(c.posiciones, c.caja)
    vec = v.radio_kdtree(c.posiciones, c.caja, rc)
    _mismas_vecinas(v.radio_fuerza_bruta(c.posiciones, c.caja, rc), vec)
    _mismas_vecinas(v.radio_celdas(c.posiciones, c.caja, rc), vec)
    assert vec.n_vecinas.mean() == pytest.approx(5.0, abs=0.05)   # sigma: 5 vecinas por partícula
