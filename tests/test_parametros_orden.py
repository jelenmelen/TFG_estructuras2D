import numpy as np
import pytest

from estructuras2d import parametros_orden as po
from estructuras2d import vecinos as v
from estructuras2d.lectura import Configuracion, leer_frames
from estructuras2d.periodicidad import envolver
from estructuras2d.redes import agitar, red_cuadrada, red_hexagonal


def _vecinos(config):
    """Vecinas con el criterio del TFG: radio de corte rc = 1.3 * d1"""
    rc = v.radio_relativo(config.posiciones, config.caja)
    return v.radio_kdtree(config.posiciones, config.caja, rc)


# ---------------------------------------------------------------------------------------
#   RESULTADOS CONOCIDOS EN REDES PERFECTAS
# ---------------------------------------------------------------------------------------
def test_red_cuadrada_psi4_es_1():
    vec = _vecinos(red_cuadrada(10))
    psi4 = po.psi_k(vec, 4)
    assert np.allclose(np.abs(psi4), 1.0)           # todas las partículas
    assert po.psi_global(psi4) == pytest.approx(1.0)


def test_red_hexagonal_psi6_es_1():
    vec = _vecinos(red_hexagonal(12, 12))
    psi6 = po.psi_k(vec, 6)
    assert np.allclose(np.abs(psi6), 1.0)
    assert po.psi_global(psi6) == pytest.approx(1.0)


def test_red_hexagonal_psi4_es_0():
    # 6 enlaces a 60 grados: con k = 4 los términos se anulan entre sí
    vec = _vecinos(red_hexagonal(12, 12))
    assert np.allclose(np.abs(po.psi_k(vec, 4)), 0.0, atol=1e-12)


def test_ambas_redes_tienen_psi12_1():
    # 12 es múltiplo de 4 y de 6: psi_12 no distingue cuadrada de hexagonal
    vec_c = _vecinos(red_cuadrada(10))
    vec_h = _vecinos(red_hexagonal(12, 12))
    assert np.allclose(np.abs(po.psi_k(vec_c, 12)), 1.0)
    assert np.allclose(np.abs(po.psi_k(vec_h, 12)), 1.0)


def test_red_agitada_psi_baja_pero_sigue_alto():
    # con ruido el orden baja un poco, pero sigue cerca de 1
    vec = _vecinos(agitar(red_hexagonal(14, 16), 0.05))
    media = po.resumir(vec)["psi6_media"]
    assert 0.9 < media < 1.0


# ---------------------------------------------------------------------------------------
#   INVARIANCIAS
# ---------------------------------------------------------------------------------------
def test_invariante_a_traslaciones():
    # mover todas las partículas lo mismo no cambia los ángulos de los enlaces
    c = agitar(red_cuadrada(12), 0.08)
    movida = c.posiciones + np.array([3.7, -1.2])
    c2 = Configuracion(envolver(movida, c.caja), c.caja)   # se vuelve a meter en la caja
    a = po.resumir(_vecinos(c))
    b = po.resumir(_vecinos(c2))
    for nombre in a:
        assert a[nombre] == pytest.approx(b[nombre])


def test_modulo_invariante_a_rotaciones():
    # girar un ángulo alfa multiplica psi_k por exp(i k alfa): el módulo no cambia
    c = agitar(red_hexagonal(12, 12), 0.08)
    vec = _vecinos(c)
    alfa = 0.4
    giro = np.array([[np.cos(alfa), -np.sin(alfa)],
                     [np.sin(alfa),  np.cos(alfa)]])
    vec.desplazamientos = vec.desplazamientos @ giro.T   # se giran los enlaces
    for k in po.ORDENES:
        antes = po.psi_k(_vecinos(c), k)
        despues = po.psi_k(vec, k)
        assert np.allclose(np.abs(antes), np.abs(despues))
        assert np.allclose(despues, antes * np.exp(1j * k * alfa))


# ---------------------------------------------------------------------------------------
#   CASOS ESPECIALES
# ---------------------------------------------------------------------------------------
def test_particula_sin_vecinas_da_nan():
    caja = np.array([10.0, 10.0])
    pos = np.array([[1.0, 1.0], [2.0, 1.0], [6.0, 6.0]])   # la 2 está sola
    vec = v.radio_kdtree(pos, caja, 1.5)
    psi = po.psi_k(vec, 4)
    assert np.isnan(psi[2])
    assert not np.isnan(psi[0])
    fila = po.resumir(vec)
    assert fila["psi4_media"] == pytest.approx(1.0)  # la NaN no cuenta en la media


@pytest.mark.filterwarnings("ignore::RuntimeWarning")    # NumPy avisa al hacer la media de solo NaN
def test_resumir_sin_ninguna_vecina_da_nan():
    caja = np.array([10.0, 10.0])
    pos = np.array([[1.0, 1.0], [6.0, 6.0]])
    fila = po.resumir(v.radio_kdtree(pos, caja, 1.0))
    for nombre in fila:
        assert np.isnan(fila[nombre])


def test_solo_usa_xp(monkeypatch):
    # sin np en el módulo ni en los valores por defecto: si una función no usa o no pasa xp, falla
    vec = _vecinos(agitar(red_hexagonal(10, 10), 0.08))
    esperado = po.resumir(vec)
    monkeypatch.setattr(po, "np", None)
    for funcion in (po.psi_k, po.psi_global, po.resumir):
        monkeypatch.setattr(funcion, "__defaults__", funcion.__defaults__[:-1] + (None,))     # xp es el último
    assert po.resumir(vec, xp=np) == esperado
    assert po.psi_global(po.psi_k(vec, 6, xp=np), xp=np) == esperado["psi6_global"]


def test_float32_se_mantiene():
    # el complejo sigue la precisión de entrada: complex64 con float32 (como en la GPU), complex128 con float64
    vec = _vecinos(agitar(red_hexagonal(10, 10), 0.08))
    vec.mascara[0] = False                          # una partícula sin vecinas: su NaN también es complex64
    psi64 = po.psi_k(vec, 6)
    vec.desplazamientos = vec.desplazamientos.astype(np.float32)
    psi32 = po.psi_k(vec, 6)
    assert psi64.dtype == np.complex128
    assert psi32.dtype == np.complex64
    assert np.isnan(psi32[0])
    assert np.allclose(psi32[1:], psi64[1:], rtol=1e-5, atol=1e-6)


def test_red_hexagonal_con_ny_impar():
    # con ny impar la red no encaja en la caja periódica
    with pytest.raises(ValueError):
        red_hexagonal(8, 7)


def test_resumir_tiene_tres_columnas_por_orden():
    fila = po.resumir(_vecinos(red_cuadrada(8)))
    assert len(fila) == 3 * len(po.ORDENES)
    assert "psi12_std" in fila
    assert "psi12_global" in fila


# ---------------------------------------------------------------------------------------
#   VALORES DE REFERENCIA EN EL CONJUNTO DE DATOS (último frame)
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("fichero, psi4, psi5, psi6, psi12, media_vecinas", [
    ("movie-l1.40-FLU-p5-T0.2.nc", 0.611, 0.511, 0.466, 0.552, 3.39),
    ("movie-l1.40-SQ-p6-T0.1.nc", 0.983, 0.132, 0.098, 0.855, 4.00),
    ("movie-l1.40-H-p8-T0.1.nc", 0.413, 0.526, 0.593, 0.886, 5.00),
    ("movie-l1.40-SIG-p10-T0.1.nc", 0.233, 0.725, 0.236, 0.903, 5.00),
    ("movie-l1.40-HEX-p40-T0.1.nc", 0.020, 0.047, 0.994, 0.978, 6.00),
])
def test_valores_de_referencia(carpeta_datos, fichero, psi4, psi5, psi6, psi12, media_vecinas):
    ruta = next(carpeta_datos.rglob(fichero))
    c = leer_frames(ruta, frames=[-1])[0]
    vec = _vecinos(c)
    fila = po.resumir(vec)
    assert fila["psi4_media"] == pytest.approx(psi4, abs=0.02)
    assert fila["psi5_media"] == pytest.approx(psi5, abs=0.02)
    assert fila["psi6_media"] == pytest.approx(psi6, abs=0.02)
    assert fila["psi12_media"] == pytest.approx(psi12, abs=0.02)
    assert vec.n_vecinas.mean() == pytest.approx(media_vecinas, abs=0.02)
