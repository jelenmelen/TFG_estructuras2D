"""Búsqueda de vecinas en GPU (gpu_vecinos) frente a la de CPU (radio_kdtree y fijas_kdtree).

Sin CuPy o sin GPU se saltan todas. En el clúster se lanzan con: sbatch slurm/tests_gpu.slurm
"""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from estructuras2d import gpu_vecinos as gv
from estructuras2d import vecinos as v
from estructuras2d.lectura import leer_frames
from estructuras2d.periodicidad import imagen_minima
from estructuras2d.redes import agitar, red_cuadrada, red_hexagonal

TIPOS = (np.float64, np.float32)

# rtol y atol a la vez, como en test_gpu_compartidos.py
TOLERANCIAS = {np.float64: (1e-12, 1e-12), np.float32: (1e-5, 1e-6)}

# en float32 solo pueden cambiar las parejas casi a distancia rc: |r - rc| < CASI_RC * rc
CASI_RC = 1e-5


def _fluido(n=400, semilla=3):
    """Configuración desordenada (como un fluido) en una caja rectangular, como en test_vecinos.py"""
    rng = np.random.default_rng(semilla)
    caja = np.array([20.0, 15.0])
    pos = rng.uniform(0, 1, (n, 2)) * caja
    return pos, caja


def _configuracion(nombre):
    """Posiciones y caja de las configuraciones de prueba"""
    if nombre == "cuadrada":
        c = red_cuadrada(12)
        return c.posiciones, c.caja
    if nombre == "hexagonal":
        c = agitar(red_hexagonal(16, 16), 0.08)
        return c.posiciones, c.caja
    return _fluido()


def _redondear(pos, caja, tipo):
    """Las posiciones y la caja redondeadas al tipo, otra vez en float64: así la CPU parte de los mismos datos"""
    return pos.astype(tipo).astype(np.float64), caja.astype(tipo).astype(np.float64)


def _parejas(vecinos):
    """Parejas (i, j) de un Vecinos de NumPy o CuPy como una clave i * N + j, con sus desplazamientos y distancias"""
    mascara = cp.asnumpy(vecinos.mascara)
    n = mascara.shape[0]
    i = np.nonzero(mascara)[0]
    j = cp.asnumpy(vecinos.indices)[mascara]
    d = cp.asnumpy(vecinos.desplazamientos)[mascara]
    r = cp.asnumpy(vecinos.distancias)[mascara]
    return i * n + j, d, r


def _comparar_vecinas(gpu, cpu, pos, caja, rc, tipo):
    """Mismas vecinas, desplazamientos y distancias en la GPU y en la CPU.
        En float32 se admiten parejas distintas solo si están casi a distancia rc"""
    np.testing.assert_array_equal(cp.asnumpy(gpu.indices) >= 0, cp.asnumpy(gpu.mascara))   # -1 en los huecos
    clave_gpu, d_gpu, r_gpu = _parejas(gpu)
    clave_cpu, d_cpu, r_cpu = _parejas(cpu)
    distintas = np.setxor1d(clave_gpu, clave_cpu)      # parejas que solo salen en una de las dos
    if tipo == np.float64:
        assert len(distintas) == 0
    else:
        n = len(pos)
        i = distintas // n
        j = distintas % n
        r = np.linalg.norm(imagen_minima(pos[j] - pos[i], caja), axis=1)
        assert np.all(np.abs(r - rc) < CASI_RC * rc)

    # desplazamientos y distancias de las parejas que salen en las dos
    _, en_gpu, en_cpu = np.intersect1d(clave_gpu, clave_cpu, return_indices=True)
    rtol, atol = TOLERANCIAS[tipo]
    np.testing.assert_allclose(d_gpu[en_gpu], d_cpu[en_cpu], rtol=rtol, atol=atol)
    np.testing.assert_allclose(r_gpu[en_gpu], r_cpu[en_cpu], rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------------------
#   radio_celdas EN GPU FRENTE A radio_kdtree
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("tipo", TIPOS)
@pytest.mark.parametrize("nombre", ["cuadrada", "hexagonal", "fluido"])
@pytest.mark.parametrize("factor", [1.3, 2.5])          # radio de psi y radio del parche de Hu
def test_radio_celdas_igual_que_kdtree(tipo, nombre, factor):
    pos, caja = _configuracion(nombre)
    pos, caja = _redondear(pos, caja, tipo)
    rc = v.radio_relativo(pos, caja, factor=factor)
    cpu = v.radio_kdtree(pos, caja, rc)
    gpu = gv.radio_celdas(pos.astype(tipo), caja.astype(tipo), rc)
    _comparar_vecinas(gpu, cpu, pos, caja, rc, tipo)


@pytest.mark.parametrize("tipo", TIPOS)
def test_tipos_de_las_tablas(tipo):
    pos, caja = _fluido()
    rc = v.radio_relativo(pos, caja)
    gpu = gv.radio_celdas(cp.asarray(pos, dtype=tipo), caja, rc)      # las posiciones también pueden ser de CuPy
    assert isinstance(gpu.indices, cp.ndarray)
    assert gpu.indices.dtype == cp.int64
    assert gpu.desplazamientos.dtype == tipo
    assert gpu.distancias.dtype == tipo
    assert gpu.mascara.dtype == cp.bool_
    assert gpu.desplazamientos.shape == gpu.indices.shape + (2,)


def test_vecina_al_otro_lado_de_la_caja():
    # dos partículas pegadas a bordes opuestos: son vecinas gracias a la caja periódica
    caja = np.array([10.0, 10.0])
    pos = np.array([[0.2, 5.0], [9.9, 5.0], [5.0, 5.0]])
    vec = gv.radio_celdas(pos, caja, 1.0)
    indices = cp.asnumpy(vec.indices)
    mascara = cp.asnumpy(vec.mascara)
    assert set(indices[0][mascara[0]]) == {1}
    assert np.allclose(cp.asnumpy(vec.desplazamientos)[0][mascara[0]], [[-0.3, 0.0]])   # hacia la izquierda, no 9.7
    assert int(vec.n_vecinas[2]) == 0
    assert np.all(indices[2] == -1)


def test_a_distancia_rc_exacta_no_es_vecina():
    # el corte es r < rc: en la red cuadrada, con rc = a, ninguna es vecina
    c = red_cuadrada(8, a=1.0)
    vec = gv.radio_celdas(c.posiciones, c.caja, 1.0)
    assert bool(cp.all(vec.n_vecinas == 0))


def test_caja_demasiado_pequena():
    pos, caja = _fluido()
    with pytest.raises(ValueError):
        gv.radio_celdas(pos, caja, rc=6.0)              # 15 / 6 = 2 celdas en y: no hay 3


def test_con_un_frame_real(carpeta_datos):
    ruta = next(carpeta_datos.rglob("movie-l1.40-SIG-p10-T0.1.nc"))
    c = leer_frames(ruta, frames=[0])[0]
    for factor in (1.3, 2.5):
        rc = v.radio_relativo(c.posiciones, c.caja, factor=factor)
        gpu = gv.radio_celdas(c.posiciones, c.caja, rc)
        cpu = v.radio_kdtree(c.posiciones, c.caja, rc)
        _comparar_vecinas(gpu, cpu, c.posiciones, c.caja, rc, np.float64)


# ---------------------------------------------------------------------------------------
#   d1 Y rc EN GPU FRENTE A fijas_kdtree
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("tipo", TIPOS)
@pytest.mark.parametrize("nombre", ["cuadrada", "hexagonal", "fluido"])
def test_distancia_minima_igual_que_fijas(tipo, nombre):
    pos, caja = _configuracion(nombre)
    pos, caja = _redondear(pos, caja, tipo)
    esperada = v.fijas_kdtree(pos, caja, 1).distancias[:, 0]
    minima = gv.distancia_minima(pos.astype(tipo), caja.astype(tipo))
    rtol, atol = TOLERANCIAS[tipo]
    assert minima.dtype == tipo
    np.testing.assert_allclose(cp.asnumpy(minima), esperada, rtol=rtol, atol=atol)


@pytest.mark.parametrize("tipo", TIPOS)
@pytest.mark.parametrize("nombre", ["cuadrada", "hexagonal", "fluido"])
def test_d1_y_rc_iguales_que_en_cpu(tipo, nombre):
    pos, caja = _configuracion(nombre)
    pos, caja = _redondear(pos, caja, tipo)
    rtol, atol = TOLERANCIAS[tipo]
    d1 = gv.distancia_primera_vecina(pos.astype(tipo), caja.astype(tipo))
    rc = gv.radio_relativo(pos.astype(tipo), caja.astype(tipo))
    assert d1 == pytest.approx(v.distancia_primera_vecina(pos, caja), rel=rtol, abs=atol)
    assert rc == pytest.approx(v.radio_relativo(pos, caja), rel=rtol, abs=atol)


def test_d1_cuando_el_radio_inicial_no_basta():
    # un grupo denso y una partícula aislada: su vecina más próxima está mucho más lejos que 2 / sqrt(rho)
    # y hay que repetir la búsqueda con un radio mayor
    rng = np.random.default_rng(5)
    caja = np.array([60.0, 60.0])
    grupo = rng.uniform(0.0, 10.0, (300, 2))
    aislada = np.array([[17.0, 5.0]])              # a más de 7 del grupo; r0 = 2 / sqrt(rho) ≈ 6.9
    pos = np.concatenate((grupo, aislada))
    esperada = v.fijas_kdtree(pos, caja, 1).distancias[:, 0]
    r0 = 2 / np.sqrt(len(pos) / (caja[0] * caja[1]))
    assert esperada[-1] > r0                        # de verdad no basta el radio inicial
    minima = gv.distancia_minima(pos, caja)
    np.testing.assert_allclose(cp.asnumpy(minima), esperada, rtol=1e-12, atol=1e-12)


def test_d1_con_un_frame_real(carpeta_datos):
    ruta = next(carpeta_datos.rglob("movie-l1.40-SIG-p10-T0.1.nc"))
    c = leer_frames(ruta, frames=[0])[0]
    d1 = gv.distancia_primera_vecina(c.posiciones, c.caja)
    assert d1 == pytest.approx(v.distancia_primera_vecina(c.posiciones, c.caja), rel=1e-12, abs=1e-12)
