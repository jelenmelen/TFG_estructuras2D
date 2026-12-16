"""Comparación NumPy frente a CuPy de los módulos compartidos (periodicidad y parámetros de orden)
y de las tablas de Vecinos en la GPU (la búsqueda se hace en la CPU). momentos_hu irá con Hu en GPU.

Sin CuPy o sin GPU se saltan todas. En el clúster se lanzan con: sbatch slurm/tests_gpu.slurm
"""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from estructuras2d import parametros_orden as po
from estructuras2d import vecinos as v
from estructuras2d.periodicidad import envolver, imagen_minima
from estructuras2d.redes import agitar, red_hexagonal

TIPOS = (np.float64, np.float32)

# rtol y atol a la vez: los valores casi cero (p. ej. psi_global) dan errores relativos grandes sin diferencia real
TOLERANCIAS = {np.float64: (1e-12, 1e-12), np.float32: (1e-5, 1e-6)}


def _comparar(a_numpy, a_cupy, tipo):
    """Comprueba que el resultado de CuPy coincide con el de NumPy, con la tolerancia del tipo"""
    rtol, atol = TOLERANCIAS[tipo]
    a_cupy = cp.asnumpy(a_cupy)
    assert a_cupy.dtype == a_numpy.dtype
    np.testing.assert_allclose(a_cupy, a_numpy, rtol=rtol, atol=atol, equal_nan=True)


def _red(tipo):
    """Red hexagonal agitada, con sus vecinas (criterio del TFG) buscadas en la CPU"""
    config = agitar(red_hexagonal(16, 16), 0.08)
    rc = v.radio_relativo(config.posiciones, config.caja)
    vec = v.radio_kdtree(config.posiciones, config.caja, rc)
    vec.desplazamientos = vec.desplazamientos.astype(tipo)
    vec.distancias = vec.distancias.astype(tipo)
    # la partícula 0 se queda sin vecinas (psi = NaN), con sus huecos como los de _desde_parejas
    vec.indices[0] = -1
    vec.desplazamientos[0] = 0
    vec.distancias[0] = 0
    vec.mascara[0] = False
    return config, vec


def _a_gpu(vecinos):
    """Copia las cuatro tablas de un Vecinos a la GPU"""
    return v.Vecinos(cp.asarray(vecinos.indices), cp.asarray(vecinos.desplazamientos),
                     cp.asarray(vecinos.distancias), cp.asarray(vecinos.mascara))


def _recalcular(posiciones, caja, vecinos, xp):
    """Desplazamientos y distancias a partir de los índices de las vecinas, con imagen mínima (0 en los huecos)"""
    d = posiciones[vecinos.indices] - posiciones[:, None, :]        # en los huecos (-1) sale la última: se anula después
    d = imagen_minima(d, caja, xp)
    d = xp.where(vecinos.mascara[:, :, None], d, 0)
    r = xp.sqrt(d[:, :, 0]**2 + d[:, :, 1]**2)
    return d, r


# ---------------------------------------------------------------------------------------
#   PERIODICIDAD
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("tipo", TIPOS)
def test_envolver_igual_en_cupy(tipo):
    rng = np.random.default_rng(0)
    caja = np.array([10.0, 7.5], dtype=tipo)
    pos = rng.uniform(-30.0, 30.0, (1000, 2)).astype(tipo)          # muchas fuera de la caja
    esperado = envolver(pos, caja)
    resultado = envolver(cp.asarray(pos), cp.asarray(caja), xp=cp)
    _comparar(esperado, resultado, tipo)


@pytest.mark.parametrize("tipo", TIPOS)
def test_imagen_minima_igual_en_cupy(tipo):
    rng = np.random.default_rng(1)
    caja = np.array([10.0, 7.5], dtype=tipo)
    d = rng.uniform(-10.0, 10.0, (200, 8, 2)).astype(tipo)          # forma (N, M, 2), como en Vecinos
    esperado = imagen_minima(d, caja)
    resultado = imagen_minima(cp.asarray(d), cp.asarray(caja), xp=cp)
    _comparar(esperado, resultado, tipo)


# ---------------------------------------------------------------------------------------
#   VECINOS (búsqueda en CPU; en la GPU se comprueban las tablas)
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("tipo", TIPOS)
def test_vecinos_en_cupy(tipo):
    config, vec = _red(tipo)
    vec_gpu = _a_gpu(vec)
    np.testing.assert_array_equal(cp.asnumpy(vec_gpu.n_vecinas), vec.n_vecinas)

    pos = config.posiciones.astype(tipo)
    caja = config.caja.astype(tipo)
    d_numpy, r_numpy = _recalcular(pos, caja, vec, np)
    d_cupy, r_cupy = _recalcular(cp.asarray(pos), cp.asarray(caja), vec_gpu, cp)
    _comparar(d_numpy, d_cupy, tipo)
    _comparar(r_numpy, r_cupy, tipo)


def test_vecinos_recalculados_coinciden_con_la_busqueda():
    # en float64, lo que se recalcula en la GPU es lo mismo que dio la búsqueda en la CPU
    config, vec = _red(np.float64)
    d, r = _recalcular(cp.asarray(config.posiciones), cp.asarray(config.caja), _a_gpu(vec), cp)
    np.testing.assert_allclose(cp.asnumpy(d), vec.desplazamientos, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cp.asnumpy(r), vec.distancias, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------------------
#   PARÁMETROS DE ORDEN
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("tipo", TIPOS)
def test_psi_k_igual_en_cupy(tipo):
    _, vec = _red(tipo)
    vec_gpu = _a_gpu(vec)
    for k in po.ORDENES:
        psi_numpy = po.psi_k(vec, k)
        psi_cupy = po.psi_k(vec_gpu, k, xp=cp)
        assert psi_cupy.dtype == np.result_type(tipo, np.complex64)     # complex64 si es float32
        assert bool(cp.isnan(psi_cupy[0]))
        _comparar(psi_numpy, psi_cupy, tipo)


@pytest.mark.parametrize("tipo", TIPOS)
def test_resumir_igual_en_cupy(tipo):
    _, vec = _red(tipo)
    vec_gpu = _a_gpu(vec)
    fila_numpy = po.resumir(vec)
    fila_cupy = po.resumir(vec_gpu, xp=cp)
    rtol, atol = TOLERANCIAS[tipo]
    assert list(fila_cupy) == list(fila_numpy)
    for nombre in fila_numpy:
        assert fila_cupy[nombre] == pytest.approx(fila_numpy[nombre], rel=rtol, abs=atol)


@pytest.mark.parametrize("tipo", TIPOS)
def test_psi_global_igual_en_cupy(tipo):
    _, vec = _red(tipo)
    psi = po.psi_k(vec, 6)
    rtol, atol = TOLERANCIAS[tipo]
    esperado = po.psi_global(psi)
    resultado = po.psi_global(cp.asarray(psi), xp=cp)
    assert resultado == pytest.approx(esperado, rel=rtol, abs=atol)


# ---------------------------------------------------------------------------------------
#   nanmean CON COMPLEJOS
# ---------------------------------------------------------------------------------------
@pytest.mark.filterwarnings("ignore::RuntimeWarning")    # NumPy avisa al hacer la media de solo NaN
@pytest.mark.parametrize("tipo", (np.complex128, np.complex64))
def test_nanmean_complejo_igual_en_cupy(tipo):
    rng = np.random.default_rng(2)
    re = rng.normal(size=(50, 6))
    im = rng.normal(size=(50, 6))
    z = (re + 1j * im).astype(tipo)
    z[3, 2] = complex(np.nan, 1.0)      # NaN en la parte real
    z[7, 0] = complex(1.0, np.nan)      # NaN en la parte imaginaria
    z[10] = np.nan                      # una fila entera de NaN: su media es NaN
    z_gpu = cp.asarray(z)
    real = np.float64 if tipo == np.complex128 else np.float32
    _comparar(np.nanmean(z), cp.nanmean(z_gpu), real)
    _comparar(np.nanmean(z, axis=1), cp.nanmean(z_gpu, axis=1), real)
    _comparar(np.nanmean(z, axis=0), cp.nanmean(z_gpu, axis=0), real)
