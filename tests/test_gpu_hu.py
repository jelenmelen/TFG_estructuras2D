"""Momentos de Hu en GPU por lotes (vecinas de gpu_vecinos.radio_celdas) frente a la versión de CPU (radio_kdtree).

Las vecinas salen en otro orden en cada búsqueda, así que las imágenes solo coinciden salvo redondeo.
No se usan redes perfectas: ahí φ3 a φ7 son solo redondeo (DECISIONES.md, apartado 3).
Sin CuPy o sin GPU se saltan todas. En el clúster se lanzan con: sbatch slurm/tests_gpu.slurm
"""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from estructuras2d import gpu_vecinos as gv
from estructuras2d import momentos_hu as mh
from estructuras2d import vecinos as v
from estructuras2d.lectura import leer_frames
from estructuras2d.redes import agitar, red_cuadrada, red_hexagonal

TIPOS = (np.float64, np.float32)
LOTE = 100          # varios lotes, y el último incompleto

# Tolerancias (rtol, atol). Medidas en local cambiando el orden de las vecinas al de la GPU (08/12/2026):
#   momentos, error / escala del momento: float64 hasta 1.4e-13, float32 hasta 6.5e-5
#   resumen (sin cambios de signo):       float64 hasta 2.5e-13, float32 hasta 4.2e-4
# Cambiando también el orden de suma de las matmul, como cuBLAS (15/12/2026): en el fluido, hu2_media cambia 8.4e-7
# (lo mismo que en Ladón) por las partículas con 0 o 1 vecinas; sin ellas, hasta 1.4e-12 (DECISIONES.md, apartados 3 y 4)
# En los momentos, atol se multiplica por la escala de cada uno (máx |φ_i|): φ1 ~ 0.1 y φ5 ~ 1e-15
TOLERANCIA_MOMENTOS = {np.float64: (1e-9, 1e-11), np.float32: (1e-3, 1e-3)}
TOLERANCIA_RESUMEN = {np.float64: (1e-9, 1e-9), np.float32: (1e-3, 5e-3)}


def _fluido(n=400, semilla=3):
    """Configuración desordenada (como un fluido) en una caja rectangular, como en test_vecinos.py"""
    rng = np.random.default_rng(semilla)
    caja = np.array([20.0, 15.0])
    pos = rng.uniform(0, 1, (n, 2)) * caja
    return pos, caja


def _configuracion(nombre):
    """Posiciones y caja de las configuraciones de prueba (todas agitadas o desordenadas)"""
    if nombre == "cuadrada":
        c = agitar(red_cuadrada(16), 0.08)
        return c.posiciones, c.caja
    if nombre == "hexagonal":
        c = agitar(red_hexagonal(16, 16), 0.08)
        return c.posiciones, c.caja
    return _fluido()


def _cpu_y_gpu(pos, caja, tipo):
    """Vecinas del parche en CPU (radio_kdtree) y en GPU (gpu_vecinos.radio_celdas), con el mismo d1.
        Las posiciones se redondean antes al tipo, para que las dos partan de los mismos datos"""
    pos = pos.astype(tipo).astype(np.float64)
    caja = caja.astype(tipo).astype(np.float64)
    d1 = v.distancia_primera_vecina(pos, caja)
    radio = mh.RADIO_PARCHE * d1
    cpu = v.radio_kdtree(pos, caja, radio)
    cpu.desplazamientos = cpu.desplazamientos.astype(tipo)
    cpu.distancias = cpu.distancias.astype(tipo)
    gpu = gv.radio_celdas(pos.astype(tipo), caja.astype(tipo), radio)
    return cpu, gpu, d1


def _comparar_momentos(cpu, gpu, d1, tipo):
    """Los 7 momentos (sin logaritmo) de cada partícula, con atol proporcional a la escala de cada momento"""
    h_cpu = mh.momentos_hu(mh.imagenes_parche(cpu, d1))
    h_gpu = mh.momentos_hu(mh.imagenes_parche(gpu, d1, xp=cp), xp=cp)
    assert h_gpu.dtype == tipo
    h_gpu = cp.asnumpy(h_gpu)
    rtol, atol = TOLERANCIA_MOMENTOS[tipo]
    escala = np.abs(h_cpu).max(axis=0)
    for i in range(mh.N_HU):
        np.testing.assert_allclose(h_gpu[:, i], h_cpu[:, i], rtol=rtol, atol=atol * escala[i])


def _comparar_resumen(cpu, gpu, d1, tipo):
    """Las 14 columnas del resumen, con la GPU por lotes"""
    fila_cpu = mh.resumir_hu(cpu, d1)
    fila_gpu = mh.resumir_hu(gpu, d1, lote=LOTE, xp=cp)
    _comparar_columnas(fila_cpu, fila_gpu, tipo)


def _comparar_columnas(fila_cpu, fila_gpu, tipo):
    """Mismas columnas, en el mismo orden, y mismos valores con la tolerancia del resumen"""
    rtol, atol = TOLERANCIA_RESUMEN[tipo]
    assert list(fila_gpu) == list(fila_cpu)
    for nombre in fila_cpu:
        assert fila_gpu[nombre] == pytest.approx(fila_cpu[nombre], rel=rtol, abs=atol)


# ---------------------------------------------------------------------------------------
#   MOMENTOS Y RESUMEN FRENTE A LA CPU
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("tipo", TIPOS)
@pytest.mark.parametrize("nombre", ["cuadrada", "hexagonal", "fluido"])
def test_momentos_iguales_que_en_cpu(tipo, nombre):
    pos, caja = _configuracion(nombre)
    cpu, gpu, d1 = _cpu_y_gpu(pos, caja, tipo)
    _comparar_momentos(cpu, gpu, d1, tipo)


@pytest.mark.parametrize("tipo", TIPOS)
@pytest.mark.parametrize("nombre", ["cuadrada", "hexagonal"])
def test_resumen_igual_que_en_cpu(tipo, nombre):
    pos, caja = _configuracion(nombre)
    cpu, gpu, d1 = _cpu_y_gpu(pos, caja, tipo)
    _comparar_resumen(cpu, gpu, d1, tipo)


def test_resumen_del_fluido_en_float64():
    # En float32 algunos φ casi nulos del fluido cambian de signo y el logaritmo salta (DECISIONES.md, apartado 3):
    # ahí basta la comparación de los momentos
    # Las partículas con 0 o 1 vecinas en el parche (17 de 400) tienen φ3-φ7 nulos por simetría (y φ2 con 0 vecinas),
    # solo redondeo, y el logaritmo amplifica el orden de suma de cuBLAS (DECISIONES.md, apartado 3): se resumen las demás
    pos, caja = _fluido()
    cpu, gpu, d1 = _cpu_y_gpu(pos, caja, np.float64)
    con_vecinas = cpu.mascara.sum(axis=1) >= 2
    valores_cpu = mh.valores_hu(cpu, d1)
    valores_gpu = mh.valores_hu(gpu, d1, lote=LOTE, xp=cp)
    fila_cpu = mh.resumir_valores(valores_cpu[con_vecinas])
    fila_gpu = mh.resumir_valores(valores_gpu[cp.asarray(con_vecinas)], xp=cp)
    _comparar_columnas(fila_cpu, fila_gpu, np.float64)


@pytest.mark.parametrize("tipo", TIPOS)
def test_con_un_frame_real(carpeta_datos, tipo):
    ruta = next(carpeta_datos.rglob("movie-l1.40-SIG-p10-T0.1.nc"))
    c = leer_frames(ruta, frames=[0])[0]
    cpu, gpu, d1 = _cpu_y_gpu(c.posiciones, c.caja, tipo)
    _comparar_momentos(cpu, gpu, d1, tipo)
    _comparar_resumen(cpu, gpu, d1, tipo)


# ---------------------------------------------------------------------------------------
#   LOTES Y TIPOS EN LA GPU
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("tipo", TIPOS)
def test_por_lotes_igual_que_de_una_vez(tipo):
    pos, caja = _configuracion("hexagonal")
    _, gpu, d1 = _cpu_y_gpu(pos, caja, tipo)
    de_una_vez = mh.valores_hu(gpu, d1, xp=cp)
    por_lotes = mh.valores_hu(gpu, d1, lote=LOTE, xp=cp)
    assert isinstance(por_lotes, cp.ndarray)
    assert por_lotes.dtype == tipo
    assert por_lotes.shape == (len(pos), mh.N_HU)
    rtol, atol = TOLERANCIA_RESUMEN[tipo]       # valores con logaritmo, como los del resumen
    np.testing.assert_allclose(cp.asnumpy(por_lotes), cp.asnumpy(de_una_vez), rtol=rtol, atol=atol)


def test_imagenes_en_float32():
    pos, caja = _configuracion("cuadrada")
    _, gpu, d1 = _cpu_y_gpu(pos, caja, np.float32)
    imagenes = mh.imagenes_parche(gpu, d1, xp=cp)
    assert isinstance(imagenes, cp.ndarray)
    assert imagenes.dtype == np.float32
    assert mh.momentos_hu(imagenes, xp=cp).dtype == np.float32


def test_vecinas_fuera_del_parche_da_error_en_gpu():
    pos, caja = _configuracion("cuadrada")
    d1 = v.distancia_primera_vecina(pos, caja)
    gpu = gv.radio_celdas(pos, caja, 4.0 * d1)      # radio mayor que el del parche (2.5 * d1)
    with pytest.raises(ValueError):
        mh.valores_hu(gpu, d1, lote=LOTE, xp=cp)
