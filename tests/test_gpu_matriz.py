"""Fila de la matriz en GPU (gpu_matriz) frente a la de CPU (matriz.calcular_fila).

Sin CuPy o sin GPU se saltan todas. En el clúster se lanzan con: sbatch slurm/tests_gpu.slurm
"""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from estructuras2d import comparacion as cmp
from estructuras2d import gpu_matriz as gm
from estructuras2d import matriz as mt
from estructuras2d import vecinos as v
from estructuras2d.lectura import info_fichero, leer_frames
from estructuras2d.redes import agitar, red_hexagonal

TIPOS = (np.float64, np.float32)
LOTE = 100          # varios lotes, y el último incompleto

# Tolerancias (rtol, atol). Medidas en local con la búsqueda de la GPU emulada (08/12/2026), diferencia máxima:
#   float64: psi 1e-16, Hu 3e-13
#   float32: psi 2e-7 (relativa enorme en psi_global casi nulo: ahí cuenta atol), Hu 2.6e-4
# Con el orden de suma cambiado, como cuBLAS (15/12/2026; último frame de los 103 ficheros): float64, Hu 2e-11
# Están en comparacion.TOLERANCIAS, que también usa scripts/matriz/comparar_cpu_gpu.py
TOLERANCIA_PSI = {np.float64: cmp.TOLERANCIAS["float64"]["psi"], np.float32: cmp.TOLERANCIAS["float32"]["psi"]}
TOLERANCIA_HU = {np.float64: cmp.TOLERANCIAS["float64"]["hu"], np.float32: cmp.TOLERANCIAS["float32"]["hu"]}

ETAPAS = ("t_copia", "t_d1", "t_vecinos_psi", "t_psi", "t_vecinos_parche", "t_imagenes", "t_momentos",
          "t_resumen_hu")


def _frame_pequeno():
    """Red hexagonal agitada de 256 partículas (no necesita los datos)"""
    return agitar(red_hexagonal(16, 16), 0.08)


def _frame_h(carpeta_datos):
    """Un frame fijo: el último de H-p8-T0.1, como en test_matriz.py"""
    ruta = next(carpeta_datos.rglob("movie-l1.40-H-p8-T0.1.nc"))
    return leer_frames(ruta, frames=[-1])[0]


def _comparar_filas(gpu, cpu, tipo):
    """Mismas columnas, en el mismo orden, y mismos valores con la tolerancia de cada tipo"""
    assert list(gpu) == list(cpu)
    rtol, atol = TOLERANCIA_PSI[tipo]
    for nombre in mt.nombres_psi():
        assert gpu[nombre] == pytest.approx(cpu[nombre], rel=rtol, abs=atol)
    rtol, atol = TOLERANCIA_HU[tipo]
    for nombre in mt.nombres_hu():
        assert gpu[nombre] == pytest.approx(cpu[nombre], rel=rtol, abs=atol)


# ---------------------------------------------------------------------------------------
#   LA FILA DE GPU FRENTE A LA DE CPU
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("tipo", TIPOS)
def test_fila_igual_que_en_cpu(tipo):
    c = _frame_pequeno()
    cpu, _ = mt.calcular_fila(c)
    gpu, _ = gm.calcular_fila(c, tipo, lote=LOTE)
    _comparar_filas(gpu, cpu, tipo)


@pytest.mark.parametrize("tipo", TIPOS)
def test_fila_igual_que_en_cpu_con_un_frame_real(carpeta_datos, tipo):
    c = _frame_h(carpeta_datos)
    cpu, _ = mt.calcular_fila(c)
    gpu, _ = gm.calcular_fila(c, tipo, lote=500)
    _comparar_filas(gpu, cpu, tipo)


@pytest.mark.parametrize("tipo", TIPOS)
def test_el_lote_no_cambia_la_fila(tipo):
    c = _frame_pequeno()
    de_una_vez, _ = gm.calcular_fila(c, tipo)
    por_lotes, _ = gm.calcular_fila(c, tipo, lote=LOTE)
    rtol, atol = TOLERANCIA_HU[tipo]
    for nombre in de_una_vez:
        assert por_lotes[nombre] == pytest.approx(de_una_vez[nombre], rel=rtol, abs=atol)


def test_lote_no_valido():
    with pytest.raises(ValueError):
        gm.calcular_fila(_frame_pequeno(), lote=0)


# ---------------------------------------------------------------------------------------
#   TIEMPOS Y BÚSQUEDAS
# ---------------------------------------------------------------------------------------
def test_tiempos_por_etapa():
    _, tiempos = gm.calcular_fila(_frame_pequeno(), lote=LOTE)
    assert tuple(tiempos) == ETAPAS
    for etapa in ETAPAS:
        assert tiempos[etapa] >= 0


def test_cada_busqueda_usa_su_radio():
    c = _frame_pequeno()
    d1 = v.distancia_primera_vecina(c.posiciones, c.caja)
    vecinos_psi = gm.buscar_vecinos_psi(c.posiciones, c.caja, d1)
    vecinos_parche = gm.buscar_vecinos_parche(c.posiciones, c.caja, d1)
    esperado_psi = v.radio_kdtree(c.posiciones, c.caja, 1.3 * d1)
    esperado_parche = v.radio_kdtree(c.posiciones, c.caja, 2.5 * d1)
    np.testing.assert_array_equal(cp.asnumpy(vecinos_psi.n_vecinas), esperado_psi.n_vecinas)
    np.testing.assert_array_equal(cp.asnumpy(vecinos_parche.n_vecinas), esperado_parche.n_vecinas)


def test_generar_matriz_mismas_columnas_que_en_cpu(carpeta_datos):
    ruta = next(carpeta_datos.rglob("movie-l1.40-H-p8-T0.1.nc"))
    infos = [info_fichero(ruta)]
    filas, tiempos, _ = gm.generar_matriz(infos, np.float32, lote=500)
    assert len(filas) == 11                                 # 11 frames por fichero
    assert list(filas[0])[:len(mt.COLUMNAS_INFO)] == list(mt.COLUMNAS_INFO)
    assert list(filas[0])[len(mt.COLUMNAS_INFO):] == mt.nombres_columnas()
    assert list(tiempos[0]) == ["fichero", "frame"] + list(ETAPAS)
