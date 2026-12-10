import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from estructuras2d import escalabilidad as es
from estructuras2d import matriz as mt
from estructuras2d import vecinos as v
from estructuras2d.lectura import InfoFichero
from estructuras2d.redes import agitar, red_cuadrada, red_hexagonal

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "tiempos" / "comparar_escalabilidad.py"


def _hexagonal_agitada():
    """Red hexagonal con ruido: sin distancias repetidas, como un frame real"""
    return agitar(red_hexagonal(12, 14), 0.05, semilla=3)


def _distancias_ordenadas(vecinos):
    """Distancias de cada partícula a sus vecinas, de menor a mayor (los huecos, al final como infinito)"""
    distancias = np.where(vecinos.mascara, vecinos.distancias, np.inf)
    return np.sort(distancias, axis=1)


# ---------------------------------------------------------------------------------------
#   MOSAICO
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("m", [1, 2, 3])
def test_mosaico_de_una_red_cuadrada(m):
    c = red_cuadrada(5, a=1.5)
    grande = es.mosaico(c, m)
    assert grande.n_particulas == m * m * c.n_particulas
    np.testing.assert_array_equal(grande.caja, m * c.caja)
    assert np.all(grande.posiciones >= 0)
    assert np.all(grande.posiciones < grande.caja)
    np.testing.assert_array_equal(grande.posiciones[:c.n_particulas], c.posiciones)    # la copia (0, 0)
    # cada copia es la original desplazada un múltiplo de la caja
    copias = grande.posiciones.reshape(m * m, c.n_particulas, 2) - c.posiciones
    cajas = copias / c.caja
    np.testing.assert_allclose(cajas, np.round(cajas), atol=1e-12)


def test_mosaico_m_1_es_la_misma_configuracion():
    c = _hexagonal_agitada()
    grande = es.mosaico(c, 1)
    np.testing.assert_array_equal(grande.posiciones, c.posiciones)
    np.testing.assert_array_equal(grande.caja, c.caja)


@pytest.mark.parametrize("m", [0, -2])
def test_mosaico_con_m_menor_que_1_da_error(m):
    with pytest.raises(ValueError):
        es.mosaico(red_cuadrada(4), m)


def test_mosaico_posicion_justo_en_el_borde():
    # una posición justo por debajo de L: al sumarle (m-1)·L puede redondear a m·L, y se envuelve a 0
    c = red_cuadrada(4)
    c.posiciones[0, 0] = np.nextafter(c.caja[0], 0)
    grande = es.mosaico(c, 32)
    assert np.all(grande.posiciones < grande.caja)


@pytest.mark.parametrize("m", [2, 3])
def test_periodicidad_mismas_distancias_que_la_original(m):
    # cada partícula del mosaico ve las mismas vecinas a las mismas distancias que su original,
    # también las que están junto a los bordes de la caja nueva
    c = _hexagonal_agitada()
    rc = v.radio_relativo(c.posiciones, c.caja)
    grande = es.mosaico(c, m)
    original = _distancias_ordenadas(v.radio_kdtree(c.posiciones, c.caja, rc))
    mosaico = _distancias_ordenadas(v.radio_kdtree(grande.posiciones, grande.caja, rc))
    assert mosaico.shape[1] == original.shape[1]
    por_copia = mosaico.reshape(m * m, c.n_particulas, -1)
    for k in range(m * m):
        np.testing.assert_allclose(por_copia[k], original, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------------------
#   CARACTERÍSTICAS DEL MOSAICO
# ---------------------------------------------------------------------------------------
def test_las_caracteristicas_del_mosaico_son_las_del_original():
    c = _hexagonal_agitada()
    caracteristicas = {}
    for m in (1, 2, 3):
        caracteristicas[m], _ = mt.calcular_fila(es.mosaico(c, m), lote=100)
    filas = es.comparar_con_original(caracteristicas, "float64")
    for i in range(3):
        assert filas[i]["m"] == i + 1
    for fila in filas:
        assert fila["por_encima_de_tolerancia"] == 0
        assert fila["abs_max"] < 1e-9
    assert filas[0]["abs_max"] == 0.0


def _caracteristicas(valor):
    """Diccionario de características sintético: todas valen lo mismo"""
    resultado = {}
    for nombre in mt.nombres_columnas():
        resultado[nombre] = valor
    return resultado


def test_comparar_con_original_cuenta_sin_dar_error():
    caracteristicas = {1: _caracteristicas(2.0), 4: _caracteristicas(2.0)}
    caracteristicas[4]["hu3_media"] = 2.5           # muy por encima de la tolerancia de float64
    caracteristicas[4]["psi6_std"] = 2.0 + 1e-12    # dentro
    filas = es.comparar_con_original(caracteristicas, "float64")
    assert filas[1]["m"] == 4
    assert filas[1]["por_encima_de_tolerancia"] == 1
    assert filas[1]["abs_max"] == pytest.approx(0.5)
    assert filas[1]["rel_max"] == pytest.approx(0.25)
    assert filas[1]["caracteristica_abs_max"] == "hu3_media"


def test_comparar_con_original_sin_m_1_da_error():
    with pytest.raises(ValueError):
        es.comparar_con_original({2: _caracteristicas(1.0)}, "float64")


# ---------------------------------------------------------------------------------------
#   MEDIR Y LEER
# ---------------------------------------------------------------------------------------
class _Sintetico:
    """calcular de prueba: tiempos proporcionales a N y cuenta las llamadas"""

    def __init__(self):
        self.llamadas = 0

    def __call__(self, config):
        self.llamadas += 1
        n = config.n_particulas
        return _caracteristicas(1.0), {"t_a": 1e-6 * n, "t_b": 2e-6 * n}


def test_medir_con_calentamiento_y_repeticiones(tmp_path):
    calcular = _Sintetico()
    c = red_cuadrada(4)
    filas, caracteristicas = es.medir(c, calcular, [1, 2], 3, extra=lambda: {"gpu_memoria_pool_mb": 7.0})
    assert calcular.llamadas == 2 * (3 + 1)         # un calentamiento por m
    assert len(filas) == 6
    assert sorted(caracteristicas) == [1, 2]
    assert filas[3]["m"] == 2 and filas[3]["n_particulas"] == 64 and filas[3]["repeticion"] == 0
    assert filas[0]["gpu_memoria_pool_mb"] == 7.0
    assert filas[0]["memoria_max_mb"] > 0

    comprobacion = es.guardar_medidas(tmp_path, "prueba", filas, caracteristicas, c.n_particulas, "float64")
    assert len(comprobacion) == 2
    por_m = es.leer_escalabilidad(tmp_path / "prueba.csv")
    assert sorted(por_m) == [1, 2]
    n, tiempos = por_m[2]
    assert n == 64
    np.testing.assert_allclose(tiempos["t_b"], [2e-6 * 64] * 3)
    assert es.leer_comprobacion(tmp_path / "prueba_comprobacion.csv")[2]["abs_max"] == 0.0
    assert "64" in es.texto_medidas(filas, comprobacion)


def test_medir_sin_repeticiones_da_error():
    with pytest.raises(ValueError):
        es.medir(red_cuadrada(4), _Sintetico(), [1], 0)


def _info(nombre, etiqueta, presion, temperatura):
    """InfoFichero sintético"""
    return InfoFichero(Path(nombre), etiqueta, presion, temperatura, f"{etiqueta}-p{presion}")


def test_elegir_frame():
    infos = [
        _info("movie-l1.40-SIG-p12-T0.1.nc", "SIGMA", 12.0, 0.1),
        _info("movie-l1.40-SIG-p10-T0.2.nc", "SIGMA", 10.0, 0.2),
        _info("movie-l1.40-SIG-p10-T0.1.nc", "SIGMA", 10.0, 0.1),
        _info("movie-l1.40-SIG-p8-l1.40-SIG-p10-T0.1.nc", "SIGMA", 8.0, 0.1),    # compresión: se salta
        _info("movie-l1.40-FLU-p1-T0.1.nc", "FLUIDO", 1.0, 0.1),
    ]
    assert es.elegir_frame(infos, "SIGMA").ruta.name == "movie-l1.40-SIG-p10-T0.1.nc"
    assert es.elegir_frame(infos, "FLUIDO").ruta.name == "movie-l1.40-FLU-p1-T0.1.nc"
    with pytest.raises(ValueError):
        es.elegir_frame(infos, "HEX")


# ---------------------------------------------------------------------------------------
#   SCRIPT DE RESUMEN
# ---------------------------------------------------------------------------------------
def _guardar_configuracion(carpeta, base, factor, m_lista=(1, 2, 4)):
    """Medidas sintéticas de una configuración: tiempos = factor · N"""
    filas = []
    caracteristicas = {}
    for m in m_lista:
        n = m * m * 100
        for r in range(2):
            filas.append({"m": m, "n_particulas": n, "repeticion": r, "t_d1": factor * 1e-6 * n,
                          "t_psi": factor * 3e-6 * n, "memoria_max_mb": 10.0})
        caracteristicas[m] = _caracteristicas(1.0)
    es.guardar_medidas(carpeta, base, filas, caracteristicas, 100, "float64")


def test_script_de_escalabilidad(tmp_path):
    _guardar_configuracion(tmp_path, "escalabilidad_SIGMA_cpu_hilos_1", 40.0)
    _guardar_configuracion(tmp_path, "gpu_escalabilidad_SIGMA_float64", 4.0)
    _guardar_configuracion(tmp_path, "gpu_escalabilidad_SIGMA_float32", 2.0, m_lista=(1, 2))
    orden = [sys.executable, str(SCRIPT), "--carpeta", str(tmp_path)]
    resultado = subprocess.run(orden, capture_output=True, text=True, check=True)
    assert "Aviso" in resultado.stdout              # falta la CPU de 16 núcleos

    for nombre in ("escalabilidad_SIGMA.txt", "escalabilidad_SIGMA.csv", "escalabilidad_SIGMA_aceleracion.csv",
                   "escalabilidad_SIGMA.png", "escalabilidad_SIGMA_etapas.png",
                   "escalabilidad_SIGMA_comprobacion.png"):
        assert (tmp_path / nombre).exists()
    texto = (tmp_path / "escalabilidad_SIGMA.txt").read_text(encoding="utf-8")
    assert "10.00" in texto and "20.00" in texto    # aceleraciones conocidas


def test_script_de_escalabilidad_sin_gpu_da_error(tmp_path):
    _guardar_configuracion(tmp_path, "escalabilidad_SIGMA_cpu_hilos_1", 1.0)
    orden = [sys.executable, str(SCRIPT), "--carpeta", str(tmp_path)]
    resultado = subprocess.run(orden, capture_output=True, text=True)
    assert resultado.returncode != 0
