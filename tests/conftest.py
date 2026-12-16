"""Configuración común de las pruebas: dónde están los datos."""

from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
CARPETA_DATOS = RAIZ / "datos" / "HSSS_2D"


@pytest.fixture
def carpeta_datos():
    """Carpeta del conjunto de datos. Si no existe, la prueba se salta."""
    if not CARPETA_DATOS.exists():
        pytest.skip("No se encuentra datos/HSSS_2D")
    return CARPETA_DATOS


def _motivo_sin_gpu():
    """Motivo para saltar los tests de GPU si CuPy está instalado pero no hay GPU; None si hay GPU o no hay CuPy
    (sin CuPy ya los salta el importorskip de cada fichero)"""
    try:
        import cupy
    except ImportError:
        return None
    # sin GPU o sin driver, CuPy lanza CUDARuntimeError (u otro error al cargar CUDA)
    try:
        n_gpus = cupy.cuda.runtime.getDeviceCount()
    except Exception as error:
        return f"CuPy está instalado, pero no hay ninguna GPU disponible ({error})"
    if n_gpus == 0:
        return "CuPy está instalado, pero no hay ninguna GPU disponible"
    return None


def pytest_collection_modifyitems(config, items):
    """Salta los tests de los ficheros test_gpu_*.py cuando CuPy está instalado pero no hay GPU"""
    de_gpu = []
    for item in items:
        if item.path.name.startswith("test_gpu_"):
            de_gpu.append(item)
    if len(de_gpu) == 0:
        return
    motivo = _motivo_sin_gpu()
    if motivo is None:
        return
    for item in de_gpu:
        item.add_marker(pytest.mark.skip(reason=motivo))
