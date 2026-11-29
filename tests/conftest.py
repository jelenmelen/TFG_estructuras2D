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
