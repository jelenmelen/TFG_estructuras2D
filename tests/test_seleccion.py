import numpy as np
import pytest

from estructuras2d import clasificacion as cl
from estructuras2d import seleccion as sl

N_SERIES_POR_CLASE = 3
FRAMES = 15


def _datos(semilla=0):
    """Datos sintéticos: 3 clases con 3 series cada una. Columnas 0 y 1 informativas, 2 a 7 ruido, 8 constante"""
    rng = np.random.default_rng(semilla)
    etiquetas = []
    series = []
    filas = []
    clases = ("SQ", "H", "HEX")
    for c in range(len(clases)):
        for s in range(N_SERIES_POR_CLASE):
            for _ in range(FRAMES):
                fila = rng.normal(size=9)
                fila[0] += 8 * c
                fila[1] -= 8 * c
                fila[8] = 1.0
                filas.append(fila)
                etiquetas.append(clases[c])
                series.append(f"{clases[c]}-p{s}")
    return np.array(filas), np.array(etiquetas), np.array(series)


@pytest.mark.parametrize("selector", sl.SELECTORES)
def test_eligen_las_columnas_informativas(selector, tmp_path):
    X, etiquetas, series = _datos()
    seleccion = sl.crear_selector(selector, columnas=(2,))
    predichas, particiones = cl.evaluar(X, etiquetas, series, "knn", procesos=1, seleccion=seleccion,
                                        memoria=str(tmp_path))
    assert len(particiones) == 3 * N_SERIES_POR_CLASE
    for particion in particiones:
        assert sorted(particion["columnas"]) == [0, 1]
    veces = sl.frecuencias(particiones, X.shape[1])
    assert veces[0] == len(particiones) and veces[1] == len(particiones)
    assert veces[8] == 0
    assert np.all(predichas == etiquetas)


def test_completo_quita_solo_las_constantes_del_entrenamiento(tmp_path):
    # la columna 7 solo varía en una serie: cuando esa serie es la de prueba, es constante en el entrenamiento
    X, etiquetas, series = _datos()
    X[:, 7] = 0.0
    X[series == "H-p1", 7] = np.arange(FRAMES)
    seleccion = sl.crear_selector(sl.COMPLETO)
    _, particiones = cl.evaluar(X, etiquetas, series, "knn", procesos=1, seleccion=seleccion, memoria=str(tmp_path))
    for particion in particiones:
        assert 8 not in particion["columnas"]
        if particion["serie"] == "H-p1":
            assert particion["columnas"] == [0, 1, 2, 3, 4, 5, 6]
        else:
            assert particion["columnas"] == [0, 1, 2, 3, 4, 5, 6, 7]


def test_sin_seleccion_como_antes():
    # sin selección el Pipeline es el de siempre y las particiones no llevan columnas
    X, etiquetas, series = _datos()
    busqueda = cl.crear_busqueda("knn", procesos=1)
    assert list(busqueda.estimator.named_steps) == ["escala", "clasificador"]
    _, particiones = cl.evaluar(X[:, :8], etiquetas, series, "knn", procesos=1)
    for particion in particiones:
        assert "columnas" not in particion


def test_rejilla_con_el_selector():
    busqueda = cl.crear_busqueda("svm", procesos=1, seleccion=sl.crear_selector("filtro"))
    assert list(busqueda.estimator.named_steps) == ["varianza", "escala", "seleccion", "clasificador"]
    assert busqueda.param_grid["seleccion__k"] == list(sl.COLUMNAS)
    assert "clasificador__C" in busqueda.param_grid


def test_selector_no_reconocido():
    with pytest.raises(ValueError):
        sl.crear_selector("sfs")


def test_frecuencias():
    particiones = [{"columnas": [0, 2]}, {"columnas": [2]}, {"columnas": []}]
    assert sl.frecuencias(particiones, 4).tolist() == [1, 0, 2, 0]


def test_familia_y_parametro():
    assert sl.familia("psi6_rc1.30_p25") == "psi6"
    assert sl.parametro("psi6_rc1.30_p25") == "rc1.30"
    assert sl.familia("hu3_R2.5_std") == "hu3"
    assert sl.parametro("hu3_R2.5_std") == "R2.5"
    assert sl.familia("hist_psi6_07") == "hist_psi6"
    assert sl.parametro("hist_psi6_07") == ""
