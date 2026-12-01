import numpy as np
import pytest
import sklearn
from sklearn.base import clone
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from estructuras2d import matriz as mt
from estructuras2d.lectura import CLASES, leer_frames, listar_ficheros
from estructuras2d.redes import agitar, red_cuadrada, red_hexagonal
from estructuras2d.transformadores import TransformadorHu, TransformadorPsi, crear_union


def _un_frame_por_clase(carpeta_datos):
    """El último frame del primer fichero de cada clase"""
    configs = []
    for etiqueta in CLASES.values():
        for info in listar_ficheros(carpeta_datos):
            if info.etiqueta == etiqueta:
                configs.append(leer_frames(info.ruta, frames=[-1])[0])
                break
    return configs


def _matriz_de_filas(configs):
    """Las 26 características por el camino de la matriz"""
    nombres = mt.nombres_columnas()
    matriz = np.empty((len(configs), len(nombres)))
    for i in range(len(configs)):
        fila, _ = mt.calcular_fila(configs[i])
        for j in range(len(nombres)):
            matriz[i, j] = fila[nombres[j]]
    return matriz


# ---------------------------------------------------------------------------------------
#   LOS DOS CAMINOS DAN LO MISMO
# ---------------------------------------------------------------------------------------
def test_igual_que_la_matriz_en_un_frame_de_cada_clase(carpeta_datos):
    configs = _un_frame_por_clase(carpeta_datos)
    assert len(configs) == 5
    esperado = _matriz_de_filas(configs)
    psi = TransformadorPsi().transform(configs)
    hu = TransformadorHu().transform(configs)
    union = crear_union().fit_transform(configs)

    assert psi.shape == (5, 12)
    assert hu.shape == (5, 14)
    assert psi.dtype == np.float64
    assert hu.dtype == np.float64
    np.testing.assert_allclose(psi, esperado[:, :12], rtol=1e-12)
    np.testing.assert_allclose(hu, esperado[:, 12:], rtol=1e-12)
    np.testing.assert_array_equal(union[:, :12], psi)
    np.testing.assert_array_equal(union[:, 12:], hu)


def test_pipeline_predice_lo_mismo_que_con_la_matriz():
    configs = []
    etiquetas = []
    for semilla in range(6):
        configs.append(agitar(red_cuadrada(12), 0.05, semilla))
        etiquetas.append("SQ")
        configs.append(agitar(red_hexagonal(12, 12), 0.05, semilla))
        etiquetas.append("HEX")
    entrenamiento = configs[:8]
    prueba = configs[8:]
    y = etiquetas[:8]

    con_union = Pipeline([("union", crear_union()), ("escala", StandardScaler()), ("knn", KNeighborsClassifier(3))])
    con_union.fit(entrenamiento, y)
    con_matriz = Pipeline([("escala", StandardScaler()), ("knn", KNeighborsClassifier(3))])
    con_matriz.fit(_matriz_de_filas(entrenamiento), y)

    predicho = con_union.predict(prueba)
    np.testing.assert_array_equal(predicho, con_matriz.predict(_matriz_de_filas(prueba)))
    assert list(predicho) == etiquetas[8:]


# ---------------------------------------------------------------------------------------
#   NOMBRES Y SALIDA
# ---------------------------------------------------------------------------------------
def test_nombres_de_las_columnas():
    assert list(TransformadorPsi().get_feature_names_out()) == mt.nombres_psi()
    assert list(TransformadorHu().get_feature_names_out()) == mt.nombres_hu()
    union = crear_union().fit([red_cuadrada(10)])
    assert list(union.get_feature_names_out()) == mt.nombres_columnas()


def test_siempre_devuelve_numpy():
    # aunque se pida otro formato en scikit-learn
    for transformador in (TransformadorPsi(), TransformadorHu(), crear_union(), clone(crear_union())):
        with sklearn.config_context(transform_output="pandas"):
            salida = transformador.fit_transform([red_cuadrada(10)])
        assert type(salida) is np.ndarray


# ---------------------------------------------------------------------------------------
#   NO APRENDEN
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("clase", [TransformadorPsi, TransformadorHu])
def test_no_aprende(clase):
    configs = [agitar(red_hexagonal(10, 10), 0.05)]
    sin_fit = clase().transform(configs)

    transformador = clase()
    antes = dict(vars(transformador))
    devuelto = transformador.fit([red_cuadrada(10)])
    assert devuelto is transformador
    assert vars(transformador) == antes         # fit no guarda nada
    np.testing.assert_array_equal(transformador.transform(configs), sin_fit)
    np.testing.assert_array_equal(clone(transformador).transform(configs), sin_fit)


def test_cada_fila_no_depende_de_las_demas():
    a = agitar(red_cuadrada(10), 0.05)
    b = agitar(red_hexagonal(10, 10), 0.05)
    juntas = crear_union().fit_transform([a, b])
    np.testing.assert_array_equal(juntas[0], crear_union().fit_transform([a])[0])
    np.testing.assert_array_equal(juntas[1], crear_union().fit_transform([b])[0])


# ---------------------------------------------------------------------------------------
#   ENTRADA
# ---------------------------------------------------------------------------------------
def test_redes_perfectas():
    psi = TransformadorPsi().transform([red_cuadrada(10), red_hexagonal(10, 10)])
    nombres = mt.nombres_psi()
    assert psi[0, nombres.index("psi4_media")] == pytest.approx(1)
    assert psi[1, nombres.index("psi6_media")] == pytest.approx(1)


def test_lista_vacia():
    assert TransformadorPsi().transform([]).shape == (0, 12)
    assert TransformadorHu().transform([]).shape == (0, 14)


@pytest.mark.parametrize("entrada", [np.zeros((3, 26)), red_cuadrada(5), [np.zeros((4, 2))]])
def test_solo_acepta_una_lista_de_configuraciones(entrada):
    with pytest.raises(TypeError):
        TransformadorPsi().transform(entrada)
