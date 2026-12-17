import numpy as np
import pytest

from estructuras2d import clasificacion as cl
from estructuras2d import prediccion as pr

CABECERA = ("fichero,carpeta,serie,T,densidad,d1,msd,persistencia,ganancia,jaccard,persistencia_local,"
            "referencia,z,etiqueta")


def _linea(fichero, carpeta, temperatura, etiqueta):
    """Una línea de un CSV de etiquetas, con las columnas del cotutor"""
    return f"{fichero},{carpeta},H-p9,{temperatura},1.1,0.94,0.01,1.0,0.0,1.0,1.0,conf.data,5.0,{etiqueta}"


def _escribir(ruta, lineas):
    ruta.write_text("\n".join([CABECERA] + lineas) + "\n", encoding="utf-8")


def _datos(ficheros, temperaturas, n_frames=3):
    """DatosMatriz con n_frames por fichero y sin características"""
    n = len(ficheros) * n_frames
    return cl.DatosMatriz(
        X=np.zeros((n, 26)),
        etiquetas=np.repeat("H", n),
        series=np.repeat("H-p9", n),
        ficheros=np.repeat(ficheros, n_frames),
        frames=np.tile(np.arange(n_frames), len(ficheros)),
        presiones=np.full(n, 9.0),
        temperaturas=np.repeat(temperaturas, n_frames),
    )


def _datos_sinteticos(n_por_serie=8, n_series=3):
    """Clases bien separadas, con un desplazamiento propio de cada serie"""
    rng = np.random.default_rng(0)
    n_clases = len(cl.ETIQUETAS)
    etiquetas = np.repeat(cl.ETIQUETAS, n_series * n_por_serie)
    grupo = np.repeat(np.arange(n_clases * n_series), n_por_serie)
    centros = np.repeat(rng.normal(0, 5, (n_clases, 6)), n_series, axis=0)
    centros += rng.normal(0, 0.3, centros.shape)
    X = centros[grupo] + rng.normal(0, 0.3, (len(grupo), 6))
    return X, etiquetas, grupo.astype(str)


# ---------------------------------------------------------------------------------------
#   ETIQUETA INDEPENDIENTE
# ---------------------------------------------------------------------------------------
def test_leer_y_unir_etiquetas(tmp_path):
    ruta = tmp_path / "etiquetas.csv"
    _escribir(ruta, [_linea("a.nc", "bloque1_prueba/H-p9", 0.1, "H"),
                     _linea("b.nc", "bloque1_prueba/H-p9", 0.25, "FLUIDO"),
                     _linea("c.nc", "bloque1_prueba/H-p9", 0.3, "indeterminado")])
    etiquetas = pr.leer_etiquetas(ruta)
    assert etiquetas["b.nc"]["etiqueta"] == "FLUIDO"
    assert etiquetas["b.nc"]["temperatura"] == 0.25

    # los ficheros de la matriz van en otro orden: se cruza por el nombre
    unidas = pr.unir_etiquetas(_datos(["c.nc", "a.nc", "b.nc"], [0.3, 0.1, 0.25]), etiquetas, "bloque1_prueba")
    assert list(unidas) == ["indeterminado"] * 3 + ["H"] * 3 + ["FLUIDO"] * 3


def test_etiquetas_con_fichero_repetido_o_desconocidas(tmp_path):
    ruta = tmp_path / "etiquetas.csv"
    linea = _linea("a.nc", "bloque1_prueba/H-p9", 0.1, "H")
    _escribir(ruta, [linea, linea])
    with pytest.raises(ValueError, match="repetido"):
        pr.leer_etiquetas(ruta)
    _escribir(ruta, [_linea("a.nc", "bloque1_prueba/H-p9", 0.1, "otra")])
    with pytest.raises(ValueError, match="no reconocida"):
        pr.leer_etiquetas(ruta)


def test_unir_comprueba_ficheros_bloque_y_temperatura(tmp_path):
    ruta = tmp_path / "etiquetas.csv"
    _escribir(ruta, [_linea("a.nc", "bloque1_prueba/H-p9", 0.1, "H")])
    etiquetas = pr.leer_etiquetas(ruta)
    with pytest.raises(ValueError, match="mismos ficheros"):        # b.nc, sin etiqueta
        pr.unir_etiquetas(_datos(["a.nc", "b.nc"], [0.1, 0.2]), etiquetas, "bloque1_prueba")
    with pytest.raises(ValueError, match="mismos ficheros"):        # a.nc, sin fichero en la matriz
        pr.unir_etiquetas(_datos(["b.nc"], [0.1]), etiquetas, "bloque1_prueba")
    with pytest.raises(ValueError, match="no de bloque3_fusion"):
        pr.unir_etiquetas(_datos(["a.nc"], [0.1]), etiquetas, "bloque3_fusion")
    with pytest.raises(ValueError, match="temperatura"):
        pr.unir_etiquetas(_datos(["a.nc"], [0.2]), etiquetas, "bloque1_prueba")


def test_no_cuentan_el_frame_0_ni_las_etiquetas_sin_clase():
    etiquetas = np.array(["H", "H", "FLUIDO", "transformado", "indeterminado"])
    frames = np.array([0, 1, 10, 1, 1])
    assert list(pr.cuentan(etiquetas, frames)) == [False, True, True, False, False]


# ---------------------------------------------------------------------------------------
#   ENTRENAMIENTO Y PROBABILIDADES
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("nombre", ["knn", "svm"])
def test_probabilidades_en_el_orden_de_etiquetas(nombre):
    X, etiquetas, series = _datos_sinteticos()
    busqueda = pr.entrenar(X, etiquetas, series, nombre, procesos=1)
    probabilidad = pr.probabilidades(busqueda, nombre, X, etiquetas, series, X)
    assert probabilidad.shape == (len(X), 5)
    assert np.allclose(probabilidad.sum(axis=1), 1)
    # scikit-learn ordena las clases alfabéticamente, y ETIQUETAS no: si no se reordenaran, esto fallaría
    assert list(busqueda.classes_) != list(cl.ETIQUETAS)
    mas_probable = np.array(cl.ETIQUETAS)[np.argmax(probabilidad, axis=1)]
    assert np.array_equal(mas_probable, etiquetas)
    assert np.array_equal(busqueda.predict(X), etiquetas)


def test_la_calibracion_no_mezcla_series():
    X, etiquetas, series = _datos_sinteticos()
    busqueda = pr.entrenar(X, etiquetas, series, "svm", procesos=1)
    calibrado = pr._calibrar(busqueda.best_estimator_, X, etiquetas, series)
    assert len(calibrado.cv) == cl.PARTICIONES_INTERNAS
    for entrenamiento, prueba in calibrado.cv:
        assert set(series[entrenamiento]).isdisjoint(series[prueba])


def test_entrenar_usa_todas_las_filas():
    X, etiquetas, series = _datos_sinteticos()
    busqueda = pr.entrenar(X, etiquetas, series, "knn", procesos=1)
    assert busqueda.best_estimator_.named_steps["clasificador"].n_samples_fit_ == len(X)


# ---------------------------------------------------------------------------------------
#   MÉTRICAS
# ---------------------------------------------------------------------------------------
def test_acierto_por_serie_con_varias_clases():
    # la serie H-p9 funde: tiene frames H y FLUIDO, y uno que no cuenta
    reales = np.array(["H", "H", "FLUIDO", "FLUIDO", "transformado", "transformado"])
    predichas = np.array(["H", "SIGMA", "FLUIDO", "FLUIDO", "HEX", "HEX"])
    series = np.array(["H-p9", "H-p9", "H-p9", "H-p9", "H-p9", "H-p18"])
    filas = pr.acierto_por_serie(reales, predichas, series)
    assert filas[0] == {"serie": "H-p18", "n_frames": 0, "fallos": 0, "acierto": None}
    assert filas[1] == {"serie": "H-p9", "n_frames": 4, "fallos": 1, "acierto": 0.75}


def test_confusion_ampliada():
    reales = np.array(["H", "H", "transformado", "indeterminado"])
    predichas = np.array(["H", "SIGMA", "HEX", "HEX"])
    confusion = pr.confusion_ampliada(reales, predichas)
    esperada = np.zeros((7, 5), dtype=int)
    esperada[2, 2] = 1          # H
    esperada[2, 3] = 1          # H predicha como SIGMA
    esperada[5, 4] = 1          # transformado
    esperada[6, 4] = 1          # indeterminado
    assert np.array_equal(confusion, esperada)


def test_por_temperatura():
    reales = np.array(["FLUIDO", "FLUIDO", "FLUIDO", "H"])
    predichas = np.array(["FLUIDO", "H", "FLUIDO", "H"])
    probabilidad = np.zeros((4, 5))
    probabilidad[:, 0] = [0.9, 0.3, 0.9, 0.0]
    probabilidad[:, 2] = [0.1, 0.7, 0.1, 1.0]
    temperaturas = np.array([0.25, 0.25, 0.25, 0.1])
    filas = pr.por_temperatura(reales, predichas, probabilidad, np.repeat("H-p9", 4), temperaturas)
    assert len(filas) == 2
    assert filas[0]["temperatura"] == 0.1           # ordenadas por temperatura
    assert filas[0]["predicha"] == "H"
    assert filas[1]["etiqueta"] == "FLUIDO"
    assert filas[1]["predicha"] == "FLUIDO"
    assert (filas[1]["n_predicha"], filas[1]["n_frames"]) == (2, 3)
    assert filas[1]["prob_FLUIDO"] == pytest.approx(0.7)


def test_resumen():
    reales = np.array(["H", "H", "H", "FLUIDO"])
    predichas = np.array(["H", "H", "SIGMA", "FLUIDO"])
    resumen = pr.resumen(reales, predichas)
    assert resumen["n_frames"] == 4
    assert resumen["fallos"] == 1
    assert resumen["exactitud"] == 0.75
    assert resumen["exactitud_balanceada"] == pytest.approx((2 / 3 + 1) / 2)
