import numpy as np
import pytest
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold

from estructuras2d import clasificacion as cl
from estructuras2d import matriz as mt

# número de frames de cada serie del conjunto de datos
SERIES = {
    "FLUIDO-p10": 55, "FLUIDO-p5": 77, "FLUIDO-p8": 66,
    "H-p10": 44, "H-p12": 77, "H-p16": 22, "H-p20": 11, "H-p8": 22,
    "HEX-p100": 99, "HEX-p50": 99, "HEX-p60": 198, "HEX-p80": 99,     # HEX-p40 va con HEX-p60
    "SIGMA-p10": 33, "SIGMA-p12": 44, "SIGMA-p14": 33, "SIGMA-p16": 33, "SIGMA-p18": 22, "SIGMA-p20": 11,
    "SQ-p10": 33, "SQ-p6": 22, "SQ-p8": 33,
}


def _series_reales():
    """Etiqueta y serie de cada frame, como en el conjunto de datos"""
    etiquetas = []
    series = []
    for serie, n in SERIES.items():
        for _ in range(n):
            etiquetas.append(serie.split("-")[0])
            series.append(serie)
    return np.array(etiquetas), np.array(series)


def _datos_sinteticos(n_por_serie=6, n_series=3):
    """Clases bien separadas, con un desplazamiento propio de cada serie"""
    rng = np.random.default_rng(0)
    X = []
    etiquetas = []
    series = []
    for c in range(len(cl.ETIQUETAS)):
        centro = rng.normal(0, 5, 26)
        for s in range(n_series):
            desplazamiento = rng.normal(0, 0.3, 26)
            for _ in range(n_por_serie):
                X.append(centro + desplazamiento + rng.normal(0, 0.3, 26))
                etiquetas.append(cl.ETIQUETAS[c])
                series.append(f"{cl.ETIQUETAS[c]}-p{s}")
    return np.array(X), np.array(etiquetas), np.array(series)


# ---------------------------------------------------------------------------------------
#   COLUMNAS Y LECTURA
# ---------------------------------------------------------------------------------------
def test_columnas_de_cada_conjunto():
    nombres = np.array(mt.nombres_columnas())
    assert list(nombres[cl.columnas_conjunto("psi")]) == mt.nombres_psi()
    assert list(nombres[cl.columnas_conjunto("hu")]) == mt.nombres_hu()
    assert list(nombres[cl.columnas_conjunto("psi+hu")]) == mt.nombres_columnas()
    with pytest.raises(ValueError):
        cl.columnas_conjunto("otro")


def _fila(valor):
    """Una fila completa de la matriz, con un valor en todas las características"""
    fila = {"fichero": "a.nc", "frame": 3, "etiqueta": "H", "serie": "H-p12", "presion": 14.0, "temperatura": 0.1,
            "n_particulas": 2112}
    for nombre in mt.nombres_columnas():
        fila[nombre] = valor
    return fila


def test_leer_matriz(tmp_path):
    ruta = tmp_path / "matriz.csv"
    mt.guardar_csv(ruta, [_fila(1 / 3), _fila(-1e-15)])
    datos = cl.leer_matriz(ruta)
    assert datos.X.shape == (2, 26)
    assert np.all(datos.X[0] == 1 / 3)
    assert np.all(datos.X[1] == -1e-15)
    assert list(datos.etiquetas) == ["H", "H"]
    assert list(datos.series) == ["H-p12", "H-p12"]
    assert datos.frames[0] == 3
    assert datos.presiones[0] == 14.0
    assert datos.temperaturas[0] == 0.1


def test_leer_matriz_con_otras_columnas(tmp_path):
    ruta = tmp_path / "matriz.csv"
    fila = _fila(1.0)
    del fila["psi4_std"]
    mt.guardar_csv(ruta, [fila])
    with pytest.raises(ValueError):
        cl.leer_matriz(ruta)


# ---------------------------------------------------------------------------------------
#   VALIDACIÓN POR SERIES
# ---------------------------------------------------------------------------------------
def test_particiones_con_las_series_reales():
    etiquetas, series = _series_reales()
    X = np.zeros((len(series), 1))
    assert len(series) == 1133
    n_externas = 0
    n_sin_alguna_clase = 0
    for entrenamiento, prueba in LeaveOneGroupOut().split(X, etiquetas, series):
        n_externas += 1
        assert not set(series[entrenamiento]) & set(series[prueba])
        interna = StratifiedGroupKFold(cl.PARTICIONES_INTERNAS)
        y = etiquetas[entrenamiento]
        g = series[entrenamiento]
        for ajuste, validacion in interna.split(X[entrenamiento], y, g):
            assert not set(g[ajuste]) & set(g[validacion])
            assert set(y[ajuste]) == set(cl.ETIQUETAS)      # siempre se entrena con las 5 clases
            if set(y[validacion]) != set(cl.ETIQUETAS):
                n_sin_alguna_clase += 1
    assert n_externas == 21
    assert n_sin_alguna_clase == 6      # quedan 2 series de SQ o FLUIDO para 3 particiones


@pytest.mark.parametrize("nombre", cl.CLASIFICADORES)
def test_la_busqueda_usa_particiones_por_grupos_y_sin_pesos(nombre):
    busqueda = cl.crear_busqueda(nombre)
    assert isinstance(busqueda.cv, StratifiedGroupKFold)
    assert list(busqueda.estimator.named_steps) == ["escala", "clasificador"]
    parametros = busqueda.estimator.named_steps["clasificador"].get_params()
    assert parametros.get("class_weight") is None
    assert not parametros.get("early_stopping", False)


def test_pesos_solo_donde_existen():
    for nombre in cl.CON_PESOS:
        clasificador, _ = cl.crear_clasificador(nombre, pesos="balanced")
        assert clasificador.class_weight == "balanced"
    for nombre in ("knn", "mlp"):
        with pytest.raises(ValueError):
            cl.crear_clasificador(nombre, pesos="balanced")


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_cuenta_los_mlp_sin_converger(monkeypatch):
    # con 2 iteraciones no converge ninguno: 9 combinaciones x 3 particiones internas
    X, etiquetas, series = _datos_sinteticos(n_por_serie=3)
    monkeypatch.setattr(cl, "MAX_ITER_MLP", 2)
    _, particiones = cl.evaluar(X, etiquetas, series, "mlp", procesos=1)
    for particion in particiones:
        assert not particion["converge"]
        assert particion["internos_sin_converger"] == 27


def test_evaluar_predice_cada_frame_sin_su_serie(monkeypatch):
    X, etiquetas, series = _datos_sinteticos()
    vistas = []
    original = cl.ajustar_particion

    def espiar(X, etiquetas, series, entrenamiento, *resto):
        vistas.append(set(series[entrenamiento]))
        return original(X, etiquetas, series, entrenamiento, *resto)

    monkeypatch.setattr(cl, "ajustar_particion", espiar)
    predichas, particiones = cl.evaluar(X, etiquetas, series, "knn", procesos=1)
    assert len(particiones) == len(set(series))
    for i in range(len(particiones)):
        assert particiones[i]["serie"] not in vistas[i]
        assert len(vistas[i]) == len(set(series)) - 1
    np.testing.assert_array_equal(predichas, etiquetas)     # clases muy separadas: las acierta todas


@pytest.mark.parametrize("nombre", ["knn", "svm"])
def test_los_datos_de_prueba_no_influyen(nombre):
    X, etiquetas, series = _datos_sinteticos()
    entrenamiento = np.flatnonzero(series != "SQ-p0")
    otra = X.copy()
    otra[series == "SQ-p0"] = 1000.0

    a = cl.ajustar_particion(X, etiquetas, series, entrenamiento, nombre, procesos=1)
    b = cl.ajustar_particion(otra, etiquetas, series, entrenamiento, nombre, procesos=1)
    escala_a = a.best_estimator_.named_steps["escala"]
    escala_b = b.best_estimator_.named_steps["escala"]
    np.testing.assert_array_equal(escala_a.mean_, X[entrenamiento].mean(axis=0))
    np.testing.assert_array_equal(escala_a.mean_, escala_b.mean_)
    np.testing.assert_array_equal(escala_a.scale_, escala_b.scale_)
    assert a.best_params_ == b.best_params_


def test_misma_semilla_mismo_resultado():
    X, etiquetas, series = _datos_sinteticos(n_por_serie=3)
    entrenamiento = np.flatnonzero(series != "H-p1")
    a = cl.ajustar_particion(X, etiquetas, series, entrenamiento, "mlp", semilla=0, procesos=1)
    b = cl.ajustar_particion(X, etiquetas, series, entrenamiento, "mlp", semilla=0, procesos=1)
    assert a.best_params_ == b.best_params_
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))


# ---------------------------------------------------------------------------------------
#   MÉTRICAS
# ---------------------------------------------------------------------------------------
def _caso_a_mano():
    """4 frames de H (uno se confunde con SIGMA), 2 de SIGMA, 2 de SQ, 1 de HEX y 1 de FLUIDO"""
    reales = np.array(["H", "H", "H", "H", "SIGMA", "SIGMA", "SQ", "SQ", "HEX", "FLUIDO"])
    predichas = np.array(["H", "H", "H", "SIGMA", "SIGMA", "SIGMA", "SQ", "SQ", "HEX", "FLUIDO"])
    series = np.array(["H-p8", "H-p8", "H-p10", "H-p10", "S-p1", "S-p1", "Q-p1", "Q-p1", "X-p1", "F-p1"])
    return reales, predichas, series


def test_matriz_de_confusion():
    reales, predichas, _ = _caso_a_mano()
    confusion = cl.matriz_confusion(reales, predichas)
    h = cl.ETIQUETAS.index("H")
    sigma = cl.ETIQUETAS.index("SIGMA")
    assert confusion.sum() == 10
    assert confusion[h, h] == 3
    assert confusion[h, sigma] == 1
    assert confusion[sigma, h] == 0


def test_metricas_por_clase():
    reales, predichas, _ = _caso_a_mano()
    por_clase = {}
    for fila in cl.metricas_por_clase(reales, predichas):
        por_clase[fila["etiqueta"]] = fila
    assert por_clase["H"]["recall"] == pytest.approx(3 / 4)
    assert por_clase["H"]["precision"] == 1.0
    assert por_clase["H"]["n_frames"] == 4
    assert por_clase["SIGMA"]["recall"] == 1.0
    assert por_clase["SIGMA"]["precision"] == pytest.approx(2 / 3)


def test_resultados_por_serie_y_resumen():
    reales, predichas, series = _caso_a_mano()
    por_serie = {}
    for fila in cl.resultados_por_serie(reales, predichas, series):
        por_serie[fila["serie"]] = fila
    assert por_serie["H-p10"]["acierto"] == 0.5
    assert por_serie["H-p10"]["confundida_con"] == "SIGMA"
    assert por_serie["H-p8"]["fallos"] == 0
    assert por_serie["H-p8"]["confundida_con"] == ""

    resumen = cl.resumen_global(reales, predichas, series)
    assert resumen["exactitud"] == pytest.approx(0.9)
    assert resumen["exactitud_balanceada"] == pytest.approx((0.75 + 4) / 5)
    assert resumen["acierto_medio_series"] == pytest.approx(5.5 / 6)
    assert resumen["fallos"] == 1


def test_exactitud_balanceada_solo_con_las_clases_presentes():
    reales = np.array(["H", "H", "SQ"])
    predichas = np.array(["H", "SIGMA", "SQ"])
    assert cl.exactitud_balanceada(reales, predichas) == pytest.approx(0.75)
