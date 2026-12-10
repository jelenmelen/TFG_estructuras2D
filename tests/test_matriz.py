import csv
import json

import numpy as np
import pytest

from estructuras2d import matriz as mt
from estructuras2d import momentos_hu as mh
from estructuras2d import parametros_orden as po
from estructuras2d import vecinos as v
from estructuras2d.lectura import info_fichero, leer_frames


def _frame_h(carpeta_datos):
    """Un frame fijo: el último de H-p8-T0.1"""
    ruta = next(carpeta_datos.rglob("movie-l1.40-H-p8-T0.1.nc"))
    return leer_frames(ruta, frames=[-1])[0]


# ---------------------------------------------------------------------------------------
#   CADA DESCRIPTOR CON SUS VECINAS
# ---------------------------------------------------------------------------------------
def test_la_fila_coincide_con_psi_y_hu_por_separado(carpeta_datos):
    c = _frame_h(carpeta_datos)
    caracteristicas, _ = mt.calcular_fila(c)

    rc = v.radio_relativo(c.posiciones, c.caja)
    esperado = po.resumir(v.radio_kdtree(c.posiciones, c.caja, rc))
    d1 = v.distancia_primera_vecina(c.posiciones, c.caja)
    vecinos_parche = v.radio_kdtree(c.posiciones, c.caja, 2.5 * d1)
    esperado.update(mh.resumir_hu(vecinos_parche, d1))

    assert set(caracteristicas) == set(esperado)
    for nombre in esperado:
        assert caracteristicas[nombre] == pytest.approx(esperado[nombre], rel=1e-12)


def test_con_las_vecinas_de_psi_hu_no_coincide(carpeta_datos):
    # control del anterior: si Hu usara las vecinas de psi, el test lo notaría
    c = _frame_h(carpeta_datos)
    caracteristicas, _ = mt.calcular_fila(c)
    d1 = v.distancia_primera_vecina(c.posiciones, c.caja)
    vecinos_psi = v.radio_kdtree(c.posiciones, c.caja, v.FACTOR_RC * d1)
    equivocado = mh.resumir_hu(vecinos_psi, d1)
    assert abs(equivocado["hu1_media"] - caracteristicas["hu1_media"]) > 0.01


def test_cada_busqueda_usa_su_radio(carpeta_datos):
    c = _frame_h(carpeta_datos)
    d1 = v.distancia_primera_vecina(c.posiciones, c.caja)
    vecinos_psi = mt.buscar_vecinos_psi(c, d1)
    vecinos_parche = mt.buscar_vecinos_parche(c, d1)
    esperado_psi = v.radio_kdtree(c.posiciones, c.caja, 1.3 * d1)
    esperado_parche = v.radio_kdtree(c.posiciones, c.caja, 2.5 * d1)
    np.testing.assert_array_equal(vecinos_psi.indices, esperado_psi.indices)
    np.testing.assert_array_equal(vecinos_parche.indices, esperado_parche.indices)


def test_un_solo_arbol_por_frame(carpeta_datos, monkeypatch):
    c = _frame_h(carpeta_datos)
    esperado, _ = mt.calcular_fila(c)
    construidos = []
    original = v.crear_arbol

    def contar(posiciones, caja):
        construidos.append(1)
        return original(posiciones, caja)

    monkeypatch.setattr(v, "crear_arbol", contar)
    fila, tiempos = mt.calcular_fila(c)
    assert len(construidos) == 1
    assert fila == esperado
    assert "t_arbol" in tiempos


def test_con_arbol_o_sin_el_salen_las_mismas_vecinas(carpeta_datos):
    c = _frame_h(carpeta_datos)
    arbol = v.crear_arbol(c.posiciones, c.caja)
    d1 = v.distancia_primera_vecina(c.posiciones, c.caja, arbol=arbol)
    assert d1 == v.distancia_primera_vecina(c.posiciones, c.caja)
    con_arbol = mt.buscar_vecinos_parche(c, d1, arbol=arbol)
    sin_arbol = mt.buscar_vecinos_parche(c, d1)
    np.testing.assert_array_equal(con_arbol.indices, sin_arbol.indices)
    np.testing.assert_array_equal(con_arbol.desplazamientos, sin_arbol.desplazamientos)


def test_calcular_fila_con_otros_parametros(carpeta_datos):
    c = _frame_h(carpeta_datos)
    d1 = v.distancia_primera_vecina(c.posiciones, c.caja)
    fila, _ = mt.calcular_fila(c, factor_rc=1.2, radio_parche=1.5, sigma=0.3, margen=2, pixeles=16)
    esperado = po.resumir(v.radio_kdtree(c.posiciones, c.caja, 1.2 * d1))
    vecinos_parche = v.radio_kdtree(c.posiciones, c.caja, 1.5 * d1)
    esperado.update(mh.resumir_hu(vecinos_parche, d1, radio_parche=1.5, sigma=0.3, margen=2, pixeles=16))
    for nombre in esperado:
        assert fila[nombre] == pytest.approx(esperado[nombre], rel=1e-12)


@pytest.mark.parametrize("buscar", [v.radio_fuerza_bruta, v.radio_celdas])
def test_otro_metodo_de_busqueda_da_lo_mismo(carpeta_datos, buscar):
    # solo cambia el orden de las vecinas, y con él el redondeo de las sumas
    c = _frame_h(carpeta_datos)
    esperado, _ = mt.calcular_fila(c)
    fila, _ = mt.calcular_fila(c, buscar=buscar)
    for nombre in esperado:
        assert fila[nombre] == pytest.approx(esperado[nombre], rel=1e-6, abs=1e-9)


# ---------------------------------------------------------------------------------------
#   COLUMNAS Y FILAS
# ---------------------------------------------------------------------------------------
def test_las_26_columnas(carpeta_datos):
    nombres = mt.nombres_columnas()
    assert len(nombres) == 26
    assert len(set(nombres)) == 26
    # N, densidad, caja o d1 serían un atajo para el clasificador: solo hay psi y Hu
    for nombre in nombres:
        assert nombre.startswith("psi") or nombre.startswith("hu")

    caracteristicas, _ = mt.calcular_fila(_frame_h(carpeta_datos))
    assert list(caracteristicas) == nombres         # en el mismo orden


def test_nombres_de_psi_y_hu():
    assert len(mt.nombres_psi()) == 12
    assert len(mt.nombres_hu()) == 14
    assert mt.nombres_columnas() == mt.nombres_psi() + mt.nombres_hu()


def test_generar_matriz_de_un_fichero_comprimido(carpeta_datos):
    ruta = next(carpeta_datos.rglob("movie-l1.40-H-p12-l1.40-H-p14-T0.1.nc"))
    filas, tiempos, t_lectura = mt.generar_matriz([info_fichero(ruta)])

    assert len(filas) == 11
    assert len(tiempos) == 11
    assert t_lectura > 0
    for n_frame in range(11):
        fila = filas[n_frame]
        assert list(fila) == list(mt.COLUMNAS_INFO) + mt.nombres_columnas()
        assert fila["frame"] == n_frame
        assert fila["etiqueta"] == "H"
        assert fila["serie"] == "H-p12"             # la serie de la que parte
        assert fila["presion"] == 14.0              # la presión final
        assert fila["n_particulas"] == 2112
        assert tiempos[n_frame]["fichero"] == fila["fichero"]
        assert tiempos[n_frame]["frame"] == n_frame
        for nombre in mt.nombres_columnas():
            assert np.isfinite(fila[nombre])


def test_guardar_y_leer_el_csv(tmp_path):
    # los números se guardan sin redondear: al leerlos salen exactamente los mismos
    filas = [
        {"fichero": "a.nc", "frame": 0, "psi4_media": 1 / 3, "hu5_std": 1.2345678901234567e-15},
        {"fichero": "b.nc", "frame": 1, "psi4_media": 0.1 + 0.2, "hu5_std": -14.5},
    ]
    ruta = tmp_path / "tabla.csv"
    mt.guardar_csv(ruta, filas)
    with open(ruta, newline="", encoding="utf-8") as f:
        leidas = list(csv.DictReader(f))

    assert len(leidas) == 2
    for i in range(2):
        assert leidas[i]["fichero"] == filas[i]["fichero"]
        assert int(leidas[i]["frame"]) == filas[i]["frame"]
        assert float(leidas[i]["psi4_media"]) == filas[i]["psi4_media"]
        assert float(leidas[i]["hu5_std"]) == filas[i]["hu5_std"]


# ---------------------------------------------------------------------------------------
#   HILOS
# ---------------------------------------------------------------------------------------
def test_con_varios_hilos_da_lo_mismo(carpeta_datos):
    # cKDTree con varios hilos da las mismas vecinas en el mismo orden: características idénticas
    c = _frame_h(carpeta_datos)
    uno, _ = mt.calcular_fila(c)
    varios, _ = mt.calcular_fila(c, hilos=2)
    for nombre in mt.nombres_columnas():
        assert varios[nombre] == uno[nombre]


@pytest.mark.parametrize("hilos", [0, -1])
def test_hilos_menor_que_uno_da_error(hilos):
    with pytest.raises(ValueError):
        mt.calcular_fila(None, hilos=hilos)     # el error salta antes de usar la configuración


def test_los_parametros_anotan_los_hilos(tmp_path):
    ruta = tmp_path / "parametros.json"
    mt.guardar_parametros(ruta, 3, 0.5)
    assert json.loads(ruta.read_text(encoding="utf-8"))["busqueda_hilos"] == mt.HILOS
    mt.guardar_parametros(ruta, 3, 0.5, hilos=16)
    assert json.loads(ruta.read_text(encoding="utf-8"))["busqueda_hilos"] == 16


# ---------------------------------------------------------------------------------------
#   LOTES DE HU
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("lote", [700, 2048, 5000])     # varios lotes (el último incompleto), uno justo y otro mayor que N
def test_con_lotes_da_lo_mismo(carpeta_datos, lote):
    c = _frame_h(carpeta_datos)
    sin_lote, tiempos_sin = mt.calcular_fila(c)
    con_lote, tiempos_con = mt.calcular_fila(c, lote=lote)
    assert list(tiempos_con) == list(tiempos_sin)
    for nombre in mt.nombres_columnas():
        assert con_lote[nombre] == pytest.approx(sin_lote[nombre], rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("lote", [0, -5])
def test_lote_menor_que_uno_da_error(lote):
    with pytest.raises(ValueError):
        mt.calcular_fila(None, lote=lote)       # el error salta antes de usar la configuración
