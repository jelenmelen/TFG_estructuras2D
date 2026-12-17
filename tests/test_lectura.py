import numpy as np
import pytest

from estructuras2d.lectura import info_fichero, leer_frames, listar_ficheros


def test_info_del_nombre():
    # no necesita los datos: solo lee el nombre, el fichero no tiene que existir
    i = info_fichero("datos/HSSS_2D/Sigma/movie-l1.40-SIG-p14-T0.15.nc")
    assert i.etiqueta == "SIGMA"         # SIG -> SIGMA
    assert i.presion == 14.0
    assert i.temperatura == 0.15
    assert i.serie == "SIGMA-p14"


def test_fichero_comprimido_va_a_la_serie_de_partida():
    # caso especial: parte de H p12 y se comprime hasta p14
    i = info_fichero("movie-l1.40-H-p12-l1.40-H-p14-T0.2.nc")
    assert i.serie == "H-p12"            # va a la serie de la que parte
    assert i.presion == 14.0             # pero su presión es la final


def test_hex_p40_va_a_la_serie_hex_p60():
    # HEX-p40 se simuló a p = 60: cambia la serie, pero la presión sigue siendo la del nombre
    i = info_fichero("movie-l1.40-HEX-p40-T0.1.nc")
    assert i.serie == "HEX-p60"
    assert i.presion == 40.0


def test_sin_corregir_series_hex_p40_se_queda():
    # en HSSS_2D_nuevo, HEX-p40 sí está simulada a p = 40
    i = info_fichero("movie-l1.40-HEX-p40-T0.1.nc", corregir_series=False)
    assert i.serie == "HEX-p40"
    assert i.presion == 40.0


def test_listar_ficheros_sin_corregir_series(tmp_path):
    (tmp_path / "HEX-p40").mkdir()
    (tmp_path / "HEX-p40" / "movie-l1.40-HEX-p40-T0.1.nc").touch()      # solo se lee el nombre
    assert listar_ficheros(tmp_path)[0].serie == "HEX-p60"
    assert listar_ficheros(tmp_path, corregir_series=False)[0].serie == "HEX-p40"


def test_nombre_no_reconocido():
    with pytest.raises(ValueError):
        info_fichero("movie-l1.40-XX-p5-T0.1.nc")        # la clase XX no existe
    with pytest.raises(ValueError):
        info_fichero("otro_fichero.nc")


def test_dataset_tiene_21_series_y_5_clases(carpeta_datos):
    # carpeta_datos viene de conftest.py; si no hay datos, el test se salta
    infos = listar_ficheros(carpeta_datos)

    series = set()          # conjunto: no guarda repetidos
    etiquetas = set()
    for info in infos:
        series.add(info.serie)
        etiquetas.add(info.etiqueta)

    assert len(infos) == 103            # número de ficheros .nc
    assert len(series) == 21           # HEX-p40 va con HEX-p60
    assert etiquetas == {"SQ", "HEX", "H", "SIGMA", "FLUIDO"}   # las 5 clases


def test_frames_dentro_de_la_caja(carpeta_datos):
    ruta = next(carpeta_datos.rglob("movie-l1.40-H-p12-T0.1.nc"))    # busca el fichero en las subcarpetas
    frames = leer_frames(ruta)                                       # todos los frames del fichero
    for c in frames:
        assert c.posiciones.shape[1] == 2                            # solo x e y, la z se ha quitado
        assert np.all(c.posiciones >= 0) and np.all(c.posiciones < c.caja)   # origen restado y envuelto


def test_leer_solo_algunos_frames(carpeta_datos):
    ruta = next(carpeta_datos.rglob("movie-l1.40-H-p12-T0.1.nc"))
    todos = leer_frames(ruta)
    primero_y_ultimo = leer_frames(ruta, frames=[0, -1])

    assert len(primero_y_ultimo) == 2
    assert np.allclose(primero_y_ultimo[0].posiciones, todos[0].posiciones)     # el primero
    assert np.allclose(primero_y_ultimo[1].posiciones, todos[-1].posiciones)    # el último


def test_misma_particula_en_todos_los_frames(carpeta_datos):
    # la partícula i debe ser la misma en dos frames seguidos: se mueve muy poco entre uno y otro
    ruta = next(carpeta_datos.rglob("movie-l1.40-SQ-p10-T0.1.nc"))
    frames = leer_frames(ruta, frames=[0, 1])
    desplazamiento = frames[1].posiciones - frames[0].posiciones
    desplazamiento = desplazamiento - frames[0].caja * np.round(desplazamiento / frames[0].caja)   # imagen mínima
    assert np.abs(desplazamiento).max() < 1.0      # ninguna partícula salta más de un diámetro
