import numpy as np
import pytest

from estructuras2d import momentos_hu as mh
from estructuras2d import vecinos as v
from estructuras2d.lectura import Configuracion, leer_frames
from estructuras2d.periodicidad import envolver
from estructuras2d.redes import agitar, red_cuadrada, red_hexagonal


def _parche(config):
    """Vecinas del parche de cada partícula (a menos de 2.5 * d1) y d1"""
    d1 = v.distancia_primera_vecina(config.posiciones, config.caja)
    vec = v.radio_kdtree(config.posiciones, config.caja, mh.RADIO_PARCHE * d1)
    return vec, d1


def _hu(config):
    """Los 7 invariantes de cada partícula, sin logaritmo"""
    vec, d1 = _parche(config)
    return mh.momentos_hu(mh.imagenes_parche(vec, d1))


def _hu_girado(config, alfa):
    """Como _hu, pero girando un ángulo alfa las posiciones de cada parche"""
    vec, d1 = _parche(config)
    giro = np.array([[np.cos(alfa), -np.sin(alfa)],
                     [np.sin(alfa),  np.cos(alfa)]])
    vec.desplazamientos = vec.desplazamientos @ giro.T
    return mh.momentos_hu(mh.imagenes_parche(vec, d1))


# ---------------------------------------------------------------------------------------
#   RESULTADOS CONOCIDOS
# ---------------------------------------------------------------------------------------
def test_una_gaussiana_sola():
    # sin vecinas solo se dibuja la partícula central: en una gaussiana n20 = n02 = 1 / (2 pi), y phi1 es su suma
    caja = np.array([50.0, 50.0])
    pos = np.array([[10.0, 10.0], [30.0, 30.0]])
    vec = v.radio_kdtree(pos, caja, 1.0)
    h = mh.momentos_hu(mh.imagenes_parche(vec, 0.4))
    assert np.allclose(h[:, 0], 1 / np.pi, rtol=1e-8)
    assert np.allclose(h[:, 1:], 0.0, atol=1e-20)


@pytest.mark.parametrize("red", [red_cuadrada(12), red_hexagonal(12, 12)])
def test_phi3_a_phi7_son_0_en_redes_perfectas(red):
    # por simetría los momentos de orden 3 se anulan (queda el redondeo de float64)
    h = _hu(red)
    assert np.allclose(h[:, 2:], 0.0, atol=1e-28)


def test_igual_que_skimage():
    medida = pytest.importorskip("skimage.measure")
    vec, d1 = _parche(agitar(red_cuadrada(10), 0.08))
    imagenes = mh.imagenes_parche(vec, d1)
    h = mh.momentos_hu(imagenes)
    for i in range(len(imagenes)):
        # skimage usa (fila, columna) y aquí se usa (x, y): por eso se traspone
        mu = medida.moments_central(imagenes[i].T)
        esperado = medida.moments_hu(medida.moments_normalized(mu))
        assert np.allclose(h[i], esperado, rtol=1e-6, atol=0)


# ---------------------------------------------------------------------------------------
#   INVARIANCIAS
# ---------------------------------------------------------------------------------------
def test_invariante_a_traslaciones():
    # mueve todas las partículas lo mismo y las vuelve a meter en la caja periódica
    c = agitar(red_cuadrada(12), 0.08)
    movida = envolver(c.posiciones + np.array([3.7, -1.2]), c.caja)
    assert np.allclose(_hu(c), _hu(Configuracion(movida, c.caja)), rtol=1e-6, atol=1e-18)


def test_invariante_a_la_escala():
    c = agitar(red_hexagonal(12, 12), 0.08)
    grande = Configuracion(1.7 * c.posiciones, 1.7 * c.caja)
    assert np.allclose(_hu(c), _hu(grande), rtol=1e-6, atol=1e-18)


def test_reflexion_solo_cambia_el_signo_de_phi7():
    vec, d1 = _parche(agitar(red_cuadrada(12), 0.08))
    antes = mh.momentos_hu(mh.imagenes_parche(vec, d1))
    vec.desplazamientos = vec.desplazamientos * np.array([-1.0, 1.0])
    despues = mh.momentos_hu(mh.imagenes_parche(vec, d1))
    assert np.allclose(despues[:, :6], antes[:, :6], rtol=1e-6, atol=1e-18)
    assert np.allclose(despues[:, 6], -antes[:, 6], rtol=1e-6, atol=1e-18)


@pytest.mark.parametrize("alfa", [0.4, 0.8, 1.3])
def test_rotacion_despues_del_logaritmo(carpeta_datos, alfa):
    # frame fijo: el último de H-p8-T0.1, la clase con más cambios de signo al girar
    ruta = next(carpeta_datos.rglob("movie-l1.40-H-p8-T0.1.nc"))
    c = leer_frames(ruta, frames=[-1])[0]
    h = _hu(c)
    h_girado = _hu_girado(c, alfa)
    antes = mh.log_con_signo(h)
    despues = mh.log_con_signo(h_girado)
    diferencia = np.abs(despues - antes)

    # phi1 a phi4, por partícula: el 99 % debe quedar dentro de la tolerancia.
    # Peor p99 medido (5 clases, giros 0.4, 0.8 y 1.3): 1e-4, 0.009, 0.019 y 0.072
    p99 = np.percentile(diferencia, 99, axis=0)
    assert np.all(p99[:4] <= [1e-3, 0.02, 0.03, 0.1])

    # phi5 a phi7: si una partícula cambia de signo el logaritmo salta, así que no se compara por partícula.
    # Peor porcentaje medido de cambios de signo: 1.14 %
    cambian = np.mean(np.sign(h) != np.sign(h_girado), axis=0)
    assert np.all(cambian[4:] <= 0.02)

    # peor diferencia medida en phi5 a phi7: 0.11 en la media y 0.012 en la desviación
    dif_media = np.abs(despues.mean(axis=0) - antes.mean(axis=0))
    dif_std = np.abs(despues.std(axis=0) - antes.std(axis=0))
    assert np.all(dif_media[4:] <= 0.2)
    assert np.all(dif_std[4:] <= 0.05)


# ---------------------------------------------------------------------------------------
#   LOGARITMO, PRECISIÓN Y RESUMEN
# ---------------------------------------------------------------------------------------
def test_log_con_signo():
    h = np.array([1e-3, -1e-3, 0.0])
    assert np.allclose(mh.log_con_signo(h), [3.0, -3.0, 0.0])


def test_float32_se_mantiene_y_da_casi_lo_mismo():
    # los cálculos siguen en float32 si los datos lo son (como en la GPU)
    vec, d1 = _parche(agitar(red_cuadrada(12), 0.08))
    h64 = mh.momentos_hu(mh.imagenes_parche(vec, d1))
    vec.desplazamientos = vec.desplazamientos.astype(np.float32)
    imagenes = mh.imagenes_parche(vec, d1)
    h32 = mh.momentos_hu(imagenes)
    assert imagenes.dtype == np.float32
    assert h32.dtype == np.float32
    assert mh.log_con_signo(h32).dtype == np.float32
    assert np.allclose(h32[:, 0], h64[:, 0], rtol=1e-5)


def test_vecinas_fuera_del_parche_da_error():
    c = red_cuadrada(12)
    vec = v.radio_kdtree(c.posiciones, c.caja, 4.0)     # d1 = 1: el parche solo llega a 2.5
    with pytest.raises(ValueError):
        mh.imagenes_parche(vec, 1.0)


def test_tolerancia_en_el_borde_del_parche():
    # el redondeo puede dar una distancia un poco mayor que R: no es un error. Más lejos sí
    vec, d1 = _parche(red_cuadrada(12))
    radio = mh.RADIO_PARCHE * d1
    vec.distancias[0, 0] = radio * (1 + 1e-6)
    mh.imagenes_parche(vec, d1)
    vec.distancias[0, 0] = radio * (1 + 1e-4)
    with pytest.raises(ValueError):
        mh.imagenes_parche(vec, d1)


def test_la_comprobacion_se_puede_desactivar():
    c = red_cuadrada(12)
    vec = v.radio_kdtree(c.posiciones, c.caja, 4.0)
    imagenes = mh.imagenes_parche(vec, 1.0, comprobar=False)
    assert imagenes.shape == (144, mh.PIXELES, mh.PIXELES)


def test_solo_usa_xp(monkeypatch):
    # sin np en el módulo ni en los valores por defecto: si una función no usa o no pasa xp, falla
    vec, d1 = _parche(agitar(red_cuadrada(10), 0.08))
    esperado = mh.resumir_hu(vec, d1)
    monkeypatch.setattr(mh, "np", None)
    for funcion in (mh.imagenes_parche, mh.momentos_hu, mh.log_con_signo, mh.resumir_valores, mh.valores_hu,
                    mh.resumir_hu):
        monkeypatch.setattr(funcion, "__defaults__", funcion.__defaults__[:-1] + (None,))     # xp es el último
    assert mh.resumir_hu(vec, d1, xp=np) == esperado
    assert mh.resumir_hu(vec, d1, lote=50, xp=np) == pytest.approx(esperado, rel=1e-12, abs=1e-12)


def test_parametros_opcionales():
    c = agitar(red_cuadrada(12), 0.08)
    d1 = v.distancia_primera_vecina(c.posiciones, c.caja)
    vec = v.radio_kdtree(c.posiciones, c.caja, 1.5 * d1)
    imagenes = mh.imagenes_parche(vec, d1, radio_parche=1.5, sigma=0.3, margen=2, pixeles=16)
    assert imagenes.shape == (144, 16, 16)

    # con los valores por defecto escritos a mano sale lo mismo
    vec, d1 = _parche(c)
    a_mano = mh.resumir_hu(vec, d1, radio_parche=2.5, sigma=0.35, margen=3, pixeles=32)
    assert a_mano == mh.resumir_hu(vec, d1)


def test_resumir_hu_tiene_14_columnas():
    vec, d1 = _parche(agitar(red_hexagonal(12, 12), 0.08))
    fila = mh.resumir_hu(vec, d1)
    assert len(fila) == 14
    assert "hu1_media" in fila
    assert "hu7_std" in fila
    for nombre in fila:
        assert np.isfinite(fila[nombre])


# ---------------------------------------------------------------------------------------
#   POR LOTES DE PARTÍCULAS
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("tipo", [np.float64, np.float32])
@pytest.mark.parametrize("lote", [1, 37, 144, 1000])        # 37 no divide a N = 144; 1000 es mayor que N
def test_por_lotes_da_lo_mismo(tipo, lote):
    vec, d1 = _parche(agitar(red_cuadrada(12), 0.08))
    vec.desplazamientos = vec.desplazamientos.astype(tipo)
    vec.distancias = vec.distancias.astype(tipo)
    imagenes = mh.imagenes_parche(vec, d1)
    esperados = mh.log_con_signo(mh.momentos_hu(imagenes))
    valores = mh.valores_hu(vec, d1, lote=lote)
    assert valores.dtype == tipo
    assert valores.shape == (144, mh.N_HU)
    # en float32 el producto de matrices de un lote de otro tamaño redondea distinto, y el logaritmo
    # de los φ casi nulos (φ5 a φ7) lo amplifica: con lote = 1 la diferencia llega a 2.5e-4 relativo
    tolerancia = 1e-12
    if tipo == np.float32:
        tolerancia = 1e-3
    np.testing.assert_allclose(valores, esperados, rtol=tolerancia, atol=tolerancia)


def test_resumir_hu_por_lotes_da_lo_mismo():
    vec, d1 = _parche(agitar(red_hexagonal(12, 12), 0.08))
    esperado = mh.resumir_hu(vec, d1)
    por_lotes = mh.resumir_hu(vec, d1, lote=25)
    for nombre in esperado:
        assert por_lotes[nombre] == pytest.approx(esperado[nombre], rel=1e-12, abs=1e-12)


def test_por_lotes_comprueba_el_radio():
    c = red_cuadrada(12)
    vec = v.radio_kdtree(c.posiciones, c.caja, 4.0)     # d1 = 1: el parche solo llega a 2.5
    with pytest.raises(ValueError):
        mh.valores_hu(vec, 1.0, lote=10)
    valores = mh.valores_hu(vec, 1.0, comprobar=False, lote=10)
    assert valores.shape == (144, mh.N_HU)


@pytest.mark.parametrize("lote", [0, -5])
def test_lote_no_valido(lote):
    vec, d1 = _parche(agitar(red_cuadrada(12), 0.08))
    with pytest.raises(ValueError):
        mh.valores_hu(vec, d1, lote=lote)


def test_filas_lote_son_vistas_de_las_filas_pedidas():
    vec, _ = _parche(agitar(red_cuadrada(12), 0.08))
    parte = mh.filas_lote(vec, 10, 25)
    assert parte.mascara.shape[0] == 15
    np.testing.assert_array_equal(parte.indices, vec.indices[10:25])
    np.testing.assert_array_equal(parte.desplazamientos, vec.desplazamientos[10:25])
    np.testing.assert_array_equal(parte.distancias, vec.distancias[10:25])
    np.testing.assert_array_equal(parte.mascara, vec.mascara[10:25])
    assert np.shares_memory(parte.desplazamientos, vec.desplazamientos)     # sin copiar los datos
