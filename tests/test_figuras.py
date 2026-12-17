import importlib.util
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from estructuras2d import ampliada as am
from estructuras2d import clasificacion as cl
from estructuras2d import escalabilidad as es
from estructuras2d import figuras
from estructuras2d import matriz as mt
from estructuras2d import prediccion as pr

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _script(ruta):
    """Carga un script de scripts/ como módulo"""
    especificacion = importlib.util.spec_from_file_location(Path(ruta).stem, SCRIPTS / ruta)
    modulo = importlib.util.module_from_spec(especificacion)
    especificacion.loader.exec_module(modulo)
    return modulo


def _ficheros(carpeta):
    """Nombres de los ficheros de una carpeta, ordenados"""
    nombres = []
    for ruta in carpeta.iterdir():
        nombres.append(ruta.name)
    return sorted(nombres)


def _marcas(eje):
    """Textos de las marcas de un eje ya dibujado"""
    textos = []
    for etiqueta in eje.get_ticklabels():
        textos.append(etiqueta.get_text())
    return textos


# ---------------------------------------------------------------------------------------
#   FORMATO
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("numero, formato, esperado", [
    (1.3, "g", "1,3"),
    (0.25, "g", "0,25"),
    (2, "g", "2"),
    (0.97, ".3f", "0,970"),
    (2.71e-4, ".2e", "2,71e-04"),
    (np.float64(0.1), "g", "0,1"),
])
def test_con_coma(numero, formato, esperado):
    assert figuras.con_coma(numero, formato) == esperado


def test_coma_en_ejes_compartidos_y_barra_de_color(tmp_path):
    figura, ejes = plt.subplots(2, 1, sharex=True)
    for eje in ejes:
        eje.plot([0.0, 1.0], [-0.5, 0.5])
    ejes[0].set_yticks([-0.5, 0, 0.5])
    imagen = ejes[0].imshow(np.array([[0.0, 1.0]]), aspect="auto", extent=(0, 1, -0.5, 0.5))
    barra = figura.colorbar(imagen, ax=ejes)
    figuras.guardar_figura(figura, tmp_path / "f.png")
    assert "0,2" in _marcas(ejes[1].xaxis)
    assert _marcas(ejes[0].yaxis) == ["−0,5", "0,0", "0,5"]
    assert "0,2" in _marcas(barra.ax.yaxis)
    assert figuras.numeros_con_punto(figura) == []


def test_coma_en_el_desplazamiento_del_eje():
    figura, eje = plt.subplots()
    eje.plot([0, 1], [12345.6701, 12345.6702])
    figuras.ejes_con_coma(figura)
    figura.canvas.draw()
    desplazamiento = eje.yaxis.get_offset_text().get_text()
    plt.close(figura)
    assert "," in desplazamiento
    assert "." not in desplazamiento


def test_no_toca_los_ejes_logaritmicos_ni_las_etiquetas_a_mano():
    figura, eje = plt.subplots()
    eje.plot([1, 2], [1e-3, 1e3])
    eje.set_yscale("log")
    eje.set_xticks([1, 2], ["psi4", "psi6"])
    antes = (eje.xaxis.get_major_formatter(), eje.yaxis.get_major_formatter())
    figuras.ejes_con_coma(figura)
    assert eje.xaxis.get_major_formatter() is antes[0]
    assert eje.yaxis.get_major_formatter() is antes[1]
    plt.close(figura)


def test_guardar_a_300_dpi_y_cerrar(tmp_path):
    figura = plt.figure(figsize=(2, 1))
    figuras.guardar_figura(figura, tmp_path / "f.png")
    assert plt.imread(tmp_path / "f.png").shape[:2] == (300, 600)
    assert not plt.fignum_exists(figura.number)


def test_aviso_si_queda_un_punto(tmp_path, capsys):
    figura, eje = plt.subplots()
    eje.set_title("rc = 1.3 d1")
    eje.set_xlabel("Tabla: comparar_tiempos.txt.")      # no es un número
    figuras.guardar_figura(figura, tmp_path / "f.png")
    assert figuras.numeros_con_punto(figura) == ["rc = 1.3 d1"]
    assert "1.3 d1" in capsys.readouterr().out


def test_no_se_escribe_en_resultados_ladon(tmp_path):
    prohibida = tmp_path / "resultados" / "ladon" / "tiempos"
    prohibida.mkdir(parents=True)
    with pytest.raises(ValueError):
        figuras.comprobar_salida(prohibida)
    with pytest.raises(ValueError):
        figuras.guardar_figura(plt.figure(), prohibida / "f.png")
    plt.close("all")
    assert _ficheros(prohibida) == []
    figuras.comprobar_salida(tmp_path / "resultados" / "figuras_ladon")


def test_todos_los_scripts_guardan_con_guardar_figura():
    con_figuras = 0
    for ruta in SCRIPTS.rglob("*.py"):
        codigo = ruta.read_text(encoding="utf-8")
        assert "savefig" not in codigo, ruta
        if "import matplotlib" in codigo:
            assert "guardar_figura" in codigo, ruta
            con_figuras += 1
    assert con_figuras > 0


# ---------------------------------------------------------------------------------------
#   DIBUJAR SIN RECALCULAR (--solo-figuras): lo leído de los CSV es lo que se guardó
# ---------------------------------------------------------------------------------------
def test_leer_confusiones_de_clasificar(tmp_path):
    script = _script("clasificacion/clasificar.py")
    n = len(cl.ETIQUETAS)
    confusiones = {("knn", "psi"): np.arange(n * n).reshape(n, n), ("svm", "hu"): np.eye(n, dtype=int)}
    filas = []
    for (nombre, conjunto), confusion in confusiones.items():
        filas += script.anotar(script.filas_confusion(confusion), nombre, conjunto)
    mt.guardar_csv(tmp_path / "c.csv", filas)
    leidas = script.leer_confusiones(tmp_path / "c.csv")
    assert list(leidas) == list(confusiones)
    for clave in confusiones:
        np.testing.assert_array_equal(leidas[clave], confusiones[clave])


def test_leer_veces_de_seleccionar(tmp_path):
    script = _script("clasificacion/seleccionar.py")
    nombres = am.nombres_ampliados()
    frecuencias = [{"clasificador": "knn", "selector": "filtro", "columna": nombres[5], "veces": 2},
                   {"clasificador": "knn", "selector": "filtro", "columna": nombres[0], "veces": 1}]
    mt.guardar_csv(tmp_path / "f.csv", frecuencias)
    mt.guardar_csv(tmp_path / "c.csv", [{"serie": "H-p8"}, {"serie": "SQ-p6"}, {"serie": "H-p8"}])
    veces, n_particiones = script.leer_veces(tmp_path / "f.csv", tmp_path / "c.csv", nombres)
    esperadas = np.zeros(len(nombres), dtype=int)
    esperadas[5] = 2
    esperadas[0] = 1
    assert n_particiones == 2
    np.testing.assert_array_equal(veces[("knn", "filtro")], esperadas)


@pytest.mark.parametrize("con_clasificacion", [True, False])
def test_leer_resumen_de_sensibilidad(tmp_path, con_clasificacion):
    script = _script("validacion/sensibilidad_hu.py")
    filas = []
    for radio, pixeles in script.combinaciones():
        fila = {"radio_parche_d1": radio, "pixeles": pixeles, "sigma_en_pixeles": pixeles / 7,
                "cambio_mediano_peor": radio / 3, "error_giro_peor_porcentaje": 0.1 * radio}
        if con_clasificacion:
            for nombre in cl.CLASIFICADORES:
                fila[f"{nombre}_exactitud_balanceada"] = 1 - radio / 100
        filas.append(fila)
    mt.guardar_csv(tmp_path / "s.csv", filas)
    assert script.leer_resumen(tmp_path / "s.csv") == (filas, con_clasificacion)


def test_leer_guardado_de_predecir(tmp_path):
    script = _script("clasificacion/predecir.py")
    confusion = np.arange(len(pr.TODAS) * len(cl.ETIQUETAS)).reshape(len(pr.TODAS), len(cl.ETIQUETAS))
    temperatura = {"clasificador": "knn", "conjunto": "psi", "serie": "SQ-p8", "temperatura": 0.275,
                   "etiqueta": "FLUIDO", "predicha": "SQ", "n_predicha": 7, "n_frames": 10}
    for clase in cl.ETIQUETAS:
        temperatura[f"prob_{clase}"] = 1 / 3
    mt.guardar_csv(tmp_path / "prediccion_confusion.csv",
                   script.anotar(script.filas_confusion(confusion), "knn", "psi"))
    mt.guardar_csv(tmp_path / "prediccion_resumen.csv",
                   script.anotar([{"exactitud": 0.934375}], "knn", "psi"))
    mt.guardar_csv(tmp_path / "prediccion_temperaturas.csv", [temperatura])
    confusiones, resumenes, temperaturas = script.leer_guardado(tmp_path)
    np.testing.assert_array_equal(confusiones[("knn", "psi")], confusion)
    assert resumenes[0]["exactitud"] == 0.934375
    assert temperaturas == [temperatura]


def test_solo_figuras_de_escalabilidad(tmp_path):
    # con --salida y --solo-figuras no se escribe nada en la carpeta de las medidas, y en la otra solo los .png
    medidas = tmp_path / "medidas"
    medidas.mkdir()
    for base in ("escalabilidad_SIGMA_cpu_hilos_1", "gpu_escalabilidad_SIGMA_float64"):
        filas = []
        caracteristicas = {}
        for m in (1, 2):
            filas.append({"m": m, "n_particulas": 100 * m * m, "repeticion": 0, "t_d1": 1e-3 * m,
                          "memoria_max_mb": 1.0})
            caracteristicas[m] = dict.fromkeys(mt.nombres_columnas(), 1.0)
        es.guardar_medidas(medidas, base, filas, caracteristicas, 100, "float64")
    antes = _ficheros(medidas)
    orden = [sys.executable, str(SCRIPTS / "tiempos" / "comparar_escalabilidad.py"), "--carpeta", str(medidas),
             "--salida", str(tmp_path / "salida"), "--solo-figuras"]
    subprocess.run(orden, capture_output=True, text=True, check=True)
    assert _ficheros(medidas) == antes
    assert _ficheros(tmp_path / "salida") == ["escalabilidad_SIGMA.png", "escalabilidad_SIGMA_comprobacion.png",
                                              "escalabilidad_SIGMA_etapas.png"]


def test_solo_figuras_de_cpu_gpu_no_clasifica(tmp_path):
    filas = []
    for i in range(3):
        fila = dict.fromkeys(mt.COLUMNAS_INFO, 0)
        fila.update({"fichero": "a.nc", "frame": i})
        for nombre in mt.nombres_columnas():
            fila[nombre] = 0.1 * i
        filas.append(fila)
    mt.guardar_csv(tmp_path / "matriz.csv", filas)
    mt.guardar_csv(tmp_path / "gpu_matriz_float64.csv", filas)
    # las predicciones de CPU no existen: si intentara clasificar, fallaría
    orden = [sys.executable, str(SCRIPTS / "matriz" / "comparar_cpu_gpu.py"), "--matriz-cpu",
             str(tmp_path / "matriz.csv"), "--carpeta-gpu", str(tmp_path), "--predicciones-cpu",
             str(tmp_path / "no.csv"), "--salida", str(tmp_path / "salida"), "--solo-figuras"]
    resultado = subprocess.run(orden, capture_output=True, text=True, check=True)
    assert "Clasificando" not in resultado.stdout
    assert _ficheros(tmp_path / "salida") == ["comparar_cpu_gpu.png"]
