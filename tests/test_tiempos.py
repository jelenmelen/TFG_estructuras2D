import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from estructuras2d import matriz as mt
from estructuras2d import tiempos as tp

RAIZ = Path(__file__).resolve().parents[1]
SCRIPT_TIEMPOS = RAIZ / "scripts" / "tiempos" / "comparar_tiempos.py"
SCRIPT_COMPROBAR = RAIZ / "scripts" / "tiempos" / "comprobar_matriz_hilos.py"

ETAPAS_CPU = ("t_arbol", "t_d1", "t_psi")
ETAPAS_GPU = ("t_copia", "t_d1", "t_psi")


def _guardar(ruta, etapas, valores):
    """Tabla de tiempos sintética, con el formato de matriz_tiempos.csv: valores (n_frames, n_etapas) en s"""
    filas = []
    for i in range(len(valores)):
        fila = {"fichero": f"f{i // 2}.nc", "frame": i % 2}
        for j in range(len(etapas)):
            fila[etapas[j]] = float(valores[i, j])
        filas.append(fila)
    mt.guardar_csv(ruta, filas)
    return ruta


def _matriz(ruta, X):
    """Matriz sintética con la forma de matriz.csv (un frame por fila)"""
    nombres = mt.nombres_columnas()
    filas = []
    for i in range(len(X)):
        fila = {"fichero": f"f{i}.nc", "frame": 0, "etiqueta": "H", "serie": "H-p8", "presion": 8.0,
                "temperatura": 0.1, "n_particulas": 100}
        for j in range(len(nombres)):
            fila[nombres[j]] = float(X[i, j])
        filas.append(fila)
    mt.guardar_csv(ruta, filas)
    return ruta


# ---------------------------------------------------------------------------------------
#   LECTURA Y RESUMEN
# ---------------------------------------------------------------------------------------
def test_leer_tiempos(tmp_path):
    valores = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    claves, tiempos = tp.leer_tiempos(_guardar(tmp_path / "t.csv", ETAPAS_CPU, valores))
    assert claves == ["f0.nc|0", "f0.nc|1"]
    assert list(tiempos) == list(ETAPAS_CPU)
    np.testing.assert_array_equal(tiempos["t_d1"], [0.2, 0.5])


def test_media_mediana_y_total():
    tiempos = {"t_d1": np.array([0.001, 0.002, 0.009]), "t_psi": np.array([0.010, 0.010, 0.040])}
    resumen = tp.resumir_tiempos(tiempos)
    assert list(resumen) == ["t_d1", "t_psi", tp.TOTAL]
    assert resumen["t_d1"]["media_ms"] == pytest.approx(4.0)
    assert resumen["t_d1"]["mediana_ms"] == pytest.approx(2.0)
    assert resumen["t_d1"]["total_s"] == pytest.approx(0.012)
    # el total es la suma de las etapas de cada frame: 11, 12 y 49 ms
    assert resumen[tp.TOTAL]["media_ms"] == pytest.approx(24.0)
    assert resumen[tp.TOTAL]["mediana_ms"] == pytest.approx(12.0)
    assert resumen[tp.TOTAL]["total_s"] == pytest.approx(0.072)


def test_aceleracion_conocida():
    rng = np.random.default_rng(0)
    gpu = rng.uniform(0.001, 0.01, (6, 3))
    cpu = 10 * gpu
    resumen_cpu = tp.resumir_tiempos(dict(zip(ETAPAS_CPU, cpu.T)))
    resumen_gpu = tp.resumir_tiempos(dict(zip(ETAPAS_GPU, gpu.T)))
    acelera = tp.aceleraciones(resumen_cpu, resumen_gpu)
    # t_arbol y t_copia solo están en una: sin aceleración propia, pero entran en el total
    assert list(acelera) == ["t_d1", "t_psi", tp.TOTAL]
    for etapa in acelera:
        assert acelera[etapa] == pytest.approx(10.0)


def test_gpu_que_no_tarda_nada():
    resumen_cpu = tp.resumir_tiempos({"t_psi": np.array([1.0])})
    resumen_gpu = tp.resumir_tiempos({"t_psi": np.array([0.0])})
    assert tp.aceleraciones(resumen_cpu, resumen_gpu)["t_psi"] == np.inf


def test_etapas_de_todas_las_configuraciones():
    resumenes = {
        "CPU": tp.resumir_tiempos(dict(zip(ETAPAS_CPU, np.ones((3, 2))))),
        "GPU": tp.resumir_tiempos(dict(zip(ETAPAS_GPU, np.ones((3, 2))))),
    }
    assert tp.etapas(resumenes) == ["t_arbol", "t_copia", "t_d1", "t_psi", tp.TOTAL]


# ---------------------------------------------------------------------------------------
#   ALINEAR
# ---------------------------------------------------------------------------------------
def test_alinear_reordena_los_frames():
    claves = ["a|0", "a|1", "b|0"]
    configuraciones = {
        "CPU": (claves, {"t_psi": np.array([1.0, 2.0, 3.0])}),
        "GPU": (["b|0", "a|0", "a|1"], {"t_psi": np.array([0.3, 0.1, 0.2])}),
    }
    alineadas = tp.alinear_tiempos(configuraciones)
    np.testing.assert_array_equal(alineadas["GPU"]["t_psi"], [0.1, 0.2, 0.3])
    np.testing.assert_array_equal(alineadas["CPU"]["t_psi"], [1.0, 2.0, 3.0])


@pytest.mark.parametrize("claves_gpu", [["a|0", "a|1"], ["a|0", "a|1", "c|0"], ["a|0", "a|1", "b|0", "b|1"]])
def test_frames_distintos_da_error(claves_gpu):
    configuraciones = {
        "CPU": (["a|0", "a|1", "b|0"], {"t_psi": np.ones(3)}),
        "GPU": (claves_gpu, {"t_psi": np.ones(len(claves_gpu))}),
    }
    with pytest.raises(ValueError):
        tp.alinear_tiempos(configuraciones)


def test_frames_repetidos_da_error():
    configuraciones = {"CPU": (["a|0", "a|0"], {"t_psi": np.ones(2)})}
    with pytest.raises(ValueError):
        tp.alinear_tiempos(configuraciones)


# ---------------------------------------------------------------------------------------
#   TEXTO Y SCRIPTS
# ---------------------------------------------------------------------------------------
def test_el_texto_tiene_todas_las_configuraciones():
    resumenes = {
        "CPU 1 núcleo": tp.resumir_tiempos(dict(zip(ETAPAS_CPU, np.full((3, 2), 0.1)))),
        "GPU float64": tp.resumir_tiempos(dict(zip(ETAPAS_GPU, np.full((3, 2), 0.01)))),
    }
    acelera = {("GPU float64", "CPU 1 núcleo"): tp.aceleraciones(resumenes["CPU 1 núcleo"], resumenes["GPU float64"])}
    texto = tp.texto_tabla(resumenes, acelera)
    assert "CPU 1 núcleo" in texto and "GPU float64" in texto
    assert "t_arbol" in texto and "t_copia" in texto
    assert "10.00" in texto


def test_script_de_tiempos(tmp_path):
    # tres configuraciones (falta la CPU de 16 núcleos: se salta con un aviso)
    rng = np.random.default_rng(1)
    gpu = rng.uniform(0.001, 0.01, (6, 3))
    rutas = {
        "--cpu-1": _guardar(tmp_path / "cpu1.csv", ETAPAS_CPU, 20 * gpu),
        "--cpu-16": tmp_path / "no_existe.csv",
        "--gpu-float64": _guardar(tmp_path / "g64.csv", ETAPAS_GPU, gpu),
        "--gpu-float32": _guardar(tmp_path / "g32.csv", ETAPAS_GPU, gpu / 2),
    }
    orden = [sys.executable, str(SCRIPT_TIEMPOS), "--salida", str(tmp_path / "salida")]
    for opcion in rutas:
        orden += [opcion, str(rutas[opcion])]
    resultado = subprocess.run(orden, capture_output=True, text=True, check=True)
    assert "Aviso" in resultado.stdout

    salida = tmp_path / "salida"
    for nombre in ("comparar_tiempos.txt", "comparar_tiempos.csv", "comparar_tiempos_aceleracion.csv",
                   "comparar_tiempos.png"):
        assert (salida / nombre).exists()
    texto = (salida / "comparar_tiempos.txt").read_text(encoding="utf-8")
    assert "20.00" in texto and "40.00" in texto


def test_script_de_tiempos_sin_gpu_da_error(tmp_path):
    cpu = _guardar(tmp_path / "cpu1.csv", ETAPAS_CPU, np.ones((2, 3)))
    orden = [sys.executable, str(SCRIPT_TIEMPOS), "--salida", str(tmp_path), "--cpu-1", str(cpu),
             "--gpu-float64", str(tmp_path / "no.csv"), "--gpu-float32", str(tmp_path / "no.csv")]
    resultado = subprocess.run(orden, capture_output=True, text=True)
    assert resultado.returncode != 0


def test_comprobar_matriz_con_tolerancia(tmp_path):
    X = np.random.default_rng(2).uniform(0.5, 1.0, (4, 26))
    referencia = _matriz(tmp_path / "referencia.csv", X)
    (tmp_path / "hilos").mkdir()
    otra = X.copy()
    otra[1, 3] *= 1 + 1e-13           # el último decimal: dentro de tolerancia
    matriz = _matriz(tmp_path / "hilos" / "matriz.csv", otra)
    orden = [sys.executable, str(SCRIPT_COMPROBAR), "--matriz", str(matriz), "--referencia", str(referencia)]
    subprocess.run(orden, capture_output=True, text=True, check=True)
    texto = (tmp_path / "hilos" / "comprobar_matriz.txt").read_text(encoding="utf-8")
    assert "idénticas: no" in texto
    assert "valores fuera de tolerancia: 0" in texto
    assert mt.nombres_columnas()[3] in texto

    otra[2, 20] += 1e-6               # fuera de tolerancia
    _matriz(matriz, otra)
    subprocess.run(orden, capture_output=True, text=True, check=True)
    texto = (tmp_path / "hilos" / "comprobar_matriz.txt").read_text(encoding="utf-8")
    assert "valores fuera de tolerancia: 1" in texto


def test_comprobar_matriz_sin_referencia(tmp_path):
    matriz = _matriz(tmp_path / "matriz.csv", np.ones((2, 26)))
    orden = [sys.executable, str(SCRIPT_COMPROBAR), "--matriz", str(matriz), "--referencia", str(tmp_path / "no.csv")]
    resultado = subprocess.run(orden, capture_output=True, text=True, check=True)
    assert "No se compara" in resultado.stdout


def test_aceleracion_con_las_medianas():
    # con otro número de repeticiones el total no sirve, la mediana sí
    resumen_cpu = tp.resumir_tiempos({"t_psi": np.array([1.0, 1.0, 1.0])})
    resumen_gpu = tp.resumir_tiempos({"t_psi": np.array([0.1])})
    assert tp.aceleraciones(resumen_cpu, resumen_gpu)["t_psi"] == pytest.approx(30.0)
    assert tp.aceleraciones(resumen_cpu, resumen_gpu, "mediana_ms")["t_psi"] == pytest.approx(10.0)
