import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from estructuras2d import clasificacion as cl
from estructuras2d import comparacion as cmp
from estructuras2d import matriz as mt
from estructuras2d.lectura import CLASES

RUTA_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "matriz" / "comparar_cpu_gpu.py"


def _filas(X, series_por_clase=3, frames_por_serie=8):
    """Filas de una matriz sintética con la forma de matriz.csv: cada clase, un grupo de valores distinto"""
    nombres = mt.nombres_columnas()
    filas = []
    i = 0
    for etiqueta in CLASES.values():
        for s in range(series_por_clase):
            for frame in range(frames_por_serie):
                fila = {
                    "fichero": f"{etiqueta}-s{s}.nc",
                    "frame": frame,
                    "etiqueta": etiqueta,
                    "serie": f"{etiqueta}-s{s}",
                    "presion": float(s),
                    "temperatura": 0.1,
                    "n_particulas": 100,
                }
                for j in range(len(nombres)):
                    fila[nombres[j]] = float(X[i, j])
                filas.append(fila)
                i += 1
    return filas


def _X(semilla=0, series_por_clase=3, frames_por_serie=8):
    """Características sintéticas: cada clase alrededor de un centro distinto"""
    rng = np.random.default_rng(semilla)
    n_por_clase = series_por_clase * frames_por_serie
    centros = np.repeat(np.arange(len(CLASES)), n_por_clase).astype(float)
    ruido = rng.normal(0.0, 0.1, (len(centros), len(mt.nombres_columnas())))
    return centros[:, None] + ruido


def _guardar(ruta, filas):
    """Guarda una matriz sintética y la lee como DatosMatriz"""
    mt.guardar_csv(ruta, filas)
    return cl.leer_matriz(ruta)


# ---------------------------------------------------------------------------------------
#   DIFERENCIAS POR CARACTERÍSTICA
# ---------------------------------------------------------------------------------------
def test_diferencias_conocidas():
    X_cpu = np.full((4, 26), 2.0)
    X_gpu = X_cpu.copy()
    X_gpu[:, 0] += np.array([0.0, 1e-6, 2e-6, 4e-6])      # psi4_media
    filas = cmp.diferencias(X_cpu, X_gpu, "float64")
    assert len(filas) == 26
    assert filas[0]["caracteristica"] == "psi4_media"
    assert filas[0]["abs_max"] == pytest.approx(4e-6)
    assert filas[0]["abs_mediana"] == pytest.approx(1.5e-6)
    assert filas[0]["rel_max"] == pytest.approx(2e-6)
    assert filas[0]["fuera_de_tolerancia"] == 3                # con float64 (1e-9) solo el primero está dentro
    assert filas[1]["abs_max"] == 0
    assert filas[1]["fuera_de_tolerancia"] == 0


@pytest.mark.parametrize("tipo", ["float64", "float32"])
def test_fuera_de_tolerancia_en_el_borde(tipo):
    # por debajo de atol + rtol * |cpu| está dentro; por encima, fuera (en psi y en Hu)
    X_cpu = np.full((2, 26), 3.0)
    X_gpu = X_cpu.copy()
    nombres = mt.nombres_columnas()
    for j in range(len(nombres)):
        rtol, atol = cmp.tolerancia(nombres[j], tipo)
        limite = atol + rtol * 3.0
        X_gpu[0, j] += 0.5 * limite
        X_gpu[1, j] -= 2.0 * limite
    filas = cmp.diferencias(X_cpu, X_gpu, tipo)
    for fila in filas:
        assert fila["fuera_de_tolerancia"] == 1


def test_tolerancias_de_psi_y_de_hu():
    assert cmp.tolerancia("psi6_global", "float32") == cmp.TOLERANCIAS["float32"]["psi"]
    assert cmp.tolerancia("hu7_std", "float32") == cmp.TOLERANCIAS["float32"]["hu"]


def test_diferencia_relativa_con_cero():
    cpu = np.array([0.0, 0.0, 2.0])
    gpu = np.array([0.0, 1e-9, 3.0])
    relativa = cmp.diferencia_relativa(cpu, gpu)
    assert relativa[0] == 0
    assert np.isinf(relativa[1])
    assert relativa[2] == pytest.approx(0.5)


# ---------------------------------------------------------------------------------------
#   EMPAREJAR LAS FILAS
# ---------------------------------------------------------------------------------------
def test_alinear_filas_desordenadas(tmp_path):
    X = _X()
    filas = _filas(X)
    cpu = _guardar(tmp_path / "cpu.csv", filas)
    desordenadas = []
    for i in np.random.default_rng(1).permutation(len(filas)):
        desordenadas.append(filas[i])
    gpu = _guardar(tmp_path / "gpu.csv", desordenadas)
    orden = cmp.alinear(cpu, gpu)
    np.testing.assert_array_equal(gpu.X[orden], cpu.X)


def test_alinear_error_si_faltan_frames(tmp_path):
    filas = _filas(_X())
    cpu = _guardar(tmp_path / "cpu.csv", filas)
    gpu = _guardar(tmp_path / "gpu.csv", filas[:-1])
    with pytest.raises(ValueError):
        cmp.alinear(cpu, gpu)


def test_alinear_error_si_no_coincide_la_informacion(tmp_path):
    filas = _filas(_X())
    cpu = _guardar(tmp_path / "cpu.csv", filas)
    cambiadas = _filas(_X())
    cambiadas[0]["serie"] = "otra"
    gpu = _guardar(tmp_path / "gpu.csv", cambiadas)
    with pytest.raises(ValueError):
        cmp.alinear(cpu, gpu)


# ---------------------------------------------------------------------------------------
#   PREDICCIONES Y CLASIFICACIÓN
# ---------------------------------------------------------------------------------------
def test_comparar_predicciones():
    etiquetas = np.array(["SQ", "SQ", "HEX", "HEX"])
    cpu = np.array(["SQ", "SQ", "HEX", "HEX"])
    gpu = np.array(["SQ", "HEX", "HEX", "HEX"])
    comparacion = cmp.comparar_predicciones(etiquetas, cpu, gpu)
    assert comparacion["exactitud_balanceada_cpu"] == pytest.approx(1.0)
    assert comparacion["exactitud_balanceada_gpu"] == pytest.approx(0.75)
    assert comparacion["diferencia"] == pytest.approx(-0.25)
    assert comparacion["predicciones_distintas"] == 1
    np.testing.assert_array_equal(comparacion["filas_distintas"], [1])


def _guardar_predicciones(ruta, datos, predichas_por_combinacion):
    """Escribe predicciones con el formato de clasificacion_predicciones.csv"""
    filas = []
    for (nombre, conjunto), predichas in predichas_por_combinacion.items():
        for i in range(len(predichas)):
            filas.append({"clasificador": nombre, "conjunto": conjunto, "fichero": datos.ficheros[i],
                          "frame": datos.frames[i], "serie": datos.series[i], "presion": datos.presiones[i],
                          "temperatura": datos.temperaturas[i], "etiqueta": datos.etiquetas[i],
                          "predicha": predichas[i]})
    mt.guardar_csv(ruta, filas)


def test_leer_y_ordenar_predicciones(tmp_path):
    datos = _guardar(tmp_path / "cpu.csv", _filas(_X()))
    predichas = datos.etiquetas.copy()
    predichas[5] = "HEX"
    _guardar_predicciones(tmp_path / "pred.csv", datos, {("knn", "psi"): predichas})
    leidas = cmp.leer_predicciones(tmp_path / "pred.csv")
    assert list(leidas) == [("knn", "psi")]
    np.testing.assert_array_equal(cmp.ordenar_predicciones(leidas[("knn", "psi")], datos), predichas)


def test_clasificar_y_comparar_con_knn(tmp_path):
    # con la misma matriz salvo redondeo, la clasificación da lo mismo
    datos = _guardar(tmp_path / "cpu.csv", _filas(_X()))
    predicciones = {}
    for conjunto in cl.CONJUNTOS:
        X = datos.X[:, cl.columnas_conjunto(conjunto)]
        predicciones[("knn", conjunto)], _ = cl.evaluar(X, datos.etiquetas, datos.series, "knn", procesos=1)
    _guardar_predicciones(tmp_path / "pred.csv", datos, predicciones)

    X_gpu = datos.X * (1 + 1e-12)
    resumen, cambios = cmp.clasificar_y_comparar(datos, X_gpu, cmp.leer_predicciones(tmp_path / "pred.csv"),
                                                 "float64", ["knn"], procesos=1)
    assert len(resumen) == len(cl.CONJUNTOS)
    for fila in resumen:
        assert fila["predicciones_distintas"] == 0
        assert fila["exactitud_balanceada_gpu"] == fila["exactitud_balanceada_cpu"]
    assert cambios == []


# ---------------------------------------------------------------------------------------
#   EL SCRIPT DE PRINCIPIO A FIN (con knn, sin GPU)
# ---------------------------------------------------------------------------------------
def test_script_con_matrices_sinteticas(tmp_path):
    X = _X()
    cpu = _guardar(tmp_path / "matriz.csv", _filas(X))
    carpeta_gpu = tmp_path / "gpu"
    carpeta_gpu.mkdir()
    mt.guardar_csv(carpeta_gpu / "gpu_matriz_float64.csv", _filas(X * (1 + 1e-13)))
    mt.guardar_csv(carpeta_gpu / "gpu_matriz_float32.csv", _filas(X.astype(np.float32).astype(float)))
    predicciones = {}
    for conjunto in cl.CONJUNTOS:
        Xc = cpu.X[:, cl.columnas_conjunto(conjunto)]
        predicciones[("knn", conjunto)], _ = cl.evaluar(Xc, cpu.etiquetas, cpu.series, "knn", procesos=1)
    _guardar_predicciones(tmp_path / "pred.csv", cpu, predicciones)

    salida = tmp_path / "analisis"
    orden = [sys.executable, str(RUTA_SCRIPT), "--clasificadores", "knn", "--matriz-cpu", str(tmp_path / "matriz.csv"),
             "--carpeta-gpu", str(carpeta_gpu), "--predicciones-cpu", str(tmp_path / "pred.csv"),
             "--salida", str(salida)]
    entorno = {"SLURM_CPUS_PER_TASK": "1", "PATH": "/usr/bin:/bin"}     # un solo proceso en la clasificación
    resultado = subprocess.run(orden, capture_output=True, text=True, env=entorno)
    assert resultado.returncode == 0, resultado.stderr
    for nombre in ("comparar_cpu_gpu.txt", "comparar_cpu_gpu_diferencias.csv", "comparar_cpu_gpu_clasificacion.csv",
                   "comparar_cpu_gpu_predicciones_distintas.csv", "comparar_cpu_gpu.png"):
        assert (salida / nombre).exists()
    texto = (salida / "comparar_cpu_gpu.txt").read_text(encoding="utf-8")
    assert "GPU float64 frente a CPU (120 frames): 0 de 26" in texto
    assert "GPU float32 frente a CPU (120 frames): 0 de 26" in texto
