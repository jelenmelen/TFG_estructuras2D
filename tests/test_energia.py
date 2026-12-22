import csv
import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from estructuras2d import matriz as mt

RUTA_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "tiempos" / "energia.py"
especificacion = importlib.util.spec_from_file_location("energia", RUTA_SCRIPT)
en = importlib.util.module_from_spec(especificacion)
especificacion.loader.exec_module(en)

T0 = 1_790_000_000.0        # segundos Unix de la primera muestra


def _hora(segundos):
    """Hora local (+0100) con el formato de nvidia-smi"""
    fecha = datetime.fromtimestamp(segundos, timezone(timedelta(hours=1)))
    return fecha.strftime("%Y/%m/%d %H:%M:%S.") + f"{fecha.microsecond // 1000:03d}"


def _matriz(carpeta, nombre, n_frames, calculo, lectura):
    """Tiempos y parámetros sintéticos de una matriz. nombre: con {} en lugar de tiempos o parametros"""
    carpeta.mkdir(parents=True, exist_ok=True)
    filas = []
    for i in range(n_frames):
        filas.append({"fichero": "a.nc", "frame": i, "t_psi": calculo / n_frames})
    mt.guardar_csv(carpeta / (nombre.format("tiempos") + ".csv"), filas)
    parametros = {"t_lectura_total_s": lectura}
    (carpeta / (nombre.format("parametros") + ".json")).write_text(json.dumps(parametros), encoding="utf-8")


def _medidas(carpeta):
    """Medida sintética: 50 W en reposo (0 a 10 s) y 150 W desde 12 s, con dos cálculos del conjunto original"""
    energia = carpeta / "energia"
    energia.mkdir()
    lineas = []
    for i in range(400):
        segundos = i / 10
        vatios = 50.0 if segundos <= 10 else 150.0
        lineas.append(f"{_hora(T0 + segundos)}, {vatios:.2f}")
    lineas.append("2026/12")        # nvidia-smi parado a mitad de una línea
    (energia / "gpu_potencia.csv").write_text("\n".join(lineas), encoding="utf-8")
    marcas = []
    for conjunto, tipo, repeticion, inicio, fin in (("reposo", "", 0, 1, 9), ("original", "float64", 1, 12, 20),
                                                    ("original", "float64", 2, 22, 34)):
        marcas.append({"conjunto": conjunto, "tipo": tipo, "repeticion": repeticion, "inicio": T0 + inicio,
                       "fin": T0 + fin, "desfase": "+0100"})
    mt.guardar_csv(energia / "marcas.csv", marcas)
    for repeticion in (1, 2):
        _matriz(energia / "original" / f"rep_{repeticion}", "gpu_matriz_{}_float64", 5, 4.0, 1.0)
    _matriz(carpeta / "cpu_hilos_1", "matriz_{}", 5, 90.0, 10.0)
    return energia


def _sacct(ruta, filas):
    """Fichero de sacct con la cabecera de sacct_cpu_energia.txt. filas: (JobName, Elapsed, TotalCPU, AllocCPUS)"""
    lineas = ["JobID JobName Elapsed TotalCPU AllocCPUS NodeList"]
    for i in range(len(filas)):
        nombre, elapsed, total_cpu, asignados = filas[i]
        lineas.append(f"{100 + i} {nombre} {elapsed} {total_cpu} {asignados} nodo1")
    ruta.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return ruta


# ---------------------------------------------------------------------------------------
#   INTEGRAL POR TRAPECIOS
# ---------------------------------------------------------------------------------------
def test_potencia_constante():
    t = np.arange(0, 10.05, 0.1)
    assert en.integrar(t, np.full(len(t), 180.0), 2.0, 7.0) == pytest.approx(900)


def test_rampa_con_los_bordes_entre_muestras():
    # P = 20 t: la integral entre a y b es 10 (b² - a²), también si a y b no caen en una muestra
    t = np.arange(0, 5.5, 0.5)
    assert en.integrar(t, 20 * t, 1.2, 3.7) == pytest.approx(10 * (3.7**2 - 1.2**2))


def test_ventana_sin_ninguna_muestra_dentro():
    assert en.integrar(np.array([0.0, 1.0]), np.array([100.0, 100.0]), 0.2, 0.4) == pytest.approx(20)


@pytest.mark.parametrize("inicio, fin", [(-1, 5), (5, 11), (5, 5), (6, 5)])
def test_ventana_no_valida(inicio, fin):
    t = np.arange(0, 11.0)
    with pytest.raises(ValueError):
        en.integrar(t, np.ones(len(t)), inicio, fin)


def test_aviso_si_hay_huecos(capsys):
    en.integrar(np.array([0.0, 0.1, 5.0]), np.ones(3), 0.0, 5.0)
    assert "huecos" in capsys.readouterr().out


# ---------------------------------------------------------------------------------------
#   CONVERSIONES Y LECTURA
# ---------------------------------------------------------------------------------------
def test_segundos_unix():
    esperado = datetime(2026, 12, 20, 12, 27, 58, 123000, tzinfo=timezone.utc).timestamp()
    assert en.segundos_unix("2026/12/20 13:27:58.123", "+0100") == pytest.approx(esperado, abs=1e-6)


def test_por_configuracion_y_potencia_de_la_cpu():
    assert en.por_configuracion(7200.0, 2) == pytest.approx((3600, 1000))
    assert en.potencia_cpu(1) == pytest.approx(7.8125)
    assert en.potencia_cpu(16) == pytest.approx(125)


@pytest.mark.parametrize("texto, segundos", [
    ("01:06.725", 66.725),          # TotalCPU de menos de una hora: MM:SS.mmm
    ("59:07.430", 3547.43),
    ("02:23:26", 8606),             # TotalCPU de más de una hora y Elapsed: HH:MM:SS
    ("00:53:17", 3197),
    ("1-02:00:00", 93600),
])
def test_segundos_sacct(texto, segundos):
    assert en.segundos_sacct(texto) == pytest.approx(segundos)


@pytest.mark.parametrize("texto", ["66.7", "1:2:3:4", "aa:10", "01:75", "", "Unknown"])
def test_segundos_sacct_no_validos(texto):
    with pytest.raises(ValueError):
        en.segundos_sacct(texto)


def test_leer_sacct(tmp_path):
    # 16 asignados con 02:23:26 de CPU en 00:53:17: 8606/3197 núcleos ocupados
    ruta = _sacct(tmp_path / "sacct.txt", [("cpu_grandes", "00:53:17", "02:23:26", 16),
                                           ("cpu_tiempos", "00:01:09", "01:06.725", 1)])
    ocupados = en.leer_sacct(ruta)
    assert ocupados[("cpu_grandes", 16)] == pytest.approx(8606 / 3197)
    assert ocupados[("cpu_tiempos", 1)] == pytest.approx(66.725 / 69)


def test_leer_sacct_trabajo_repetido(tmp_path):
    ruta = _sacct(tmp_path / "sacct.txt", [("cpu_grandes", "00:10:00", "00:20:00", 16),
                                           ("cpu_grandes", "00:11:00", "00:21:00", 16)])
    with pytest.raises(ValueError, match="dos trabajos"):
        en.leer_sacct(ruta)


def test_estimacion_de_la_cpu_a_mano(tmp_path):
    # 16 asignados, 2 ocupados de media (00:20:00 de CPU en 00:10:00) y 90 + 10 s: 250/32 × 2 × 100 = 1562,5 J
    _matriz(tmp_path / "cpu_hilos_16", "matriz_{}", 5, 90.0, 10.0)
    ruta = _sacct(tmp_path / "sacct.txt", [("cpu_tiempos", "00:10:00", "00:20:00", 16)])
    filas = en.filas_cpu(tmp_path, en.leer_sacct(ruta))
    assert len(filas) == 1
    assert filas[0]["nucleos_asignados"] == 16
    assert filas[0]["nucleos_ocupados"] == pytest.approx(2)
    assert filas[0]["potencia_media_w"] == pytest.approx(15.625)
    assert filas[0]["energia_j"] == pytest.approx(1562.5)
    assert filas[0]["j_por_configuracion"] == pytest.approx(312.5)


def test_sin_el_trabajo_en_el_sacct_se_avisa(tmp_path, capsys):
    _matriz(tmp_path / "cpu_hilos_16", "matriz_{}", 5, 90.0, 10.0)
    ruta = _sacct(tmp_path / "sacct.txt", [("cpu_tiempos", "00:10:00", "00:20:00", 1)])
    assert en.filas_cpu(tmp_path, en.leer_sacct(ruta)) == []
    assert "no está el trabajo cpu_tiempos con 16" in capsys.readouterr().out


def test_una_linea_mala_en_medio_es_un_error(tmp_path):
    ruta = tmp_path / "p.csv"
    ruta.write_text(f"{_hora(T0)}, [N/A]\n{_hora(T0 + 1)}, 50.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Línea 1"):
        en.leer_potencia(ruta, "+0100")


# ---------------------------------------------------------------------------------------
#   SCRIPT COMPLETO
# ---------------------------------------------------------------------------------------
def test_script_completo(tmp_path):
    energia = _medidas(tmp_path)
    # 1 núcleo asignado y 0,5 ocupados de media
    sacct = _sacct(tmp_path / "sacct.txt", [("cpu_tiempos", "00:02:00", "01:00.000", 1)])
    resultado = subprocess.run([sys.executable, str(RUTA_SCRIPT), "--carpeta", str(energia), "--tiempos",
                                str(tmp_path), "--sacct", str(sacct)], capture_output=True, text=True)
    assert resultado.returncode == 0, resultado.stderr
    assert "ESTIMACIÓN, no una medida" in (energia / "energia.txt").read_text(encoding="utf-8")
    assert "Aviso: no existe" in resultado.stdout       # faltan los demás tiempos de CPU
    with open(energia / "energia.csv", newline="", encoding="utf-8") as f:
        cpu, gpu = list(csv.DictReader(f))

    # GPU: dos lanzamientos de 8 y 12 s a 150 W, con 5 configuraciones cada uno
    assert gpu["origen"] == "medida"
    assert gpu["configuraciones"] == "10"
    assert float(gpu["segundos"]) == pytest.approx(20)
    assert float(gpu["segundos_calculo"]) == pytest.approx(8)
    assert float(gpu["potencia_reposo_w"]) == pytest.approx(50)
    assert float(gpu["potencia_media_w"]) == pytest.approx(150)
    assert float(gpu["energia_j"]) == pytest.approx(3000)
    assert float(gpu["energia_sobre_reposo_j"]) == pytest.approx(2000)
    assert float(gpu["j_por_configuracion"]) == pytest.approx(300)
    assert float(gpu["configuraciones_por_kwh"]) == pytest.approx(12000)
    assert gpu["nucleos_ocupados"] == ""
    # CPU: 0,5 núcleos ocupados durante 90 s de cálculo y 10 de lectura
    assert "estimación" in cpu["origen"]
    assert cpu["nucleos_asignados"] == "1"
    assert float(cpu["nucleos_ocupados"]) == pytest.approx(0.5)
    assert float(cpu["energia_j"]) == pytest.approx(390.625)
    assert cpu["energia_sobre_reposo_j"] == ""


def test_sin_sacct_no_hay_filas_de_la_cpu(tmp_path):
    energia = _medidas(tmp_path)
    resultado = subprocess.run([sys.executable, str(RUTA_SCRIPT), "--carpeta", str(energia), "--tiempos",
                                str(tmp_path)], capture_output=True, text=True)
    assert resultado.returncode == 0, resultado.stderr
    assert "sin el fichero de sacct" in resultado.stdout
    with open(energia / "energia.csv", newline="", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    assert len(filas) == 1
    assert filas[0]["origen"] == "medida"


def test_solo_figuras(tmp_path):
    energia = _medidas(tmp_path)
    salida = tmp_path / "salida"
    subprocess.run([sys.executable, str(RUTA_SCRIPT), "--carpeta", str(energia), "--tiempos", str(tmp_path),
                    "--salida", str(salida), "--solo-figuras"], capture_output=True, text=True, check=True)
    assert list(salida.iterdir()) == [salida / "energia.png"]
    assert not (energia / "energia.csv").exists()
