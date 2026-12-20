import csv
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from estructuras2d import matriz as mt
from estructuras2d import tiempos as tp

RUTA_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "tiempos" / "comparar_hilos.py"
especificacion = importlib.util.spec_from_file_location("comparar_hilos", RUTA_SCRIPT)
ch = importlib.util.module_from_spec(especificacion)
especificacion.loader.exec_module(ch)

FRACCION = 0.8      # la parte secuencial de los tiempos sintéticos


def _medida(carpeta, p, nodo="nodo1"):
    """cpu_hilos_p sintética: t_psi no usa hilos y t_d1 es ideal. El frame 0 tarda 100 veces más y no debe entrar"""
    carpeta = carpeta / f"cpu_hilos_{p}"
    carpeta.mkdir(parents=True)
    tiempos = []
    filas = []
    for fichero, etiqueta in (("a.nc", "H"), ("b.nc", "SQ")):
        for frame in range(4):
            factor = 100 if frame == 0 else 1
            tiempos.append({"fichero": fichero, "frame": frame, "t_d1": factor * (1 - FRACCION) / p,
                            "t_psi": factor * FRACCION})
            filas.append({"fichero": fichero, "frame": frame, "etiqueta": etiqueta, "n_particulas": 100})
    mt.guardar_csv(carpeta / "matriz_tiempos.csv", tiempos)
    mt.guardar_csv(carpeta / "matriz.csv", filas)
    (carpeta / "lscpu.txt").write_text(f"Nodo: {nodo}\nArchitecture: x86_64\n", encoding="utf-8")


def _ejecutar(*opciones):
    """Ejecuta el script completo"""
    orden = [sys.executable, str(RUTA_SCRIPT)]
    for opcion in opciones:
        orden.append(str(opcion))
    return subprocess.run(orden, capture_output=True, text=True)


# ---------------------------------------------------------------------------------------
#   LEY DE AMDAHL
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("f", [0.05, 0.5, 0.89, 1.0])
def test_amdahl_recupera_la_fraccion(f):
    p = np.array([1, 2, 4, 8, 16])
    ajustada, error = ch.ajustar_amdahl(p, ch.amdahl(p, f))
    assert ajustada == pytest.approx(f, abs=1e-6)
    assert error == pytest.approx(0, abs=1e-6)


def test_amdahl_con_ruido():
    # con ruido el error típico no es cero y cubre la diferencia
    p = np.array([1, 2, 4, 8, 16])
    s = ch.amdahl(p, 0.3) + np.array([0, 0.02, -0.03, 0.03, -0.02])
    ajustada, error = ch.ajustar_amdahl(p, s)
    assert error > 0
    assert abs(ajustada - 0.3) < 3 * error


def test_amdahl_no_cuenta_el_punto_de_un_nucleo():
    p = np.array([2, 4, 8])
    s = np.array([1.5, 2.0, 2.6])
    con_uno = ch.ajustar_amdahl(np.append(1, p), np.append(1.0, s))
    assert con_uno == pytest.approx(ch.ajustar_amdahl(p, s))


def test_amdahl_con_pocos_puntos():
    f, error = ch.ajustar_amdahl([1, 16], [1.0, ch.amdahl(16, 0.89)])
    assert f == pytest.approx(0.89)
    assert np.isnan(error)
    f, error = ch.ajustar_amdahl([1], [1.0])
    assert np.isnan(f) and np.isnan(error)


# ---------------------------------------------------------------------------------------
#   S(p) Y E(p)
# ---------------------------------------------------------------------------------------
def test_aceleracion_y_eficiencia(tmp_path):
    for p in (1, 2, 4):
        _medida(tmp_path, p)
    resumenes, n_frames = ch.leer_hilos(tmp_path)
    assert n_frames == 6        # 2 ficheros x 3 frames, sin el 0
    valores = {}
    for fila in ch.calcular_escalado(resumenes):
        valores[(fila["nucleos"], fila["etapa"])] = (fila["mediana_ms"], fila["aceleracion"], fila["eficiencia"])
    assert valores[(1, tp.TOTAL)] == pytest.approx((1000, 1, 1))
    assert valores[(4, "t_d1")] == pytest.approx((50, 4, 1))
    assert valores[(4, "t_psi")] == pytest.approx((800, 1, 0.25))
    assert valores[(4, tp.TOTAL)] == pytest.approx((850, 1 / 0.85, 1 / 0.85 / 4))


def test_script_si_falta_un_numero_de_nucleos(tmp_path):
    for p in (1, 2, 8, 16):
        _medida(tmp_path, p, nodo="nodo1" if p < 16 else "nodo2")
    resultado = _ejecutar("--carpeta", tmp_path)
    assert resultado.returncode == 0, resultado.stderr
    assert "se sigue sin 4 núcleos" in resultado.stdout
    assert "no son todas del mismo nodo" in resultado.stdout
    with open(tmp_path / "hilos" / "comparar_hilos_amdahl.csv", newline="", encoding="utf-8") as f:
        ajuste = next(csv.DictReader(f))
    assert float(ajuste["fraccion_secuencial"]) == pytest.approx(FRACCION, abs=1e-6)
    assert ajuste["puntos"] == "3"
    for nombre in ("comparar_hilos.txt", "comparar_hilos.csv", "comparar_hilos.png"):
        assert (tmp_path / "hilos" / nombre).exists()


def test_script_sin_la_medida_de_un_nucleo(tmp_path):
    _medida(tmp_path, 16)
    resultado = _ejecutar("--carpeta", tmp_path)
    assert resultado.returncode != 0
    assert "1 núcleo" in resultado.stderr


def test_solo_figuras(tmp_path):
    _medida(tmp_path / "medidas", 1)
    _medida(tmp_path / "medidas", 2)
    salida = tmp_path / "salida"
    resultado = _ejecutar("--carpeta", tmp_path / "medidas", "--salida", salida, "--solo-figuras")
    assert resultado.returncode == 0, resultado.stderr
    assert list(salida.iterdir()) == [salida / "comparar_hilos.png"]
    assert not (tmp_path / "medidas" / "hilos").exists()
