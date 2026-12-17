import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from estructuras2d import clasificacion as cl
from estructuras2d import grandes as gr
from estructuras2d import matriz as mt
from estructuras2d import tiempos as tp

RAIZ = Path(__file__).resolve().parents[1]
SCRIPT_GRANDES = RAIZ / "scripts" / "tiempos" / "comparar_grandes.py"
SCRIPT_MATRIZ = RAIZ / "scripts" / "matriz" / "generar_matriz.py"

NOMBRES = mt.nombres_columnas()
HEX = "movie-l1.40-HEX-p60-T0.1.nc"
H = "movie-l1.40-H-p20-T0.1.nc"
CLASES = {HEX: "HEX", H: "H"}
N_GRANDE = {HEX: 526848, H: 540672}
N_FRAMES = 4


def _matriz(ruta, X, n_particulas):
    """Matriz sintética con la forma de matriz.csv: X, {fichero: (N_FRAMES, 26)}; n_particulas, {fichero: N}"""
    filas = []
    for fichero in X:
        for f in range(len(X[fichero])):
            fila = {"fichero": fichero, "frame": f, "etiqueta": CLASES[fichero], "serie": "S", "presion": 1.0,
                    "temperatura": 0.1, "n_particulas": n_particulas[fichero]}
            for j in range(len(NOMBRES)):
                fila[NOMBRES[j]] = float(X[fichero][f, j])
            filas.append(fila)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    mt.guardar_csv(ruta, filas)
    return ruta


def _tiempos(ruta, preparacion, segundos):
    """Tiempos sintéticos de los mismos frames que _matriz. El frame 0 tarda 100 veces más, para ver que no entra"""
    filas = []
    for fichero in CLASES:
        for f in range(N_FRAMES):
            factor = 100 if f == 0 else 1
            filas.append({"fichero": fichero, "frame": f, preparacion: 0.0, "t_psi": factor * segundos[fichero]})
    ruta.parent.mkdir(parents=True, exist_ok=True)
    mt.guardar_csv(ruta, filas)


def _origen_y_grande(tmp_path):
    """Origen con fluctuaciones entre frames y sistema grande: el frame 0 es igual que el último del origen y los
        demás se separan 0,01. H se transforma en el frame 3"""
    rng = np.random.default_rng(0)
    origen = {}
    grande = {}
    for fichero in CLASES:
        origen[fichero] = 1 + 0.1 * rng.random((N_FRAMES, 26))
        grande[fichero] = np.tile(origen[fichero][-1], (N_FRAMES, 1))
        grande[fichero][1:] += 0.01
    grande[H][3] += 5
    ruta_origen = _matriz(tmp_path / "origen.csv", origen, {HEX: 2688, H: 2112})
    ruta_grande = _matriz(tmp_path / "grande.csv", grande, N_GRANDE)

    filas = []
    for fichero in CLASES:
        for f in range(N_FRAMES):
            etiqueta = CLASES[fichero]
            if fichero == H and f == 3:
                etiqueta = "indeterminado"
            filas.append({"fichero": fichero, "frame": f, "etiqueta": etiqueta})
    ruta_etiquetas = tmp_path / "etiquetas.csv"
    mt.guardar_csv(ruta_etiquetas, filas)
    return ruta_origen, ruta_grande, ruta_etiquetas


# ---------------------------------------------------------------------------------------
#   TIEMPOS
# ---------------------------------------------------------------------------------------
def test_el_frame_0_no_entra_en_los_grupos():
    claves = ["a|0", "a|1", "b|0", "b|1", "b|10"]
    informacion = {"a|0": ("H", 10), "a|1": ("H", 10), "b|0": ("SQ", 20), "b|1": ("SQ", 20), "b|10": ("SQ", 20)}
    mascaras = gr.grupos(claves, informacion)
    assert list(mascaras) == [gr.TODAS, "H", "SQ"]
    np.testing.assert_array_equal(mascaras[gr.TODAS], [False, True, False, True, True])
    np.testing.assert_array_equal(mascaras["SQ"], [False, False, False, True, True])


def test_con_una_sola_clase_hay_un_solo_grupo():
    mascaras = gr.grupos(["a|0", "a|1"], {"a|0": ("HEX", 10), "a|1": ("HEX", 10)})
    assert list(mascaras) == ["HEX"]


def test_resumir_grupo_y_tiempo_por_particula():
    tiempos = {"t_d1": np.array([9.0, 1.0, 2.0]), "t_psi": np.array([9.0, 1.0, 4.0])}
    n_particulas = np.array([100, 100, 200])
    resumen, por_particula = gr.resumir_grupo(tiempos, n_particulas, np.array([False, True, True]))
    assert resumen[tp.TOTAL]["mediana_ms"] == pytest.approx(4000.0)     # 2 y 6 s
    assert por_particula == pytest.approx(25000.0)                      # 20 000 y 30 000 µs


# ---------------------------------------------------------------------------------------
#   CARACTERÍSTICAS
# ---------------------------------------------------------------------------------------
def test_grupo_de_cada_caracteristica():
    assert gr.grupo_caracteristica("psi6_media") == gr.grupo_caracteristica("psi12_std") == "psi_media y psi_std"
    assert gr.grupo_caracteristica("psi5_global") == "psi_global"
    assert gr.grupo_caracteristica("hu7_std") == "hu_media y hu_std"


def test_comparar_con_el_ultimo_frame_del_origen(tmp_path):
    ruta_origen, ruta_grande, ruta_etiquetas = _origen_y_grande(tmp_path)
    origen = cl.leer_matriz(ruta_origen)
    filas = gr.comparar_con_origen(cl.leer_matriz(ruta_grande), origen, gr.leer_etiquetas_por_frame(ruta_etiquetas))
    assert len(filas) == 2 * 26
    for fila in filas:
        assert fila["dif_frame_0"] == 0
        assert fila["dif_media"] == pytest.approx(0.01)         # el frame transformado de H no entra en la media
        assert fila["conserva"] == int(fila["fichero"] == HEX)
        assert fila["frames"] == (3 if fila["fichero"] == HEX else 2)
    del_hex = origen.X[(origen.ficheros == HEX) & (origen.frames >= 1)]
    assert filas[26]["fichero"] == HEX
    assert filas[26]["fluctuacion"] == pytest.approx(np.std(del_hex[:, 0], ddof=1))

    nombres = []
    for fila in gr.resumir_comparacion(filas):
        nombres.append(fila["nombre"])
    assert "HEX" in nombres and f"{H} (se transforma)" in nombres and "H" not in nombres


def test_sin_etiquetas_entran_todos_los_frames(tmp_path):
    ruta_origen, ruta_grande, _ = _origen_y_grande(tmp_path)
    filas = gr.comparar_con_origen(cl.leer_matriz(ruta_grande), cl.leer_matriz(ruta_origen))
    for fila in filas:
        assert fila["frames"] == 3
        assert fila["conserva"] == 1


def test_fichero_sin_origen_o_frame_sin_etiqueta_dan_error(tmp_path):
    ruta_origen, ruta_grande, _ = _origen_y_grande(tmp_path)
    grande = cl.leer_matriz(ruta_grande)
    solo_hex = _matriz(tmp_path / "hex.csv", {HEX: np.ones((N_FRAMES, 26))}, {HEX: 2688})
    with pytest.raises(ValueError, match="no está en la matriz de origen"):
        gr.comparar_con_origen(grande, cl.leer_matriz(solo_hex))
    with pytest.raises(ValueError, match="sin etiqueta"):
        gr.comparar_con_origen(grande, cl.leer_matriz(ruta_origen), {})


def test_frame_repetido_en_las_etiquetas_da_error(tmp_path):
    ruta = tmp_path / "e.csv"
    mt.guardar_csv(ruta, [{"fichero": H, "frame": 1, "etiqueta": "H"}, {"fichero": H, "frame": 1, "etiqueta": "H"}])
    with pytest.raises(ValueError, match="repetido"):
        gr.leer_etiquetas_por_frame(ruta)


# ---------------------------------------------------------------------------------------
#   SCRIPTS
# ---------------------------------------------------------------------------------------
def test_script_de_sistemas_grandes(tmp_path):
    # bloque 2 con CPU de 1 núcleo y GPU float64; faltan las demás configuraciones, nvt y el mosaico
    ruta_origen, ruta_grande, ruta_etiquetas = _origen_y_grande(tmp_path)
    carpeta = tmp_path / "grandes"
    bloque = carpeta / "bloque2_grande"
    _tiempos(bloque / "cpu_hilos_1" / "matriz_tiempos.csv", "t_arbol", {HEX: 20.0, H: 10.0})
    _tiempos(bloque / "gpu" / "gpu_matriz_tiempos_float64.csv", "t_copia", {HEX: 0.2, H: 0.1})
    (bloque / "cpu_hilos_1" / "matriz.csv").write_text(ruta_grande.read_text(encoding="utf-8"), encoding="utf-8")

    orden = [sys.executable, str(SCRIPT_GRANDES), "--carpeta", str(carpeta), "--mosaico", str(tmp_path / "no"),
             "--matriz-origen", str(ruta_origen), "--etiquetas", str(ruta_etiquetas)]
    resultado = subprocess.run(orden, capture_output=True, text=True, check=True)
    assert "no hay medidas de nvt" in resultado.stdout
    for nombre in ("comparar_grandes.txt", "comparar_grandes.csv", "comparar_grandes_aceleracion.csv",
                   "comparar_grandes_caracteristicas.csv", "comparar_grandes.png"):
        assert (carpeta / nombre).exists()
    texto = (carpeta / "comparar_grandes.txt").read_text(encoding="utf-8")
    assert "20000.00" in texto and "200.00" in texto        # medianas de HEX en ms, sin el frame 0
    assert "100.00" in texto                                # aceleración


def test_script_no_compara_las_caracteristicas_de_nvt(tmp_path):
    # nvt no parte de un frame de HSSS_2D: solo salen sus tiempos
    ruta_origen, ruta_grande, _ = _origen_y_grande(tmp_path)
    carpeta = tmp_path / "grandes"
    _tiempos(carpeta / "nvt" / "cpu_hilos_1" / "matriz_tiempos.csv", "t_arbol", {HEX: 20.0, H: 10.0})
    texto = ruta_grande.read_text(encoding="utf-8")
    (carpeta / "nvt" / "cpu_hilos_1" / "matriz.csv").write_text(texto, encoding="utf-8")
    orden = [sys.executable, str(SCRIPT_GRANDES), "--carpeta", str(carpeta), "--mosaico", str(tmp_path / "no"),
             "--matriz-origen", str(ruta_origen)]
    subprocess.run(orden, capture_output=True, text=True, check=True)
    assert (carpeta / "comparar_grandes.csv").exists()
    assert not (carpeta / "comparar_grandes_caracteristicas.csv").exists()


def test_script_de_sistemas_grandes_sin_medidas_da_error(tmp_path):
    ruta_origen, _, _ = _origen_y_grande(tmp_path)
    orden = [sys.executable, str(SCRIPT_GRANDES), "--carpeta", str(tmp_path / "nada"),
             "--matriz-origen", str(ruta_origen)]
    assert subprocess.run(orden, capture_output=True, text=True).returncode != 0


def test_generar_matriz_con_lote(carpeta_datos, tmp_path):
    datos = tmp_path / "datos"
    datos.mkdir()
    os.symlink(carpeta_datos / "SQ" / "movie-l1.40-SQ-p8-T0.1.nc", datos / "movie-l1.40-SQ-p8-T0.1.nc")
    matrices = {}
    for lote in (None, 700):
        salida = tmp_path / f"salida_{lote}"
        orden = [sys.executable, str(SCRIPT_MATRIZ), "--datos", str(datos), "--salida", str(salida)]
        if lote is not None:
            orden += ["--lote", str(lote)]
        subprocess.run(orden, capture_output=True, text=True, check=True)
        parametros = json.loads((salida / "matriz_parametros.json").read_text(encoding="utf-8"))
        assert parametros["lote_hu"] == lote
        matrices[lote] = cl.leer_matriz(salida / "matriz.csv").X
    np.testing.assert_allclose(matrices[700], matrices[None], rtol=1e-12, atol=1e-12)
