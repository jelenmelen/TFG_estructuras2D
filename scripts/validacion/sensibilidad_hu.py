"""
Sensibilidad de los momentos de Hu al radio del parche R y al número de píxeles P (carta del cotutor del 10/11/2026,
apartado 3.3; decisión 2 de docs/DECISIONES.md)

Se prueban R = 1,5; 2,5 y 3,5 (por d1) y P = 16, 32 y 64, con sigma = 0,35 * d1 y la ventana ampliada R + 3 sigma,
como en la matriz. La referencia es R = 2,5 * d1 y P = 32 (la de la matriz). No se toca matriz.csv.
Para cada combinación:
    1. sigma / lado del píxel (momentos_hu.sigma_en_pixeles): por debajo de 1 la gaussiana queda mal muestreada
    2. cambio de las 14 características frente a la referencia: abs(x - x_ref) / desviación de x_ref entre frames
       (mediana y máximo entre frames de cada característica)
    3. error relativo mediano por partícula de cada invariante al girar el parche GIRO rad (como validar_hu.py:
       último frame de un fichero por clase)
    4. exactitud balanceada y fallos de los cuatro clasificadores solo con Hu (misma validación por series que
       clasificar.py)
Además se comprueba que la referencia da lo mismo que las columnas de Hu de resultados/matriz/cpu/matriz.csv.

USO (desde la carpeta raíz):
    python scripts/validacion/sensibilidad_hu.py                       todo (~1 h)
    python scripts/validacion/sensibilidad_hu.py --cada 11             un frame de cada 11 (para estimar el tiempo)
    python scripts/validacion/sensibilidad_hu.py --sin-clasificacion   sin el punto 4
    python scripts/validacion/sensibilidad_hu.py --solo-clasificacion  lee sensibilidad_hu_matrices.csv en vez de
                                                                       calcularlas
    python scripts/validacion/sensibilidad_hu.py --solo-figuras        dibuja la figura con sensibilidad_hu.csv, sin
                                                                       calcular nada
Se guarda en resultados/validacion/:
    sensibilidad_hu_matrices.csv          las 14 características de cada frame y combinación
    sensibilidad_hu_caracteristicas.csv   cambio de cada característica frente a la referencia
    sensibilidad_hu_giro.csv              error al girar de cada clase, combinación e invariante
    sensibilidad_hu.csv                   una fila por combinación con todo lo anterior resumido
    sensibilidad_hu.txt y .png            tablas (lo que se imprime) y mapas R x P
"""

import argparse
import csv
import dataclasses
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")       # solo se guardan las figuras, no hace falta pantalla
import matplotlib.pyplot as plt
import numpy as np

from estructuras2d import clasificacion as cl
from estructuras2d import figuras
from estructuras2d import matriz as mt
from estructuras2d import momentos_hu as mh
from estructuras2d import vecinos as v
from estructuras2d.figuras import con_coma
from estructuras2d.lectura import leer_frames, listar_ficheros


RAIZ = Path(__file__).resolve().parents[2]
CARPETA_DATOS = RAIZ / "datos" / "HSSS_2D"
CARPETA_SALIDA = RAIZ / "resultados" / "validacion"
RUTA_MATRIZ = RAIZ / "resultados" / "matriz" / "cpu" / "matriz.csv"
RUTA_MATRICES = CARPETA_SALIDA / "sensibilidad_hu_matrices.csv"

RADIOS = (1.5, 2.5, 3.5)        # R, en unidades de d1
PIXELES = (16, 32, 64)          # P
REFERENCIA = (mh.RADIO_PARCHE, mh.PIXELES)

# los ficheros de validar_hu.py (los de tests/test_parametros_orden.py); se usa su último frame para el giro
FICHEROS_GIRO = {
    "FLUIDO": "movie-l1.40-FLU-p5-T0.2.nc",
    "SQ": "movie-l1.40-SQ-p6-T0.1.nc",
    "H": "movie-l1.40-H-p8-T0.1.nc",
    "SIGMA": "movie-l1.40-SIG-p10-T0.1.nc",
    "HEX": "movie-l1.40-HEX-p40-T0.1.nc",
}
CLASE_GIRO = "H"
GIRO = 0.4      # rad

SEMILLA = 0
# como en clasificar.py: en Slurm, las CPU asignadas al trabajo; si no, todos los hilos
PROCESOS = int(os.environ.get("SLURM_CPUS_PER_TASK", -1))


def combinaciones():
    """Las 9 combinaciones (R, P), con R en las filas"""
    lista = []
    for radio in RADIOS:
        for pixeles in PIXELES:
            lista.append((radio, pixeles))
    return lista


# ---------------------------------------------------------------------------------------
#   CÁLCULO DE LAS CARACTERÍSTICAS
# ---------------------------------------------------------------------------------------
def calcular_frame(config):
    """Las 14 características de Hu de un frame con cada combinación (R, P), y el tiempo de cada una (s)
        Una búsqueda de vecinas por cada R (sirve para los tres P); d1 es el mismo en todas"""
    d1 = v.distancia_primera_vecina(config.posiciones, config.caja)
    caracteristicas = {}
    tiempos = {}
    for radio in RADIOS:
        t0 = time.perf_counter()
        vecinos = mt.buscar_vecinos_parche(config, d1, radio_parche=radio)
        t1 = time.perf_counter()
        t_busqueda = t1 - t0
        for pixeles in PIXELES:
            t0 = time.perf_counter()
            caracteristicas[(radio, pixeles)] = mh.resumir_hu(vecinos, d1, radio_parche=radio, pixeles=pixeles)
            t1 = time.perf_counter()
            tiempos[(radio, pixeles)] = t_busqueda + t1 - t0
    return caracteristicas, tiempos


def calcular_matrices(infos, cada):
    """Filas de sensibilidad_hu_matrices.csv (un frame de cada `cada`) y tiempo total de cada combinación"""
    filas = []
    tiempos = {}
    for combinacion in combinaciones():
        tiempos[combinacion] = 0.0
    contador = 0
    for info in infos:
        frames = leer_frames(info.ruta)
        for n_frame, config in enumerate(frames):
            contador += 1
            if (contador - 1) % cada != 0:
                continue
            caracteristicas, tiempos_frame = calcular_frame(config)
            for combinacion in combinaciones():
                fila = {"fichero": info.ruta.name, "frame": n_frame, "etiqueta": info.etiqueta, "serie": info.serie,
                        "radio_parche_d1": combinacion[0], "pixeles": combinacion[1]}
                fila.update(caracteristicas[combinacion])
                filas.append(fila)
                tiempos[combinacion] += tiempos_frame[combinacion]
        n_hechos = len(filas) // len(combinaciones())
        print(f"  {info.ruta.name}: {n_hechos} frames hasta ahora", flush=True)
    return filas, tiempos


def separar(filas):
    """De las filas de las matrices a {(R, P): (X (n, 14), etiquetas, series, claves (fichero, frame))}"""
    nombres = mt.nombres_hu()
    datos = {}
    for combinacion in combinaciones():
        X = []
        etiquetas = []
        series = []
        claves = []
        for fila in filas:
            if (float(fila["radio_parche_d1"]), int(fila["pixeles"])) != combinacion:
                continue
            valores = []
            for nombre in nombres:
                valores.append(float(fila[nombre]))
            X.append(valores)
            etiquetas.append(fila["etiqueta"])
            series.append(fila["serie"])
            claves.append((fila["fichero"], int(fila["frame"])))
        datos[combinacion] = (np.array(X), np.array(etiquetas), np.array(series), claves)
    return datos


def leer_matrices(ruta):
    """Lee sensibilidad_hu_matrices.csv como lista de diccionarios"""
    with open(ruta, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def leer_resumen(ruta):
    """Lee sensibilidad_hu.csv: las filas de filas_resumen con lo que usa dibujar, y si tiene la clasificación"""
    filas = leer_matrices(ruta)
    con_clasificacion = f"{cl.CLASIFICADORES[0]}_exactitud_balanceada" in filas[0]
    columnas = ["radio_parche_d1", "sigma_en_pixeles", "cambio_mediano_peor", "error_giro_peor_porcentaje"]
    if con_clasificacion:
        for nombre in cl.CLASIFICADORES:
            columnas.append(f"{nombre}_exactitud_balanceada")
    resumen = []
    for leida in filas:
        fila = {"pixeles": int(leida["pixeles"])}
        for columna in columnas:
            fila[columna] = float(leida[columna])
        resumen.append(fila)
    return resumen, con_clasificacion


# ---------------------------------------------------------------------------------------
#   COMPARACIONES
# ---------------------------------------------------------------------------------------
def cambio_frente_referencia(X, X_ref):
    """abs(X - X_ref) / desviación de cada columna de X_ref entre frames: mediana y máximo entre frames, (14,) y (14,)"""
    escala = np.std(X_ref, axis=0)
    cambio = np.abs(X - X_ref) / escala
    return np.median(cambio, axis=0), np.max(cambio, axis=0)


def diferencia_con_matriz(X_ref, claves):
    """Mayor diferencia absoluta entre la referencia y las columnas de Hu de matriz.csv (None si no está)"""
    if not RUTA_MATRIZ.exists():
        return None
    matriz = cl.leer_matriz(RUTA_MATRIZ)
    columnas = cl.columnas_conjunto("hu")
    posicion = {}
    for i in range(len(matriz.ficheros)):
        posicion[(str(matriz.ficheros[i]), int(matriz.frames[i]))] = i
    filas = []
    for clave in claves:
        filas.append(posicion[clave])
    return float(np.max(np.abs(matriz.X[filas][:, columnas] - X_ref)))


def girar(vecinos, alfa):
    """Vecinos nuevo con los desplazamientos girados un ángulo alfa; los demás arrays se comparten"""
    giro = np.array([[np.cos(alfa), -np.sin(alfa)],
                     [np.sin(alfa), np.cos(alfa)]])
    return dataclasses.replace(vecinos, desplazamientos=vecinos.desplazamientos @ giro.T)


def error_giro(config, radio, pixeles, alfa=GIRO):
    """Error relativo mediano por partícula (en %) de cada invariante al girar el parche alfa rad, (7,)"""
    d1 = v.distancia_primera_vecina(config.posiciones, config.caja)
    vecinos = mt.buscar_vecinos_parche(config, d1, radio_parche=radio)
    h = mh.momentos_hu(mh.imagenes_parche(vecinos, d1, radio_parche=radio, pixeles=pixeles))
    girados = girar(vecinos, alfa)
    h_girado = mh.momentos_hu(mh.imagenes_parche(girados, d1, radio_parche=radio, pixeles=pixeles))
    return 100 * np.median(np.abs(h_girado - h) / np.abs(h), axis=0)


def errores_giro():
    """Error al girar de cada clase y combinación: {(clase, R, P): (7,)}"""
    errores = {}
    for clase, nombre in FICHEROS_GIRO.items():
        ruta = next(CARPETA_DATOS.rglob(nombre))
        config = leer_frames(ruta, frames=[-1])[0]
        for radio, pixeles in combinaciones():
            errores[(clase, radio, pixeles)] = error_giro(config, radio, pixeles)
    return errores


def clasificar(datos):
    """Exactitud balanceada y fallos de cada clasificador solo con Hu: {(R, P, clasificador): resumen}"""
    resultados = {}
    for combinacion in combinaciones():
        X, etiquetas, series, _ = datos[combinacion]
        for nombre in cl.CLASIFICADORES:
            t0 = time.perf_counter()
            predichas, _ = cl.evaluar(X, etiquetas, series, nombre, SEMILLA, PROCESOS)
            t1 = time.perf_counter()
            resumen = cl.resumen_global(etiquetas, predichas, series)
            resumen["tiempo_s"] = t1 - t0
            resultados[(combinacion[0], combinacion[1], nombre)] = resumen
            print(f"  R = {combinacion[0]}, P = {combinacion[1]}, {nombre}: {resumen['fallos']} fallos, "
                  f"{t1 - t0:.1f} s", flush=True)
    return resultados


# ---------------------------------------------------------------------------------------
#   TABLAS Y FIGURA
# ---------------------------------------------------------------------------------------
def filas_caracteristicas(cambios):
    """Una fila por combinación y característica"""
    nombres = mt.nombres_hu()
    filas = []
    for (radio, pixeles), (mediana, maximo) in cambios.items():
        for j in range(len(nombres)):
            filas.append({"radio_parche_d1": radio, "pixeles": pixeles, "caracteristica": nombres[j],
                          "cambio_mediano": float(mediana[j]), "cambio_maximo": float(maximo[j])})
    return filas


def filas_giro(errores):
    """Una fila por clase, combinación e invariante"""
    filas = []
    for (clase, radio, pixeles), error in errores.items():
        for i in range(mh.N_HU):
            filas.append({"etiqueta": clase, "radio_parche_d1": radio, "pixeles": pixeles,
                          "invariante": f"phi{i + 1}", "error_mediano_porcentaje": float(error[i])})
    return filas


def peor_giro(errores, radio, pixeles):
    """Mayor error al girar entre las cinco clases y los 7 invariantes, y dónde"""
    peor = 0.0
    donde = ""
    for clase in FICHEROS_GIRO:
        error = errores[(clase, radio, pixeles)]
        i = int(np.argmax(error))
        if error[i] > peor:
            peor = float(error[i])
            donde = f"phi{i + 1} en {clase}"
    return peor, donde


def filas_resumen(cambios, errores, resultados, tiempos):
    """Una fila por combinación"""
    filas = []
    for radio, pixeles in combinaciones():
        mediana, maximo = cambios[(radio, pixeles)]
        peor, donde = peor_giro(errores, radio, pixeles)
        fila = {
            "radio_parche_d1": radio,
            "pixeles": pixeles,
            "sigma_en_pixeles": mh.sigma_en_pixeles(radio, pixeles),
            "cambio_mediano_peor": float(np.max(mediana)),
            "cambio_maximo_peor": float(np.max(maximo)),
            "error_giro_peor_porcentaje": peor,
            "error_giro_peor_donde": donde,
            "tiempo_hu_s": tiempos.get((radio, pixeles), float("nan")),
        }
        if resultados is not None:
            for nombre in cl.CLASIFICADORES:
                resumen = resultados[(radio, pixeles, nombre)]
                fila[f"{nombre}_exactitud_balanceada"] = resumen["exactitud_balanceada"]
                fila[f"{nombre}_fallos"] = resumen["fallos"]
        filas.append(fila)
    return filas


def texto(resumen, errores, cambios, diferencia, n_frames, resultados):
    """Las tablas que se imprimen y se guardan en sensibilidad_hu.txt"""
    lineas = []
    lineas.append(f"Sensibilidad de Hu a R y P ({n_frames} frames; sigma = {mh.SIGMA} d1, ventana R + {mh.MARGEN} sigma; "
                  f"referencia R = {REFERENCIA[0]} d1, P = {REFERENCIA[1]})")
    if diferencia is None:
        lineas.append("  (no se encuentra matriz.csv: no se compara la referencia)")
    else:
        lineas.append(f"  referencia frente a matriz.csv: diferencia máxima {diferencia:.1e}")
    lineas.append("")

    lineas.append("1. Resumen (cambio: abs(x - x_ref) / desviación de x_ref entre frames, peor característica;\n"
                  f"   giro: error relativo mediano por partícula al girar {GIRO} rad, peor clase e invariante)")
    cabecera = (f"  {'R/d1':>4}  {'P':>3}  {'sigma/px':>8}  {'cambio med.':>11}  {'cambio máx.':>11}  "
                f"{'giro (%)':>8}  {'dónde':<16}  {'t Hu (s)':>8}")
    lineas.append(cabecera)
    for fila in resumen:
        aviso = " <1" if fila["sigma_en_pixeles"] < 1 else ""
        lineas.append(f"  {fila['radio_parche_d1']:>4}  {fila['pixeles']:>3}  {fila['sigma_en_pixeles']:>8.2f}  "
                      f"{fila['cambio_mediano_peor']:>11.3f}  {fila['cambio_maximo_peor']:>11.3f}  "
                      f"{fila['error_giro_peor_porcentaje']:>8.3f}  {fila['error_giro_peor_donde']:<16}  "
                      f"{fila['tiempo_hu_s']:>8.1f}{aviso}")
    lineas.append("  (<1: la gaussiana mide menos de un píxel, posible aliasing)")
    lineas.append("")

    lineas.append(f"2. Error relativo mediano al girar {GIRO} rad (%), {CLASE_GIRO}: {FICHEROS_GIRO[CLASE_GIRO]}, último frame")
    cabecera = f"  {'R/d1':>4}  {'P':>3}"
    for i in range(mh.N_HU):
        invariante = f"phi{i + 1}"
        cabecera += f"  {invariante:>8}"
    lineas.append(cabecera)
    for radio, pixeles in combinaciones():
        error = errores[(CLASE_GIRO, radio, pixeles)]
        linea = f"  {radio:>4}  {pixeles:>3}"
        for i in range(mh.N_HU):
            linea += f"  {error[i]:8.3f}"
        lineas.append(linea)
    lineas.append("")

    lineas.append("3. Cambio mediano de cada característica frente a la referencia (en desviaciones de la referencia)")
    nombres = mt.nombres_hu()
    cabecera = f"  {'R/d1':>4}  {'P':>3}"
    for nombre in nombres:
        corto = nombre.replace("_media", "_m")
        corto = corto.replace("_std", "_s")
        cabecera += f"  {corto:>6}"
    lineas.append(cabecera)
    for radio, pixeles in combinaciones():
        mediana, _ = cambios[(radio, pixeles)]
        linea = f"  {radio:>4}  {pixeles:>3}"
        for j in range(len(nombres)):
            linea += f"  {mediana[j]:6.2f}"
        lineas.append(linea)
    lineas.append("")

    if resultados is not None:
        lineas.append(f"4. Exactitud balanceada solo con Hu (fallos de {n_frames}; LeaveOneGroupOut por series)")
        cabecera = f"  {'R/d1':>4}  {'P':>3}"
        for nombre in cl.CLASIFICADORES:
            cabecera += f"  {nombre:>18}"
        lineas.append(cabecera)
        for fila in resumen:
            linea = f"  {fila['radio_parche_d1']:>4}  {fila['pixeles']:>3}"
            for nombre in cl.CLASIFICADORES:
                exactitud = fila[nombre + "_exactitud_balanceada"]
                fallos = fila[nombre + "_fallos"]
                celda = f"{exactitud:.4f} ({fallos})"
                linea += f"  {celda:>18}"
            lineas.append(linea)
        lineas.append("")
    return "\n".join(lineas)


def _mapa(eje, valores, titulo, formato, marcar=None, escala=None):
    """Mapa 3 x 3 (filas R, columnas P) con el valor escrito en cada celda; marcar: celdas con borde rojo
        escala: (mínimo, máximo) del color, para comparar varios mapas (None: los de valores)"""
    if escala is None:
        escala = (np.nanmin(valores), np.nanmax(valores))
    minimo, maximo = escala
    imagen = eje.imshow(valores, cmap="Blues", vmin=minimo, vmax=maximo)
    for i in range(len(RADIOS)):
        for j in range(len(PIXELES)):
            fraccion = 0.0
            if maximo > minimo:
                fraccion = (valores[i, j] - minimo) / (maximo - minimo)
            color = "white" if fraccion > 0.6 else "black"
            eje.text(j, i, con_coma(valores[i, j], formato), ha="center", va="center", color=color, fontsize=9)
            if marcar is not None and marcar[i, j]:
                eje.add_patch(plt.Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fill=False, edgecolor="red", lw=2))
    etiquetas_radio = []
    for radio in RADIOS:
        etiquetas_radio.append(con_coma(radio))
    eje.set_xticks(range(len(PIXELES)), PIXELES)
    eje.set_yticks(range(len(RADIOS)), etiquetas_radio)
    eje.set_xlabel("P")
    eje.set_ylabel("R / $d_1$")
    eje.set_title(titulo, fontsize=10)
    return imagen


def dibujar(resumen, ruta, con_clasificacion):
    """Mapas R x P: sigma en píxeles, cambio frente a la referencia, error al girar y exactitud balanceada"""
    forma = (len(RADIOS), len(PIXELES))
    sigma = np.empty(forma)
    cambio = np.empty(forma)
    giro = np.empty(forma)
    exactitudes = {}
    for nombre in cl.CLASIFICADORES:
        exactitudes[nombre] = np.empty(forma)
    for fila in resumen:
        i = RADIOS.index(fila["radio_parche_d1"])
        j = PIXELES.index(fila["pixeles"])
        sigma[i, j] = fila["sigma_en_pixeles"]
        cambio[i, j] = fila["cambio_mediano_peor"]
        giro[i, j] = fila["error_giro_peor_porcentaje"]
        if con_clasificacion:
            for nombre in cl.CLASIFICADORES:
                exactitudes[nombre][i, j] = fila[f"{nombre}_exactitud_balanceada"]

    n_columnas = 3
    n_filas = 1
    if con_clasificacion:
        n_filas = 3
    fig, ejes = plt.subplots(n_filas, n_columnas, figsize=(11, 3.4 * n_filas), layout="constrained", squeeze=False)
    _mapa(ejes[0, 0], sigma, r"$\sigma_g / \Delta x$ (en rojo, < 1)", ".2f", marcar=sigma < 1)
    referencia = f"R = {con_coma(REFERENCIA[0])}$\\cdot d_1$, P = {REFERENCIA[1]}"
    _mapa(ejes[0, 1], cambio, f"Cambio frente a {referencia}\n(mediana, peor característica, en desv.)", ".2f")
    _mapa(ejes[0, 2], giro, f"Error al girar {con_coma(GIRO)} rad (%)\n(mediana, peor clase e invariante)", ".2f")
    if con_clasificacion:
        # la misma escala en los cuatro, para que una diferencia de un frame no parezca grande
        minimo = 1.0
        for nombre in cl.CLASIFICADORES:
            minimo = min(minimo, float(np.min(exactitudes[nombre])))
        posiciones = ((1, 0), (1, 1), (2, 0), (2, 1))
        for n in range(len(cl.CLASIFICADORES)):
            nombre = cl.CLASIFICADORES[n]
            f, c = posiciones[n]
            _mapa(ejes[f, c], exactitudes[nombre], f"Exactitud balanceada, {nombre}, solo Hu", ".4f",
                  escala=(minimo, 1.0))
        ejes[1, 2].axis("off")
        ejes[2, 2].axis("off")
    fig.suptitle("Sensibilidad de los momentos de Hu al radio del parche R y a los píxeles P")
    figuras.guardar_figura(fig, ruta)


def main():
    """Calcula las 9 combinaciones (o las lee, con --solo-clasificacion), las compara con la referencia y guarda tablas y figura"""
    argumentos = argparse.ArgumentParser(description="Sensibilidad de los momentos de Hu a R y P")
    argumentos.add_argument("--cada", type=int, default=1, help="un frame de cada N (por defecto, todos)")
    argumentos.add_argument("--sin-clasificacion", action="store_true", help="sin la clasificación")
    argumentos.add_argument("--solo-clasificacion", action="store_true",
                            help="lee sensibilidad_hu_matrices.csv en vez de calcular las matrices")
    argumentos.add_argument("--solo-figuras", action="store_true", help="dibuja sensibilidad_hu.csv sin calcular nada")
    opciones = argumentos.parse_args()
    if opciones.solo_figuras:
        resumen, con_clasificacion = leer_resumen(CARPETA_SALIDA / "sensibilidad_hu.csv")
        dibujar(resumen, CARPETA_SALIDA / "sensibilidad_hu.png", con_clasificacion)
        print(f"Figura guardada en {CARPETA_SALIDA}")
        return
    if opciones.cada < 1:
        raise ValueError("--cada debe ser al menos 1")
    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    tiempos = {}
    if opciones.solo_clasificacion:
        filas = leer_matrices(RUTA_MATRICES)
    else:
        print("Matrices de Hu de las 9 combinaciones", flush=True)
        filas, tiempos = calcular_matrices(listar_ficheros(CARPETA_DATOS), opciones.cada)
        mt.guardar_csv(RUTA_MATRICES, filas)
    t1 = time.perf_counter()
    print(f"Matrices: {t1 - t0:.1f} s", flush=True)

    datos = separar(filas)
    X_ref, _, _, claves = datos[REFERENCIA]
    diferencia = diferencia_con_matriz(X_ref, claves)
    cambios = {}
    for combinacion in combinaciones():
        cambios[combinacion] = cambio_frente_referencia(datos[combinacion][0], X_ref)

    t0 = time.perf_counter()
    errores = errores_giro()
    t1 = time.perf_counter()
    print(f"Giro: {t1 - t0:.1f} s", flush=True)

    resultados = None
    if not opciones.sin_clasificacion:
        t0 = time.perf_counter()
        resultados = clasificar(datos)
        t1 = time.perf_counter()
        print(f"Clasificación: {t1 - t0:.1f} s", flush=True)

    resumen = filas_resumen(cambios, errores, resultados, tiempos)
    mt.guardar_csv(CARPETA_SALIDA / "sensibilidad_hu.csv", resumen)
    mt.guardar_csv(CARPETA_SALIDA / "sensibilidad_hu_caracteristicas.csv", filas_caracteristicas(cambios))
    mt.guardar_csv(CARPETA_SALIDA / "sensibilidad_hu_giro.csv", filas_giro(errores))
    dibujar(resumen, CARPETA_SALIDA / "sensibilidad_hu.png", resultados is not None)
    tablas = texto(resumen, errores, cambios, diferencia, len(X_ref), resultados)
    print("\n" + tablas)
    (CARPETA_SALIDA / "sensibilidad_hu.txt").write_text(tablas + "\n", encoding="utf-8")
    print(f"Guardado en {CARPETA_SALIDA}")


if __name__ == "__main__":
    main()
