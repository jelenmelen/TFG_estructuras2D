"""
Comprobaciones de los momentos de Hu: las tablas de las decisiones 2 y 3 de docs/DECISIONES.md

1. Giro del parche (decisión 2): error relativo mediano por partícula de cada invariante al girar las posiciones
   del parche GIRO rad, con tres ventanas de la imagen ([-R, R], [-R, R] recortada en un disco de radio R y la
   ampliada [-(R + 3 sigma), R + 3 sigma]) y con P = 32 y 64. También el % de partículas en las que phi5 a phi7
   cambian de signo al girar (GIROS_SIGNO).
2. Precisión (decisión 3): float32 (posiciones y desplazamientos) y longdouble frente a float64, y los momentos
   sin centrar en float32.

Se usa el último frame de un fichero de cada clase (los de referencia de tests/test_parametros_orden.py).

USO (desde la carpeta raíz):    python scripts/validacion/validar_hu.py
Se guarda en resultados/validacion/:
    validar_hu_giro.csv         error al girar de cada clase, ventana, P e invariante
    validar_hu_precision.csv    errores de precisión de cada clase e invariante
    validar_hu.txt              tablas (lo que se imprime)
"""

import dataclasses
from pathlib import Path

import numpy as np

from estructuras2d import matriz as mt
from estructuras2d import momentos_hu as mh
from estructuras2d import vecinos as v
from estructuras2d.lectura import leer_frames
from estructuras2d.periodicidad import imagen_minima


RAIZ = Path(__file__).resolve().parents[2]
CARPETA_DATOS = RAIZ / "datos" / "HSSS_2D"
CARPETA_SALIDA = RAIZ / "resultados" / "validacion"

# un fichero por clase; se usa su último frame
FICHEROS = {
    "FLUIDO": "movie-l1.40-FLU-p5-T0.2.nc",
    "SQ": "movie-l1.40-SQ-p6-T0.1.nc",
    "H": "movie-l1.40-H-p8-T0.1.nc",
    "SIGMA": "movie-l1.40-SIG-p10-T0.1.nc",
    "HEX": "movie-l1.40-HEX-p40-T0.1.nc",
}
CLASE_GIRO = "H"                 # la de la tabla de la decisión 2
GIRO = 0.4                       # rad
GIROS_SIGNO = (0.4, 0.8, 1.3)    # giros para contar los cambios de signo de phi5 a phi7

# ventanas de la imagen: (nombre, margen en unidades de sigma, recortar en un disco de radio R, píxeles)
VENTANAS = (
    ("[-R, R]", 0, False, 32),
    ("[-R, R] en disco", 0, True, 32),
    ("ampliada", mh.MARGEN, False, 32),
    ("[-R, R]", 0, False, 64),
)


# ---------------------------------------------------------------------------------------
#   PARCHES E INVARIANTES
# ---------------------------------------------------------------------------------------
def leer_ultimo(nombre):
    """Último frame de un fichero, buscándolo en las subcarpetas de los datos"""
    ruta = next(CARPETA_DATOS.rglob(nombre))
    return leer_frames(ruta, frames=[-1])[0]


def parche(config):
    """Vecinas del parche de cada partícula (radio RADIO_PARCHE * d1) y d1"""
    d1 = v.distancia_primera_vecina(config.posiciones, config.caja)
    vecinos = mt.buscar_vecinos_parche(config, d1)
    return vecinos, d1


def con_desplazamientos(vecinos, desplazamientos):
    """Copia de las vecinas con otros desplazamientos (girados o en otro tipo)"""
    return dataclasses.replace(vecinos, desplazamientos=desplazamientos)


def girar(vecinos, alfa):
    """Las vecinas con los desplazamientos girados un ángulo alfa"""
    giro = np.array([[np.cos(alfa), -np.sin(alfa)],
                     [np.sin(alfa), np.cos(alfa)]])
    return con_desplazamientos(vecinos, vecinos.desplazamientos @ giro.T)


def disco(d1, pixeles):
    """True en los píxeles cuyo centro está a R o menos de la partícula central (ventana [-R, R])
        Repite cómo coloca los píxeles imagenes_parche con margen = 0"""
    radio = mh.RADIO_PARCHE * d1
    lado = 2 * radio / pixeles
    centros = -radio + (np.arange(pixeles) + 0.5) * lado
    return centros[None, :]**2 + centros[:, None]**2 <= radio**2


def invariantes(vecinos, d1, margen=mh.MARGEN, en_disco=False, pixeles=mh.PIXELES):
    """Los 7 invariantes de Hu de cada partícula, sin logaritmo"""
    imagenes = mh.imagenes_parche(vecinos, d1, margen=margen, pixeles=pixeles)
    if en_disco:
        imagenes = imagenes * disco(d1, pixeles)
    return mh.momentos_hu(imagenes)


def hu_desde_centrales(mu, m00):
    """Los 7 invariantes a partir de los momentos centrales mu[:, q, p] (como en momentos_hu.momentos_hu)"""
    norma2 = m00**2
    norma3 = m00**2.5
    n20 = mu[:, 0, 2] / norma2
    n02 = mu[:, 2, 0] / norma2
    n11 = mu[:, 1, 1] / norma2
    n30 = mu[:, 0, 3] / norma3
    n03 = mu[:, 3, 0] / norma3
    n21 = mu[:, 1, 2] / norma3
    n12 = mu[:, 2, 1] / norma3

    s = n30 + n12
    t = n21 + n03
    u = n30 - 3 * n12
    w = 3 * n21 - n03
    a = s * (s**2 - 3 * t**2)
    b = t * (3 * s**2 - t**2)

    h1 = n20 + n02
    h2 = (n20 - n02)**2 + 4 * n11**2
    h3 = u**2 + w**2
    h4 = s**2 + t**2
    h5 = u * a + w * b
    h6 = (n20 - n02) * (s**2 - t**2) + 4 * n11 * s * t
    h7 = w * a - u * b
    return np.stack((h1, h2, h3, h4, h5, h6, h7), axis=1)


def momentos_sin_centrar(imagenes):
    """ALTERNATIVA DESCARTADA. Solo sirve para reproducir la comparación de la decisión 3: el sistema usa los
        momentos centrados de momentos_hu.momentos_hu
        Calcula los momentos sin centrar m_pq, de ellos los centrales y con ellos los 7 invariantes, (N, 7).
        En float32 se pierde más precisión"""
    pixeles = imagenes.shape[-1]
    c = np.arange(pixeles, dtype=imagenes.dtype)
    potencias = mh._potencias(np.broadcast_to(c, (len(imagenes), pixeles)), np)
    m = np.matmul(np.matmul(potencias, imagenes), potencias.transpose(0, 2, 1))    # m[:, q, p]

    m00 = m[:, 0, 0]
    xc = m[:, 0, 1] / m00
    yc = m[:, 1, 0] / m00
    mu = np.zeros_like(m)
    mu[:, 1, 1] = m[:, 1, 1] - xc * m[:, 1, 0]
    mu[:, 0, 2] = m[:, 0, 2] - xc * m[:, 0, 1]
    mu[:, 2, 0] = m[:, 2, 0] - yc * m[:, 1, 0]
    mu[:, 0, 3] = m[:, 0, 3] - 3 * xc * m[:, 0, 2] + 2 * xc**2 * m[:, 0, 1]
    mu[:, 3, 0] = m[:, 3, 0] - 3 * yc * m[:, 2, 0] + 2 * yc**2 * m[:, 1, 0]
    mu[:, 1, 2] = m[:, 1, 2] - 2 * xc * m[:, 1, 1] - yc * m[:, 0, 2] + 2 * xc**2 * m[:, 1, 0]
    mu[:, 2, 1] = m[:, 2, 1] - 2 * yc * m[:, 1, 1] - xc * m[:, 2, 0] + 2 * yc**2 * m[:, 0, 1]
    return hu_desde_centrales(mu, m00)


# ---------------------------------------------------------------------------------------
#   1. GIRO DEL PARCHE
# ---------------------------------------------------------------------------------------
def error_giro(vecinos, d1, ventana):
    """Error relativo mediano (en %) de cada invariante al girar GIRO rad, con una ventana"""
    _, margen, en_disco, pixeles = ventana
    h = invariantes(vecinos, d1, margen, en_disco, pixeles)
    h_girado = invariantes(girar(vecinos, GIRO), d1, margen, en_disco, pixeles)
    return 100 * np.median(np.abs(h_girado - h) / np.abs(h), axis=0)


def cambios_de_signo(vecinos, d1):
    """% de partículas en las que cambia el signo de cada invariante, para cada giro de GIROS_SIGNO, (giros, 7)"""
    h = invariantes(vecinos, d1)
    porcentajes = []
    for alfa in GIROS_SIGNO:
        h_girado = invariantes(girar(vecinos, alfa), d1)
        porcentajes.append(100 * np.mean(np.sign(h_girado) != np.sign(h), axis=0))
    return np.array(porcentajes)


def analizar_giro(parches, lineas):
    """Tabla de la decisión 2, peor valor de cada ventana en las cinco clases y cambios de signo de phi5 a phi7
        al girar. Devuelve las filas de validar_hu_giro.csv"""
    filas = []
    errores = {}
    for etiqueta, (vecinos, d1) in parches.items():
        for ventana in VENTANAS:
            error = error_giro(vecinos, d1, ventana)
            errores[(etiqueta, ventana)] = error
            for i in range(mh.N_HU):
                filas.append({"etiqueta": etiqueta, "ventana": ventana[0], "pixeles": ventana[3],
                              "invariante": f"phi{i + 1}", "error_mediano_porcentaje": float(error[i])})

    lineas.append(f"1. Error relativo mediano por partícula al girar el parche {GIRO} rad (%), {CLASE_GIRO}: "
                  f"{FICHEROS[CLASE_GIRO]}, último frame")
    cabecera = f"  {'ventana':<18}  {'P':>3}"
    for i in range(mh.N_HU):
        cabecera += f"  {f'phi{i + 1}':>9}"
    lineas.append(cabecera)
    for ventana in VENTANAS:
        error = errores[(CLASE_GIRO, ventana)]
        linea = f"  {ventana[0]:<18}  {ventana[3]:>3}"
        for i in range(mh.N_HU):
            linea += f"  {error[i]:9.3f}"
        lineas.append(linea)

    lineas.append("  Peor valor en las cinco clases:")
    for ventana in VENTANAS:
        peor = 0.0
        donde = ""
        for etiqueta in parches:
            error = errores[(etiqueta, ventana)]
            i = int(np.argmax(error))
            if error[i] > peor:
                peor = error[i]
                donde = f"phi{i + 1} en {etiqueta}"
        lineas.append(f"    {ventana[0]:<18}  P = {ventana[3]:>2}: {peor:.3f} % ({donde})")

    lineas.append(f"  % de partículas en las que phi5 a phi7 cambian de signo (giros {GIROS_SIGNO}, ventana ampliada):")
    peor = 0.0
    for etiqueta, (vecinos, d1) in parches.items():
        porcentajes = cambios_de_signo(vecinos, d1)[:, 4:]
        peor = max(peor, porcentajes.max())
        lineas.append(f"    {etiqueta:<8} de {porcentajes.min():.2f} a {porcentajes.max():.2f}")
    lineas.append(f"    máximo: {peor:.2f}")
    lineas.append("")
    return filas


# ---------------------------------------------------------------------------------------
#   2. PRECISIÓN
# ---------------------------------------------------------------------------------------
def en_float32(config, vecinos):
    """Las mismas vecinas, con los desplazamientos calculados en float32 a partir de las posiciones en float32"""
    posiciones = config.posiciones.astype(np.float32)
    caja = config.caja.astype(np.float32)
    j = np.where(vecinos.mascara, vecinos.indices, 0)            # en los huecos, una partícula cualquiera
    desplazamientos = imagen_minima(posiciones[j] - posiciones[:, None, :], caja)
    desplazamientos = desplazamientos * vecinos.mascara[:, :, None]     # 0 en los huecos, como en Vecinos
    return con_desplazamientos(vecinos, desplazamientos.astype(np.float32))


def resumen(h):
    """Medias y desviaciones de los 7 valores tras el logaritmo, (2, 7)"""
    fila = mh.resumir_valores(mh.log_con_signo(h))
    medias = []
    desviaciones = []
    for i in range(mh.N_HU):
        medias.append(fila[f"hu{i + 1}_media"])
        desviaciones.append(fila[f"hu{i + 1}_std"])
    return np.array([medias, desviaciones])


def precision_clase(config, vecinos, d1):
    """Invariantes en float64, float32, longdouble y sin centrar (float32) de un frame"""
    h64 = invariantes(vecinos, d1)
    vecinos32 = en_float32(config, vecinos)
    h32 = invariantes(vecinos32, d1)
    h_largo = invariantes(con_desplazamientos(vecinos, vecinos.desplazamientos.astype(np.longdouble)), d1)
    h_sin_centrar = momentos_sin_centrar(mh.imagenes_parche(vecinos32, d1))
    return h64, h32.astype(np.float64), h_largo, h_sin_centrar.astype(np.float64)


def analizar_precision(configs, parches, lineas):
    """Tabla de la decisión 3 y el resto de cifras de precisión"""
    filas = []
    menor = np.inf
    peor_media = 0.0
    peor_std = 0.0
    peor_signo = 0.0
    peor_signo_sin_centrar = 0.0
    lineas.append("2. Precisión (último frame de un fichero por clase; percentil 99 del error absoluto por partícula;\n"
                  "   en float32, las posiciones y los desplazamientos)")
    cabecera = f"  {'clase':<8}  {'':<28}"
    for i in range(2, mh.N_HU):
        cabecera += f"  {f'phi{i + 1}':>8}"
    lineas.append(cabecera)
    for etiqueta, config in configs.items():
        vecinos, d1 = parches[etiqueta]
        h64, h32, h_largo, h_sin_centrar = precision_clase(config, vecinos, d1)
        mediana = np.median(np.abs(h64), axis=0)
        error32 = np.percentile(np.abs(h32 - h64), 99, axis=0)
        error64 = np.abs(h64 - h_largo).astype(np.float64)
        error64_p99 = np.percentile(error64, 99, axis=0)
        error64_mediana = np.median(error64, axis=0)
        signo = 100 * np.mean(np.sign(h32) != np.sign(h64), axis=0)
        signo_sin_centrar = 100 * np.mean(np.sign(h_sin_centrar) != np.sign(h64), axis=0)
        diferencia = np.abs(resumen(h32) - resumen(h64))

        menor = min(menor, np.abs(h64).min())
        peor_media = max(peor_media, diferencia[0].max())
        peor_std = max(peor_std, diferencia[1].max())
        peor_signo = max(peor_signo, signo.max())
        peor_signo_sin_centrar = max(peor_signo_sin_centrar, signo_sin_centrar.max())

        for nombre, valores in (("mediana de abs(phi)", mediana), ("error de float32", error32),
                                ("error de float64 (longdouble)", error64_p99),
                                ("ídem, mediana", error64_mediana)):
            linea = f"  {etiqueta:<8}  {nombre:<28}"
            for i in range(2, mh.N_HU):
                linea += f"  {valores[i]:8.0e}"
            lineas.append(linea)
        for i in range(mh.N_HU):
            filas.append({
                "etiqueta": etiqueta,
                "invariante": f"phi{i + 1}",
                "mediana_abs": float(mediana[i]),
                "error_float32_p99": float(error32[i]),
                "error_float64_p99": float(error64_p99[i]),
                "error_float64_mediana": float(error64_mediana[i]),
                "cambian_signo_float32_porcentaje": float(signo[i]),
                "cambian_signo_sin_centrar_porcentaje": float(signo_sin_centrar[i]),
                "diferencia_media": float(diferencia[0, i]),
                "diferencia_std": float(diferencia[1, i]),
            })
    lineas.append(f"  menor abs(phi) en float64: {menor:.1e} (epsilon = {mh.EPSILON:.0e})")
    lineas.append(f"  mayor diferencia entre float32 y float64 en las características: media {peor_media:.4f}, "
                  f"desviación {peor_std:.4f}")
    lineas.append(f"  % máximo de partículas que cambian de signo en float32: momentos centrados "
                  f"{peor_signo:.3f}, sin centrar {peor_signo_sin_centrar:.3f}")
    lineas.append("")
    return filas


def main():
    """Hace las dos comprobaciones y guarda las tablas"""
    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    configs = {}
    parches = {}
    for etiqueta, nombre in FICHEROS.items():
        configs[etiqueta] = leer_ultimo(nombre)
        parches[etiqueta] = parche(configs[etiqueta])

    lineas = []
    filas_giro = analizar_giro(parches, lineas)
    filas_precision = analizar_precision(configs, parches, lineas)
    texto = "\n".join(lineas)
    print(texto)
    (CARPETA_SALIDA / "validar_hu.txt").write_text(texto + "\n", encoding="utf-8")
    mt.guardar_csv(CARPETA_SALIDA / "validar_hu_giro.csv", filas_giro)
    mt.guardar_csv(CARPETA_SALIDA / "validar_hu_precision.csv", filas_precision)
    print(f"Guardado en {CARPETA_SALIDA}")


if __name__ == "__main__":
    main()
