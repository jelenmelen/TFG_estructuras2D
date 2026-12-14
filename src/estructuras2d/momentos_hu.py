"""
MOMENTOS DE HU DE UN PARCHE ALREDEDOR DE CADA PARTÍCULA

Para cada partícula j:
    1. se toman las partículas a menos de R = 2.5 * d1 de ella (el parche)
    2. se dibujan en una imagen de P x P píxeles, con una gaussiana de anchura 0.35 * d1 en cada una.
       La imagen cubre [-(R + 3*sigma), R + 3*sigma] en cada eje, para no cortar las gaussianas del borde
    3. se calculan los momentos de la imagen y los 7 invariantes de Hu
    4. se aplica el logaritmo con signo: -signo(h) * log10(|h| + epsilon)

Cada configuración se resume con la media y la desviación típica de los 7 valores: 14 columnas en la matriz.

Las imágenes ocupan mucho (N x P x P), así que se pueden calcular por lotes de partículas (valores_hu, lote):
con M ≈ 25 vecinas y P = 32, unos 40 kB por partícula en float64 (un lote de 65 536 partículas, unos 2,5 GB).

Se ejecuta en: CPU y GPU (las funciones reciben xp = numpy o cupy).
"""

from dataclasses import replace

import numpy as np

RADIO_PARCHE = 2.5      # R, en unidades de d1
SIGMA = 0.35            # anchura de la gaussiana, en unidades de d1
MARGEN = 3              # la ventana llega hasta R + MARGEN * sigma
PIXELES = 32            # P: la imagen es de P x P
EPSILON = 1e-30         # evita log10(0)
N_HU = 7
TOLERANCIA_RADIO = 1e-5     # margen relativo: en el borde, el redondeo puede dar una distancia algo mayor que R


def _comprobar_radio(vecinos, radio, xp):
    """Error si hay vecinas a más del radio del parche (con el margen TOLERANCIA_RADIO)"""
    if bool(xp.any(vecinos.distancias > radio * (1 + TOLERANCIA_RADIO))):
        raise ValueError(f"Hay vecinas a más de {radio:.3f}: hay que buscarlas con radio radio_parche * d1")


def sigma_en_pixeles(radio_parche=RADIO_PARCHE, pixeles=PIXELES, sigma=SIGMA, margen=MARGEN):
    """Anchura de la gaussiana en píxeles, sigma / lado del píxel, con la ventana [-(R + margen*sigma), R + margen*sigma]
        No depende de d1, porque todo va en unidades de d1. Por debajo de 1 la gaussiana queda mal muestreada"""
    lado = 2 * (radio_parche + margen * sigma) / pixeles
    return sigma / lado


def imagenes_parche(vecinos, d1, radio_parche=RADIO_PARCHE, sigma=SIGMA, margen=MARGEN, pixeles=PIXELES,
                    comprobar=True, xp=np):
    """Imagen del parche de cada partícula: array (N, P, P), con la y en las filas y la x en las columnas
        vecinos: resultado de una búsqueda por radio con rc = radio_parche * d1.
        No valen las vecinas de psi_k, que se buscan con un radio menor (1.3 * d1).
        radio_parche y sigma van en unidades de d1, y margen en unidades de sigma.
        comprobar: error si hay vecinas más lejanas que el radio (con un margen, TOLERANCIA_RADIO).
        En la GPU obliga a esperar al resultado, así que se puede desactivar para medir tiempos

        La gaussiana en 2D es el producto de una en x y otra en y, así que la imagen es un producto de matrices
        """
    desplazamientos = vecinos.desplazamientos       # (N, M, 2)
    tipo = desplazamientos.dtype
    d1 = float(d1)
    radio = radio_parche * d1
    if comprobar:
        _comprobar_radio(vecinos, radio, xp)
    ancho = sigma * d1
    borde = radio + margen * ancho
    lado = 2 * borde / pixeles

    centros = -borde + (xp.arange(pixeles, dtype=tipo) + 0.5) * lado     # centro de cada píxel, (P,)
    dx = centros - desplazamientos[:, :, 0, None]                        # (N, M, P)
    dy = centros - desplazamientos[:, :, 1, None]
    gx = xp.exp(-dx**2 / (2 * ancho**2))
    gy = xp.exp(-dy**2 / (2 * ancho**2))
    gx = gx * vecinos.mascara[:, :, None]                                # los huecos no se dibujan
    imagenes = xp.matmul(gy.transpose(0, 2, 1), gx)                      # (N, P, P)

    # la propia partícula, en el centro
    g0 = xp.exp(-centros**2 / (2 * ancho**2))
    return imagenes + xp.outer(g0, g0)


def _potencias(c, xp):
    """Potencias 0, 1, 2 y 3 de las coordenadas: (N, P) -> (N, 4, P)"""
    c2 = c * c
    c3 = c2 * c
    return xp.stack((xp.ones_like(c), c, c2, c3), axis=1)


def momentos_hu(imagenes, xp=np):
    """Los 7 invariantes de Hu de cada imagen: (N, P, P) -> (N, 7)
        Los momentos centrales se calculan con las coordenadas ya centradas: en float32 el error es
        menor que si se obtienen a partir de los momentos sin centrar."""
    pixeles = imagenes.shape[-1]
    tipo = imagenes.dtype
    c = xp.arange(pixeles, dtype=tipo)          # coordenada de cada píxel

    # centroide de cada imagen
    m00 = imagenes.sum(axis=(1, 2))
    xc = xp.matmul(imagenes.sum(axis=1), c) / m00
    yc = xp.matmul(imagenes.sum(axis=2), c) / m00

    # momentos centrales: mu[:, q, p] = suma de x^p * y^q * imagen
    potencias_x = _potencias(c - xc[:, None], xp)
    potencias_y = _potencias(c - yc[:, None], xp)
    parcial = xp.matmul(potencias_y, imagenes)
    mu = xp.matmul(parcial, potencias_x.transpose(0, 2, 1))

    # momentos normalizados: eta_pq = mu_pq / m00^(1 + (p + q) / 2)
    norma2 = m00**2
    norma3 = m00**2.5
    n20 = mu[:, 0, 2] / norma2
    n02 = mu[:, 2, 0] / norma2
    n11 = mu[:, 1, 1] / norma2
    n30 = mu[:, 0, 3] / norma3
    n03 = mu[:, 3, 0] / norma3
    n21 = mu[:, 1, 2] / norma3
    n12 = mu[:, 2, 1] / norma3

    # combinaciones que se repiten en las fórmulas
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
    return xp.stack((h1, h2, h3, h4, h5, h6, h7), axis=1)


def log_con_signo(h, xp=np):
    """-signo(h) * log10(|h| + epsilon): los valores abarcan muchos órdenes de magnitud"""
    return -xp.sign(h) * xp.log10(xp.abs(h) + EPSILON)


def resumir_valores(valores, xp=np):
    """Media y desviación típica de los 7 valores (N, 7) de una configuración, ya con el logaritmo
        Devuelve un diccionario con el nombre de cada columna: {"hu1_media": ..., "hu1_std": ..., ...}"""
    medias = xp.mean(valores, axis=0)
    desviaciones = xp.std(valores, axis=0)
    medias, desviaciones = xp.stack((medias, desviaciones)).tolist()    # se pasan a la CPU una sola vez

    fila = {}
    for i in range(N_HU):
        fila[f"hu{i + 1}_media"] = medias[i]
        fila[f"hu{i + 1}_std"] = desviaciones[i]
    return fila


def filas_lote(vecinos, inicio, fin):
    """Vecinos con solo las filas inicio..fin-1 (vistas: no se copian los datos)"""
    return replace(vecinos, indices=vecinos.indices[inicio:fin], desplazamientos=vecinos.desplazamientos[inicio:fin],
                   distancias=vecinos.distancias[inicio:fin], mascara=vecinos.mascara[inicio:fin])


def valores_hu(vecinos, d1, radio_parche=RADIO_PARCHE, sigma=SIGMA, margen=MARGEN, pixeles=PIXELES, comprobar=True,
               lote=None, xp=np):
    """Los 7 invariantes de cada partícula ya con el logaritmo con signo: (N, 7)
        Se calculan por lotes de lote partículas, para que las imágenes de todas no estén a la vez en memoria
        (None: todas de una vez). El resultado no depende del lote, salvo redondeo.
        vecinos y los demás parámetros, como en imagenes_parche"""
    n = vecinos.mascara.shape[0]
    if lote is None:
        lote = max(n, 1)
    if lote < 1:
        raise ValueError(f"lote = {lote} no vale: debe ser al menos 1 (o None)")
    if comprobar:
        _comprobar_radio(vecinos, radio_parche * float(d1), xp)     # una sola vez, no en cada lote

    valores = xp.empty((n, N_HU), dtype=vecinos.desplazamientos.dtype)
    for inicio in range(0, n, lote):
        fin = min(inicio + lote, n)
        parte = filas_lote(vecinos, inicio, fin)
        imagenes = imagenes_parche(parte, d1, radio_parche, sigma, margen, pixeles, comprobar=False, xp=xp)
        invariantes = momentos_hu(imagenes, xp)
        valores[inicio:fin] = log_con_signo(invariantes, xp)
    return valores


def resumir_hu(vecinos, d1, radio_parche=RADIO_PARCHE, sigma=SIGMA, margen=MARGEN, pixeles=PIXELES, comprobar=True,
               lote=None, xp=np):
    """Resumen de una configuración: las 14 columnas de los momentos de Hu
        vecinos y los demás parámetros, como en imagenes_parche
        lote: nº de partículas por lote (ver valores_hu)"""
    valores = valores_hu(vecinos, d1, radio_parche, sigma, margen, pixeles, comprobar, lote, xp)
    return resumir_valores(valores, xp)
