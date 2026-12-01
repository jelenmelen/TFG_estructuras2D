"""
BÚSQUEDA DE VECINOS EN CPU


Criterio de vecindad del TFG -------------> RADIO DE CORTE RELATIVO
    Las vecinas de una partícula son todas las que están a menos de rc, con rc = 1.3 * d1
    (d1 = distancia media a la vecina más próxima en ese frame)


También se implementa el criterio de número fijo de vecinas (las nj más cercanas).
Se usa para calcular d1 y para la comparación de criterios de la memoria

Formas de buscar vecinas, de más sencilla a más elaborada:
  1) bucles de Python:          la más sencilla, solo para comparar tiempos (coste N^2)
  2) fuerza bruta (NumPy):      calcula todas las distancias (coste N^2)
  3) listas de celdas (NumPy):  solo mira las celdas de alrededor (coste N)
  4) árbol k-d (SciPy):         cKDTree, con uno o varios hilos (coste N log N)

Todas devuelven un objeto Vecinos con varias tablas de N filas y M columnas (índices, desplazamientos, distancias y máscara).
En la de índices, la fila i guarda los nºs de vecinas de la partícula i. Como cada partícula puede tener un número distinto de vecinas, M es el máximo, y en las filas con menos vecinas los huecos
se rellenan con -1 (no corresponden a ninguna partícula). La máscara indica qué huecos tienen una vecina (True) y cuáles no (False)

Se ejecuta en: CPU.
"""


from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .periodicidad import imagen_minima

FACTOR_RC = 1.3         # rc = FACTOR_RC * d1, el criterio del TFG
TIPO = np.float64       # tipo de los desplazamientos y las distancias


@dataclass
class Vecinos:
    """Vecinas de cada partícula, en tablas de N filas y M columnas (ver arriba)"""
    indices: np.ndarray          # (N, M)    número de cada vecina; -1 en los huecos que sobran
    desplazamientos: np.ndarray  # (N, M, 2) vector de la partícula i a su vecina (imagen mínima); 0 en los huecos
    distancias: np.ndarray       # (N, M)    módulo/longitud de ese vector; 0 en los huecos
    mascara: np.ndarray          # (N, M)    True si el hueco tiene una vecina, False si sobra

    @property
    def n_vecinas(self):
        """Número de vecinas de cada partícula, (N,)."""
        return self.mascara.sum(axis=1)


# ---------------------------------------------------------------------------------
#   CONSTRUCCIÓN DEL RESULTADO (la usan todas las funciones de búsqueda)
# ---------------------------------------------------------------------------------
def _desde_parejas(i, j, posiciones, caja):
    """Crea el objeto Vecinos a partir de dos arrays de parejas (i,j) donde j es vecina de i

        1. Calcula el desplazamiento y la distancia de cada pareja (i,j) usando imagen mínima
        2. Coloca cada pareja en la fila de su partícula i, en la primera columna libre
           Las casillas que sobren se quedan "vacías":
                - en indices se pone -1
                - en desplazamientos y distancias se pone 0
                - en mascara se pone False
    """
    n = len(posiciones)

    # 1. desplazamiento y distancia de cada pareja (P,2) y (P,)
    d = imagen_minima(posiciones[j] - posiciones[i], caja)
    r = np.linalg.norm(d, axis=-1)

    # 2. columna de cada pareja dentro de su fila
    orden = np.argsort(i, kind="stable")        # parejas agrupadas por partícula
                                                # "stable" mantiene el orden original dentro de cada una
    i = i[orden]
    j = j[orden]
    d = d[orden]
    r = r[orden]
    conteo = np.bincount(i, minlength=n)        # nº de vecinas de cada partícula
    inicio = np.cumsum(conteo) - conteo         # posición de la primera pareja de cada partícula en los arrays ordenados
    columna = np.arange(len(i)) - inicio[i]     # col0 para la 1ª vecina, col1 para la 2ª, etc.

    m = max(int(conteo.max()), 1)               # M: nº máximo de vecinas (al menos 1 columna para que no sea vacío)
    indices = np.full((n, m), -1, dtype=np.int64)
    desplazamientos = np.zeros((n, m, 2), dtype=TIPO)
    distancias = np.zeros((n, m), dtype=TIPO)
    mascara = np.zeros((n, m), dtype=bool)

    indices[i, columna] = j
    desplazamientos[i, columna] = d
    distancias[i, columna] = r
    mascara[i, columna] = True
    return Vecinos(indices, desplazamientos, distancias, mascara)


def _distancias2(posiciones, caja, i0, i1):
    """Distancias al cuadrado de las partículas i0..i1-1 a todas las demás (i1-i0, N)
       Se calcula por bloques de filas para no crear de golpe una matriz N x N entera."""
    d = imagen_minima(posiciones[None, :, :] - posiciones[i0:i1, None, :], caja)
    r2 = d[:, :, 0]**2 + d[:, :, 1]**2
    filas = np.arange(i1 - i0)
    r2[filas, filas + i0] = np.inf      # una partícula no es vecina de sí misma
    return r2


# ---------------------------------------------------------------------------------
#   BÚSQUEDA CON RADIO DE CORTE     (criterio del TFG)
# ---------------------------------------------------------------------------------
# las 4 formas --> radio_bucles, radio_fuerza_bruta, radio_celdas, radio_kdtree
def radio_bucles(posiciones, caja, rc):
    """Vecinas a menos de rc recorriendo todas las parejas con dos bucles de Python"""
    n = len(posiciones)
    i_lista = []
    j_lista = []
    for i in range(n):
        for j in range(n):
            if j == i:          # una partícula no es vecina de sí misma
                continue
            d = imagen_minima(posiciones[j] - posiciones[i], caja)
            if d[0]**2 + d[1]**2 < rc*rc:
                i_lista.append(i)
                j_lista.append(j)
    i = np.array(i_lista, dtype=np.int64)
    j = np.array(j_lista, dtype=np.int64)
    return _desde_parejas(i, j, posiciones, caja)


def radio_fuerza_bruta(posiciones, caja, rc, bloque=512):
    """Vecinas a menos de rc calculando todas las distancias con NumPy."""
    n = len(posiciones)
    i_bloques = []
    j_bloques = []
    for i0 in range(0, n, bloque):
        i1 = min(i0 + bloque, n)
        r2 = _distancias2(posiciones, caja, i0, i1)
        filas, columnas = np.nonzero(r2 < rc * rc)      # parejas (fila, columna) a menos de rc
        i_bloques.append(filas + i0)                    # la fila 0 del bloque es la partícula i0
        j_bloques.append(columnas)
    i = np.concatenate(i_bloques)
    j = np.concatenate(j_bloques)
    return _desde_parejas(i, j, posiciones, caja)


def radio_celdas(posiciones, caja, rc):
    """Vecinas a menos de rc con listas de celdas: es la misma idea que usará el kernel de la GPU

       La caja se divide en celdas de lado >= rc, así las vecinas de una partícula solo pueden estar en su celda
       o en las 8 de alrededor, y no hace falta mirar el resto."""
    n = len(posiciones)

    # 1) dividir la caja en celdas
    n_celdas = np.floor(caja / rc).astype(np.int64)
    if np.any(n_celdas < 3):
        raise ValueError("La caja es demasiado pequeña para listas de celdas (menos de 3 celdas por lado)")
    lado = caja / n_celdas          # lado real de cada celda en x e y

    # 2) en qué celda está cada partícula
    cx = (posiciones[:, 0] / lado[0]).astype(np.int64)
    cy = (posiciones[:, 1] / lado[1]).astype(np.int64)
    cx = np.minimum(cx, n_celdas[0] - 1)        # por redondeo podría salir una celda de más
    cy = np.minimum(cy, n_celdas[1] - 1)
    celda = cx + cy * n_celdas[0]   # nº de celda (único)

    # 3) tabla de celdas: fila c = partículas que hay en la celda c
    total = int(n_celdas[0] * n_celdas[1])
    orden = np.argsort(celda, kind="stable")                            # partículas agrupadas por celda
    conteo = np.bincount(celda, minlength=total)
    inicio = np.cumsum(conteo) - conteo
    columna = np.arange(n) - inicio[celda[orden]]
    tabla = np.full((total, int(conteo.max())), -1, dtype=np.int64)     # -1 en los huecos
    tabla[celda[orden], columna] = orden

    # 4) buscar vecinas en las 9 celdas de alrededor    (incluida la propia, donde también puede haber vecinas)
    # son solo 9 vueltas: en cada una se procesan todas las partículas a la vez con NumPy
    i_bloques = []
    j_bloques = []
    todas = np.arange(n)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            vx = (cx + dx) % n_celdas[0]                # celda vecina, con periodicidad (%)
            vy = (cy + dy) % n_celdas[1]
            candidatas = tabla[vx + vy * n_celdas[0]]   # (N, máximo por celda): partículas de esa celda vecina
            hay = candidatas >= 0                       # False en los huecos (-1)
            candidatas_validas = np.where(hay, candidatas, 0)   # en los huecos se pone la 0, que luego se descarta
            d = posiciones[candidatas_validas] - posiciones[:, None, :]
            d = imagen_minima(d, caja)
            r2 = d[:, :, 0] ** 2 + d[:, :, 1] ** 2

            vecina = hay & (r2 < rc * rc) & (candidatas != todas[:, None])
            filas, columnas = np.nonzero(vecina)        # True donde hay una vecina | fila = partícula que busca vecinas
                                                        #                           | columna = hueco de la celda donde está la vecina
            i_bloques.append(filas)                     # la partícula
            j_bloques.append(candidatas[filas, columnas])   # el nº de su vecina (lo que hay en el hueco)

    # 5) juntar las parejas de las 9 vueltas y crear el resultado
    i = np.concatenate(i_bloques)
    j = np.concatenate(j_bloques)
    return _desde_parejas(i, j, posiciones, caja)


def crear_arbol(posiciones, caja):
    """Árbol k-d de las posiciones, para usar el mismo en varias búsquedas
        boxsize hace que la caja sea periódica"""
    return cKDTree(posiciones, boxsize=caja)


def radio_kdtree(posiciones, caja, rc, hilos=1, arbol=None):
    """Vecinas a menos de rc con cKDTree
        hilos=-1 usa todos los núcleos de la CPU
        arbol: el de crear_arbol con las mismas posiciones; si no se da, se construye"""
    n = len(posiciones)
    if arbol is None:
        arbol = crear_arbol(posiciones, caja)
    margen = rc * (1 + 1e-9)                                           # cKDTree incluye r = rc: se busca con un poco más
                                                                       # y después se filtra con r < rc, como en los otros métodos
    listas = arbol.query_ball_point(posiciones, margen, workers=hilos) # una lista de vecinas por partícula
    conteo = np.fromiter(map(len, listas), dtype=np.int64, count=n)    # cuántas tiene cada una
    i = np.repeat(np.arange(n), conteo)                                # la partícula i se repite tantas veces como vecinas tenga
    j = np.concatenate(listas).astype(np.int64)
    d = imagen_minima(posiciones[j] - posiciones[i], caja)
    r2 = d[:, 0]**2 + d[:, 1]**2
    vecina = (i != j) & (r2 < rc * rc)                                 # la búsqueda incluye a la propia partícula: se quita
    return _desde_parejas(i[vecina], j[vecina], posiciones, caja)


# ---------------------------------------------------------------------------------
#   BÚSQUEDA CON NÚMERO FIJO DE VECINAS (para calcular d1 y comparar criterios)
# ---------------------------------------------------------------------------------
# fijas_fuerza_bruta, fijas_kdtree
def _comprobar_nj(n, nj):
    """Cada partícula tiene como mucho n - 1 vecinas posibles"""
    if nj < 1 or nj > n - 1:
        raise ValueError(f"nj = {nj} no vale: con {n} partículas debe estar entre 1 y {n - 1}")


def fijas_fuerza_bruta(posiciones, caja, nj, bloque=512):
    """Las nj vecinas más cercanas, calculando todas las distancias con NumPy"""
    n = len(posiciones)
    _comprobar_nj(n, nj)
    j = np.zeros((n, nj), dtype=np.int64)
    for i0 in range(0, n, bloque):
        i1 = min(i0 + bloque, n)
        r2 = _distancias2(posiciones, caja, i0, i1)
        j[i0:i1] = np.argsort(r2, axis=1)[:, :nj]       # las nj más cercanas de cada fila
    i = np.repeat(np.arange(n), nj)                     # 0,0,0,0, 1,1,1,1, ... (nj veces cada una)
    return _desde_parejas(i, j.ravel(), posiciones, caja)


def fijas_kdtree(posiciones, caja, nj, hilos=1, arbol=None):
    """Las nj vecinas más cercanas con cKDTree (arbol, como en radio_kdtree)"""
    n = len(posiciones)
    _comprobar_nj(n, nj)
    if arbol is None:
        arbol = crear_arbol(posiciones, caja)
    _, j = arbol.query(posiciones, k=nj + 1, workers=hilos)     # solo se usan los índices j
                                                                # nj+1 porque entre ellas está ella misma
    propia = j == np.arange(n)[:, None]                         # True donde aparece la propia partícula
    falta = ~propia.any(axis=1)                                 # si varias coinciden en el mismo punto, puede no salir
    propia[falta, -1] = True                                    # entonces sobra la última (la más lejana)
    j = j[~propia].reshape(n, nj)
    i = np.repeat(np.arange(n), nj)
    return _desde_parejas(i, j.ravel(), posiciones, caja)


# ---------------------------------------------------------------------------------
#   CÁLCULO DE rc = 1.3 * d1 (no es otro criterio: da el valor de rc)
# ---------------------------------------------------------------------------------
# distancia_primera_vecina, radio_relativo
def distancia_primera_vecina(posiciones, caja, hilos=1, arbol=None):
    """d1: distancia media a la vecina más próxima en el frame (arbol, como en radio_kdtree)"""
    vecinos = fijas_kdtree(posiciones, caja, 1, hilos, arbol)
    return float(vecinos.distancias.mean())


def radio_relativo(posiciones, caja, factor=FACTOR_RC, hilos=1):
    """rc = factor * d1 (por defecto FACTOR_RC * d1)"""
    return factor * distancia_primera_vecina(posiciones, caja, hilos)
