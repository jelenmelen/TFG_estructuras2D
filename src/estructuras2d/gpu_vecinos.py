"""
BÚSQUEDA DE VECINOS EN GPU

Es la versión de GPU de radio_celdas, distancia_primera_vecina y radio_relativo de vecinos.py, con los mismos
nombres y los mismos valores. radio_celdas devuelve un objeto Vecinos (indices, desplazamientos, distancias y
mascara) con arrays de CuPy. distancia_minima (solo en GPU) da la distancia de cada partícula a la más próxima.

Listas de celdas
    La caja se divide en celdas de lado >= rc (al menos 3 por lado). Las partículas se ordenan por celda
    (orden, inicio y conteo de cada celda), y un hilo por partícula recorre su celda y las 8 de alrededor.
    Se hacen dos pasadas con el mismo kernel:
        1) contar las vecinas de cada partícula -> M, el máximo
        2) con las tablas (N, M) ya creadas, cada hilo escribe su fila (sin que dos hilos escriban en la misma)

d1 con listas de celdas
    Radio de búsqueda inicial r0 = 2 / sqrt(rho), con rho = N / (Lx * Ly). Con celdas de lado >= r0, toda
    vecina a menos de r0 se encuentra, así que la más próxima encontrada es la verdadera si está a menos de r0.
    Si alguna partícula no tiene ninguna a menos de r0, se dobla r0 y se repite.

Precisión: la de las posiciones (float32 o float64; cualquier otro tipo se pasa a float64).

Se ejecuta en: GPU (CuPy).
"""

import math

import cupy as cp
import numpy as np

from .vecinos import FACTOR_RC, Vecinos

HILOS = 256         # hilos por bloque

# Código CUDA de los kernels. T es float o double
CODIGO = r'''
// celda vecina con periodicidad: (c + d) mod n, también cuando c + d = -1
__device__ int celda_vecina(long long c, int d, int n)
{
    return (int)((c + d + n) % n);
}

// vecinas de cada partícula a menos de rc (r^2 < rc2) en su celda y las 8 de alrededor
// m = 0: solo cuenta; m > 0: además escribe la fila de la partícula en las tablas (N, m)
template<typename T>
__global__ void buscar(const T* pos, const int n, const T lx, const T ly, const int nx, const int ny,
                       const long long* cx, const long long* cy,
                       const long long* orden, const long long* inicio, const long long* conteo,
                       const T rc2, const int m,
                       long long* n_vecinas, long long* indices, T* desplazamientos, T* distancias, bool* mascara)
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const T xi = pos[2 * i];
    const T yi = pos[2 * i + 1];
    long long cuenta = 0;

    for (int ddx = -1; ddx <= 1; ddx++) {
        for (int ddy = -1; ddy <= 1; ddy++) {
            const long long c = celda_vecina(cx[i], ddx, nx) + (long long)celda_vecina(cy[i], ddy, ny) * nx;
            const long long fin = inicio[c] + conteo[c];
            for (long long p = inicio[c]; p < fin; p++) {
                const long long j = orden[p];
                if (j == i) {
                    continue;       // una partícula no es vecina de sí misma
                }
                // desplazamiento con imagen mínima, como en periodicidad.imagen_minima
                T dx = pos[2 * j] - xi;
                T dy = pos[2 * j + 1] - yi;
                dx = dx - lx * rint(dx / lx);
                dy = dy - ly * rint(dy / ly);
                const T r2 = dx * dx + dy * dy;
                if (r2 < rc2) {
                    if (m > 0) {
                        const long long k = (long long)i * m + cuenta;
                        indices[k] = j;
                        desplazamientos[2 * k] = dx;
                        desplazamientos[2 * k + 1] = dy;
                        distancias[k] = sqrt(r2);
                        mascara[k] = true;
                    }
                    cuenta++;
                }
            }
        }
    }
    n_vecinas[i] = cuenta;
}

// menor r^2 de cada partícula a las otras de su celda y las 8 de alrededor
// r2_min entra con el límite (r0^2): si no hay ninguna más cerca, se queda igual
template<typename T>
__global__ void minima(const T* pos, const int n, const T lx, const T ly, const int nx, const int ny,
                       const long long* cx, const long long* cy,
                       const long long* orden, const long long* inicio, const long long* conteo,
                       T* r2_min)
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const T xi = pos[2 * i];
    const T yi = pos[2 * i + 1];
    T mejor = r2_min[i];

    for (int ddx = -1; ddx <= 1; ddx++) {
        for (int ddy = -1; ddy <= 1; ddy++) {
            const long long c = celda_vecina(cx[i], ddx, nx) + (long long)celda_vecina(cy[i], ddy, ny) * nx;
            const long long fin = inicio[c] + conteo[c];
            for (long long p = inicio[c]; p < fin; p++) {
                const long long j = orden[p];
                if (j == i) {
                    continue;       // una partícula no es vecina de sí misma
                }
                T dx = pos[2 * j] - xi;
                T dy = pos[2 * j + 1] - yi;
                dx = dx - lx * rint(dx / lx);
                dy = dy - ly * rint(dy / ly);
                const T r2 = dx * dx + dy * dy;
                if (r2 < mejor) {
                    mejor = r2;
                }
            }
        }
    }
    r2_min[i] = mejor;
}
'''

_KERNELS = {}       # kernels ya compilados, uno por tipo


def _kernels(tipo):
    """Kernels (buscar, minima) compilados para el tipo (np.float32 o np.float64). Se compilan una sola vez.
        --fmad=false: sin multiplicación-suma fusionada, para redondear igual que NumPy en la CPU"""
    nombre = "float"
    if tipo == np.float64:
        nombre = "double"
    if nombre not in _KERNELS:
        buscar = f"buscar<{nombre}>"
        minima = f"minima<{nombre}>"
        modulo = cp.RawModule(code=CODIGO, options=("-std=c++11", "--fmad=false"), name_expressions=(buscar, minima))
        _KERNELS[nombre] = (modulo.get_function(buscar), modulo.get_function(minima))
    return _KERNELS[nombre]


def _preparar(posiciones, caja):
    """Posiciones en la GPU (N, 2), contiguas, en float32 o float64, y caja en la CPU con el mismo tipo.
        posiciones y caja pueden ser de NumPy o de CuPy"""
    pos = cp.asarray(posiciones)
    if pos.dtype != cp.float32:
        pos = pos.astype(cp.float64)
    pos = cp.ascontiguousarray(pos)
    tipo = pos.dtype.type
    caja = np.asarray(cp.asnumpy(caja), dtype=tipo)
    return pos, caja


def _celdas(pos, caja, lado_minimo):
    """Listas de celdas de lado >= lado_minimo, como en vecinos.radio_celdas pero sin la tabla con -1:
        las partículas de la celda c son orden[inicio[c] : inicio[c] + conteo[c]]
        Devuelve (nx, ny, cx, cy, orden, inicio, conteo)"""
    n_celdas = np.floor(caja / lado_minimo).astype(np.int64)
    if np.any(n_celdas < 3):
        raise ValueError("La caja es demasiado pequeña para listas de celdas (menos de 3 celdas por lado)")
    lado = caja / n_celdas
    nx = int(n_celdas[0])
    ny = int(n_celdas[1])

    cx = (pos[:, 0] / lado[0]).astype(cp.int64)
    cy = (pos[:, 1] / lado[1]).astype(cp.int64)
    cx = cp.minimum(cx, nx - 1)         # por redondeo podría salir una celda de más
    cy = cp.minimum(cy, ny - 1)
    celda = cx + cy * nx

    orden = cp.argsort(celda)
    conteo = cp.bincount(celda, minlength=nx * ny)
    inicio = cp.cumsum(conteo) - conteo
    return nx, ny, cx, cy, orden, inicio, conteo


def _lanzar(kernel, pos, caja, celdas, resto):
    """Lanza un kernel con un hilo por partícula. resto: los argumentos que van detrás de las celdas"""
    n = len(pos)
    nx, ny, cx, cy, orden, inicio, conteo = celdas
    bloques = (n + HILOS - 1) // HILOS
    argumentos = (pos, np.int32(n), caja[0], caja[1], np.int32(nx), np.int32(ny), cx, cy, orden, inicio, conteo)
    kernel((bloques,), (HILOS,), argumentos + resto)


# ---------------------------------------------------------------------------------
#   BÚSQUEDA CON RADIO DE CORTE     (criterio del TFG)
# ---------------------------------------------------------------------------------
def radio_celdas(posiciones, caja, rc):
    """Vecinas a menos de rc con listas de celdas en la GPU. Las mismas vecinas que vecinos.radio_celdas
        (el orden dentro de cada fila puede ser otro), con arrays de CuPy: indices int64 y desplazamientos
        y distancias con el tipo de las posiciones. ValueError si no caben 3 celdas por lado"""
    pos, caja = _preparar(posiciones, caja)
    tipo = pos.dtype.type
    n = len(pos)
    rc = tipo(rc)
    celdas = _celdas(pos, caja, rc)
    buscar, _ = _kernels(tipo)

    # 1) contar: tablas con 0 columnas, que el kernel no toca
    n_vecinas = cp.zeros(n, dtype=cp.int64)
    vacias = (cp.empty(0, cp.int64), cp.empty(0, tipo), cp.empty(0, tipo), cp.empty(0, cp.bool_))
    _lanzar(buscar, pos, caja, celdas, (rc * rc, np.int32(0), n_vecinas) + vacias)
    m = max(int(n_vecinas.max()), 1)     # M (al menos 1 columna, como en la CPU)

    # 2) llenar las tablas
    indices = cp.full((n, m), -1, dtype=cp.int64)
    desplazamientos = cp.zeros((n, m, 2), dtype=tipo)
    distancias = cp.zeros((n, m), dtype=tipo)
    mascara = cp.zeros((n, m), dtype=cp.bool_)
    tablas = (indices, desplazamientos, distancias, mascara)
    _lanzar(buscar, pos, caja, celdas, (rc * rc, np.int32(m), n_vecinas) + tablas)
    return Vecinos(indices, desplazamientos, distancias, mascara)


# ---------------------------------------------------------------------------------
#   CÁLCULO DE rc = 1.3 * d1
# ---------------------------------------------------------------------------------
def distancia_minima(posiciones, caja):
    """Distancia de cada partícula a su vecina más próxima, (N,) en la GPU. La misma que
        vecinos.fijas_kdtree(posiciones, caja, 1).distancias[:, 0]
        ValueError si hay menos de 2 partículas o si, al agrandar el radio de búsqueda, ya no caben 3 celdas por lado"""
    pos, caja = _preparar(posiciones, caja)
    tipo = pos.dtype.type
    n = len(pos)
    if n < 2:
        raise ValueError("Hacen falta al menos 2 partículas para calcular la distancia a la más próxima")
    _, minima = _kernels(tipo)

    densidad = n / (float(caja[0]) * float(caja[1]))
    r0 = 2 / math.sqrt(densidad)            # radio inicial, unas dos veces la separación media
    while True:
        celdas = _celdas(pos, caja, r0)     # si ya no caben 3 celdas por lado, ValueError
        limite = tipo(r0) * tipo(r0)
        r2_min = cp.full(n, limite, dtype=tipo)
        _lanzar(minima, pos, caja, celdas, (r2_min,))
        if not bool(cp.any(r2_min >= limite)):
            return cp.sqrt(r2_min)
        r0 = 2 * r0                         # alguna no tiene ninguna a menos de r0: se busca más lejos


def distancia_primera_vecina(posiciones, caja):
    """d1: distancia media a la vecina más próxima en el frame (la media se acumula en float64)"""
    return float(distancia_minima(posiciones, caja).mean(dtype=cp.float64))


def radio_relativo(posiciones, caja, factor=FACTOR_RC):
    """rc = factor * d1 (por defecto FACTOR_RC * d1)"""
    return factor * distancia_primera_vecina(posiciones, caja)
