"""
Comprueba el entorno de GPU en Ladón: que CuPy ve la GPU, que un producto de matrices da lo mismo que en NumPy y
que un kernel propio (RawKernel) compila y da el resultado correcto.

Sirve, por ejemplo, para comprobar que todo sigue funcionando después de un mantenimiento del clúster.

USO (desde la carpeta raíz, en un nodo de GPU):    sbatch slurm/comprobar_entorno_gpu.slurm
Lo que se imprime va a slurm/salidas/comprobar_entorno_gpu_<trabajo>.out
"""

import cupy as cp
import numpy as np

# 1. qué GPU y qué CUDA ve CuPy
prop = cp.cuda.runtime.getDeviceProperties(0)
print("GPU:", prop["name"].decode())
print("Capacidad de cómputo:", prop["major"], prop["minor"])
print("CUDA runtime:", cp.cuda.runtime.runtimeGetVersion())
print("Driver:", cp.cuda.runtime.driverGetVersion())
print("CuPy:", cp.__version__)

# 2. un producto de matrices, comparado con el de NumPy
a = cp.random.rand(1000, 1000, dtype=cp.float64)
b = cp.random.rand(1000, 1000, dtype=cp.float64)
c = cp.matmul(a, b)
c_numpy = np.matmul(cp.asnumpy(a), cp.asnumpy(b))
print("matmul correcto:", bool(np.allclose(cp.asnumpy(c), c_numpy)))

# 3. un kernel propio mínimo (RawKernel): suma dos vectores
codigo = r'''
extern "C" __global__
void sumar(const double* x, const double* y, double* z, int n)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) {
        z[i] = x[i] + y[i];
    }
}
'''
sumar = cp.RawKernel(codigo, "sumar")
n = 1000
x = cp.arange(n, dtype=cp.float64)
y = cp.ones(n, dtype=cp.float64)
z = cp.zeros(n, dtype=cp.float64)
bloques = (n + 255) // 256
sumar((bloques,), (256,), (x, y, z, cp.int32(n)))
print("RawKernel correcto:", bool(cp.allclose(z, x + y)))
