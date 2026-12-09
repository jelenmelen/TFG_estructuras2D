"""
Genera la matriz de características en CPU: una fila por frame de todos los ficheros

USO (desde la carpeta raíz):    python scripts/matriz/generar_matriz.py
Se guarda en resultados/matriz/cpu/:
    matriz.csv              información y 26 características de cada frame
    matriz_tiempos.csv      tiempo de cada etapa, por frame
    matriz_parametros.json  parámetros del cálculo y entorno
    matriz_resumen.txt      lo que se imprime
"""

from pathlib import Path

from estructuras2d import matriz as mt
from estructuras2d.lectura import listar_ficheros


RAIZ = Path(__file__).resolve().parents[2]
CARPETA_DATOS = RAIZ / "datos" / "HSSS_2D"
CARPETA_SALIDA = RAIZ / "resultados" / "matriz" / "cpu"


def main():
    """Calcula la matriz y guarda las tablas, los parámetros y el resumen"""
    filas, tiempos, t_lectura = mt.generar_matriz(listar_ficheros(CARPETA_DATOS))

    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    mt.guardar_csv(CARPETA_SALIDA / "matriz.csv", filas)
    mt.guardar_csv(CARPETA_SALIDA / "matriz_tiempos.csv", tiempos)
    mt.guardar_parametros(CARPETA_SALIDA / "matriz_parametros.json", len(filas), t_lectura)

    texto = mt.texto_resumen(filas, tiempos, t_lectura)
    print(texto)
    (CARPETA_SALIDA / "matriz_resumen.txt").write_text(texto + "\n", encoding="utf-8")
    print(f"\nGuardado en {CARPETA_SALIDA}")


if __name__ == "__main__":
    main()
