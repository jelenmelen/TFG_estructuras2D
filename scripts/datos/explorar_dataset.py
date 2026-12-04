"""
INVENTARIO DEL CONJUNTO DE DATOS

Para cada fichero .nc muestra su clase, presión, temperatura, serie, número de frames y número de partículas,
y al final un resumen por clase.

USO (desde la carpeta raíz):    python scripts/datos/explorar_dataset.py
Guarda la tabla en:     resultados/datos/inventario.csv
Guarda el resumen en:   resultados/datos/inventario_resumen.txt
"""

import csv
from pathlib import Path

from estructuras2d.lectura import SERIES_CORREGIDAS, leer_frames, listar_ficheros


RAIZ = Path(__file__).resolve().parents[2]
CARPETA_DATOS = RAIZ / "datos" / "HSSS_2D"
SALIDA = RAIZ / "resultados" / "datos" / "inventario.csv"
SALIDA_RESUMEN = RAIZ / "resultados" / "datos" / "inventario_resumen.txt"


def nota_series_corregidas(lineas):
    """Añade una nota con las series de SERIES_CORREGIDAS (nada si está vacío)
        La presión real sale del nombre de la serie de destino, p. ej. HEX-p60 -> p = 60"""
    if not SERIES_CORREGIDAS:
        return
    lineas.append("Series corregidas (SERIES_CORREGIDAS en lectura.py, ver docs/DECISIONES.md, apartado 8):")
    for origen, destino in SERIES_CORREGIDAS.items():
        presion_real = destino.split("-p")[-1]
        lineas.append(f"  {origen} -> {destino}: se simuló en realidad a p = {presion_real}; "
                      f"la presión sigue siendo la del nombre")
    lineas.append("")


def main():
    """Recorre los ficheros y guarda la tabla y el resumen"""
    # una fila por fichero
    filas = []
    for info in listar_ficheros(CARPETA_DATOS):
        frames = leer_frames(info.ruta)
        fila = {
            "fichero": info.ruta.name,
            "etiqueta": info.etiqueta,
            "presion": info.presion,
            "temperatura": info.temperatura,
            "serie": info.serie,
            "n_frames": len(frames),
            "n_particulas": frames[0].n_particulas,
        }
        filas.append(fila)
        print(f"{fila['fichero']:45} {fila['etiqueta']:7} serie={fila['serie']:10} "
              f"frames={fila['n_frames']:3} N={fila['n_particulas']}")

    # guardar la tabla
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    with open(SALIDA, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        escritor.writeheader()
        escritor.writerows(filas)

    # resumen por clase: ficheros, frames y series
    resumen = {}
    todas_series = set()
    total_frames = 0
    for fila in filas:
        etiqueta = fila["etiqueta"]
        if etiqueta not in resumen:
            resumen[etiqueta] = {"ficheros": 0, "frames": 0, "series": set()}
        resumen[etiqueta]["ficheros"] += 1
        resumen[etiqueta]["frames"] += fila["n_frames"]
        resumen[etiqueta]["series"].add(fila["serie"])
        todas_series.add(fila["serie"])
        total_frames += fila["n_frames"]

    lineas = []
    lineas.append("Resumen por clase:")
    for etiqueta in sorted(resumen):
        r = resumen[etiqueta]
        series = ", ".join(sorted(r["series"]))
        lineas.append(f"  {etiqueta:7} ficheros={r['ficheros']:3} frames={r['frames']:5} "
                      f"series={len(r['series'])} ({series})")
    lineas.append("")
    nota_series_corregidas(lineas)
    lineas.append(f"Total: {len(filas)} ficheros, {total_frames} frames, {len(todas_series)} series")

    texto = "\n".join(lineas)
    print()
    print(texto)
    SALIDA_RESUMEN.write_text(texto + "\n", encoding="utf-8")
    print(f"Tabla guardada en {SALIDA}")
    print(f"Resumen guardado en {SALIDA_RESUMEN}")


if __name__ == "__main__":
    main()
