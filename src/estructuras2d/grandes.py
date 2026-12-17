"""
SISTEMAS GRANDES: BLOQUE 2 (UNAS 520 000 PARTÍCULAS) Y VALIDACIÓN NVT (2,1 MILLONES)

Son sistemas reales, no un mosaico: el frame 0 es una configuración replicada, que después evoluciona (frames 1 a 10).
En el bloque 2 es el último frame del fichero de HSSS_2D con el mismo nombre; en nvt no (DECISIONES, apartado 11).
    - leer_informacion: clase y número de partículas de cada frame de una matriz
    - leer_etiquetas_por_frame: etiqueta independiente de cada frame del bloque 2
    - grupos: los frames 1 a 10 de una matriz, todos juntos y por clase (para resumir los tiempos)
    - resumir_grupo: tiempos por etapa de un grupo y tiempo por partícula
    - comparar_con_origen: características frente a las del último frame del fichero de origen (¿dependen de N?)
    - resumir_comparacion: la comparación por grupos de características

Se ejecuta en: CPU.
"""

import csv

import numpy as np

from . import matriz as mt
from . import tiempos as tp

TODAS = "todas"         # nombre del grupo con todas las clases
# psi_global es |media de psi|: en un sistema desordenado baja como 1/raíz(N), así que sí depende de N
GRUPOS_CARACTERISTICAS = ("psi_media y psi_std", "psi_global", "hu_media y hu_std")


def leer_informacion(ruta):
    """Clase de partida y número de partículas de cada frame de una matriz (la de CPU o la de GPU)
        Devuelve {"fichero|frame": (clase, N)}"""
    informacion = {}
    with open(ruta, newline="", encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            informacion[f"{fila['fichero']}|{fila['frame']}"] = (fila["etiqueta"], int(fila["n_particulas"]))
    return informacion


def leer_etiquetas_por_frame(ruta):
    """Lee etiquetas_bloque2_por_frame.csv. Devuelve {"fichero|frame": etiqueta}. Error si un frame se repite"""
    etiquetas = {}
    with open(ruta, newline="", encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            clave = f"{fila['fichero']}|{fila['frame']}"
            if clave in etiquetas:
                raise ValueError(f"Frame repetido en {ruta}: {clave}")
            etiquetas[clave] = fila["etiqueta"]
    return etiquetas


def grupos(claves, informacion):
    """Frames que entran en los tiempos: sin el 0, que es la réplica de partida
        claves: "fichero|frame" en el orden de los tiempos; informacion: la de leer_informacion
        Devuelve {grupo: máscara}: uno por clase y, si hay más de una, también TODAS (el primero)"""
    clases = []
    frames = []
    for clave in claves:
        clases.append(informacion[clave][0])
        frames.append(int(clave.split("|")[1]))
    clases = np.array(clases)
    miden = np.array(frames) >= 1

    mascaras = {}
    distintas = np.unique(clases)
    if len(distintas) > 1:
        mascaras[TODAS] = miden
    for clase in distintas:
        mascaras[str(clase)] = miden & (clases == clase)
    return mascaras


def resumir_grupo(tiempos, n_particulas, mascara):
    """Resumen de los frames de un grupo
        tiempos: {etapa: array (n_frames,)}; n_particulas: (n_frames,); mascara: la del grupo
        Devuelve el resumen por etapa (tiempos.resumir_tiempos) y la mediana del tiempo total por partícula (µs)"""
    del_grupo = {}
    total = np.zeros(int(mascara.sum()))
    for etapa in tiempos:
        del_grupo[etapa] = tiempos[etapa][mascara]
        total = total + del_grupo[etapa]
    por_particula = 1e6 * float(np.median(total / n_particulas[mascara]))
    return tp.resumir_tiempos(del_grupo), por_particula


def grupo_caracteristica(nombre):
    """Grupo (GRUPOS_CARACTERISTICAS) de una característica"""
    if nombre.startswith("hu"):
        return GRUPOS_CARACTERISTICAS[2]
    if nombre.endswith("_global"):
        return GRUPOS_CARACTERISTICAS[1]
    return GRUPOS_CARACTERISTICAS[0]


def _frames_validos(datos, filas, clase, etiquetas):
    """De las filas de un fichero (frames 1 a 10), las que conservan la clase de partida según etiquetas
        Con etiquetas = None valen todas"""
    if etiquetas is None:
        return filas
    validas = []
    for i in filas:
        clave = f"{datos.ficheros[i]}|{datos.frames[i]}"
        if clave not in etiquetas:
            raise ValueError(f"Frame sin etiqueta: {clave}")
        if etiquetas[clave] == clase:
            validas.append(i)
    return np.array(validas, dtype=np.int64)


def comparar_con_origen(grande, origen, etiquetas=None):
    """Características de cada fichero grande frente a las del último frame del fichero de HSSS_2D del que parte
        grande y origen: DatosMatriz (clasificacion.leer_matriz); se emparejan por el nombre del fichero
        etiquetas: las de leer_etiquetas_por_frame (None: no se descarta ningún frame)
        Una fila por fichero y característica:
            - dif_frame_0: |frame 0 - origen|. Es la misma configuración replicada: solo cambia N
            - dif_media: |media de los frames 1 a 10 que conservan la clase - origen|
            - fluctuacion: desviación típica en los frames 1 a 10 del origen, para comparar dif_media con ella
            - conserva: 1 si los frames 1 a 10 mantienen todos la clase de partida; 0 si se transforma"""
    nombres = mt.nombres_columnas()
    filas = []
    for fichero in np.unique(grande.ficheros):
        del_origen = np.flatnonzero(origen.ficheros == fichero)
        if len(del_origen) == 0:
            raise ValueError(f"{fichero} no está en la matriz de origen")
        ultimo = del_origen[np.argmax(origen.frames[del_origen])]
        fluctuacion = origen.X[del_origen[origen.frames[del_origen] >= 1]].std(axis=0, ddof=1)

        del_grande = np.flatnonzero(grande.ficheros == fichero)
        cero = del_grande[grande.frames[del_grande] == 0]
        evolucionados = del_grande[grande.frames[del_grande] >= 1]
        clase = str(grande.etiquetas[del_grande[0]])
        validos = _frames_validos(grande, evolucionados, clase, etiquetas)
        if len(cero) != 1 or len(validos) == 0:
            raise ValueError(f"{fichero}: hace falta el frame 0 y alguno de los demás con la clase de partida")

        referencia = origen.X[ultimo]
        dif_frame_0 = np.abs(grande.X[cero[0]] - referencia)
        media = grande.X[validos].mean(axis=0)
        dif_media = np.abs(media - referencia)
        for j in range(len(nombres)):
            filas.append({
                "fichero": str(fichero),
                "clase": clase,
                "conserva": int(len(validos) == len(evolucionados)),
                "frames": len(validos),
                "caracteristica": nombres[j],
                "grupo": grupo_caracteristica(nombres[j]),
                "origen": float(referencia[j]),
                "media": float(media[j]),
                "dif_frame_0": float(dif_frame_0[j]),
                "dif_media": float(dif_media[j]),
                "fluctuacion": float(fluctuacion[j]),
            })
    return filas


def resumir_comparacion(filas):
    """Resume las filas de comparar_con_origen. Una fila por clase (solo los ficheros que conservan su estructura) o
        por fichero (los que se transforman) y grupo de características, con los máximos y las medianas"""
    valores = {}
    for fila in filas:
        nombre = fila["clase"]
        if not fila["conserva"]:
            nombre = f"{fila['fichero']} (se transforma)"
        clave = (nombre, fila["grupo"])
        if clave not in valores:
            valores[clave] = {"dif_frame_0": [], "dif_media": [], "fluctuacion": []}
        for campo in valores[clave]:
            valores[clave][campo].append(fila[campo])

    resumen = []
    for nombre, grupo in valores:
        campos = valores[(nombre, grupo)]
        resumen.append({
            "nombre": nombre,
            "grupo": grupo,
            "dif_frame_0_max": float(np.max(campos["dif_frame_0"])),
            "dif_media_mediana": float(np.median(campos["dif_media"])),
            "dif_media_max": float(np.max(campos["dif_media"])),
            "fluctuacion_mediana": float(np.median(campos["fluctuacion"])),
            "fluctuacion_max": float(np.max(campos["fluctuacion"])),
        })
    return resumen
