"""
COMPARACIÓN DE TIEMPOS POR ETAPA (CPU FRENTE A GPU)

Lee las tablas de tiempos por frame que escriben generar_matriz.py y gpu_generar_matriz.py (una columna t_* por etapa,
en segundos) y las resume:
    - leer_tiempos: claves "fichero|frame" y tiempos de cada etapa
    - alinear_tiempos: todas las configuraciones con los mismos frames, en el mismo orden
    - resumir_tiempos: por etapa y en total, media y mediana por frame (ms) y total (s)
    - aceleraciones: CPU / GPU del total (o de la media o la mediana por frame), en las etapas que existen en las
      dos y en el total
    - etapas y texto_tabla: lista de etapas de todas las configuraciones y tabla de texto

t_arbol (solo CPU) y t_copia (solo GPU) no tienen aceleración propia, pero entran en el total de cada frame.

Se ejecuta en: CPU.
"""

import csv

import numpy as np

TOTAL = "total"         # nombre de la fila con la suma de las etapas de cada frame
PREPARACION = ("t_arbol", "t_copia")    # etapas propias de la CPU y de la GPU: van las primeras


def leer_tiempos(ruta):
    """Lee una tabla de tiempos por frame
        Devuelve la lista de claves "fichero|frame" y un diccionario etapa -> array de tiempos (s), en orden"""
    claves = []
    tiempos = {}
    with open(ruta, newline="", encoding="utf-8") as f:
        lector = csv.DictReader(f)
        etapas = []
        for nombre in lector.fieldnames:
            if nombre.startswith("t_"):
                etapas.append(nombre)
                tiempos[nombre] = []
        for fila in lector:
            claves.append(f"{fila['fichero']}|{fila['frame']}")
            for etapa in etapas:
                tiempos[etapa].append(float(fila[etapa]))
    for etapa in etapas:
        tiempos[etapa] = np.array(tiempos[etapa])
    return claves, tiempos


def alinear_tiempos(configuraciones):
    """configuraciones: {nombre: (claves, tiempos)}, como las da leer_tiempos
        Devuelve {nombre: tiempos} con las filas en el orden de la primera configuración
        Error si hay frames repetidos en la primera o si alguna no tiene exactamente los mismos frames"""
    nombres = list(configuraciones)
    referencia = configuraciones[nombres[0]][0]
    if len(set(referencia)) != len(referencia):
        raise ValueError(f"Hay frames repetidos en {nombres[0]}")

    alineadas = {}
    for nombre in nombres:
        claves, tiempos = configuraciones[nombre]
        if len(claves) != len(referencia) or set(claves) != set(referencia):
            raise ValueError(f"{nombre} no tiene los mismos frames que {nombres[0]}")
        posicion = {}
        for i in range(len(claves)):
            posicion[claves[i]] = i
        orden = np.empty(len(referencia), dtype=np.int64)
        for i in range(len(referencia)):
            orden[i] = posicion[referencia[i]]

        alineadas[nombre] = {}
        for etapa in tiempos:
            alineadas[nombre][etapa] = tiempos[etapa][orden]
    return alineadas


def resumir_tiempos(tiempos):
    """Por etapa y en total (suma de las etapas de cada frame): media y mediana por frame (ms) y total (s)
        Devuelve {etapa: {"media_ms", "mediana_ms", "total_s"}}, con el total al final"""
    resumen = {}
    total = None
    for etapa in tiempos:
        valores = tiempos[etapa]
        if total is None:
            total = np.zeros_like(valores)
        total = total + valores
        resumen[etapa] = _estadisticos(valores)
    resumen[TOTAL] = _estadisticos(total)
    return resumen


def _estadisticos(valores):
    """Media y mediana (ms) y suma (s) de los tiempos de una etapa"""
    return {
        "media_ms": 1000 * float(np.mean(valores)),
        "mediana_ms": 1000 * float(np.median(valores)),
        "total_s": float(np.sum(valores)),
    }


def aceleraciones(resumen_cpu, resumen_gpu, campo="total_s"):
    """CPU / GPU del campo elegido en cada etapa que está en los dos resúmenes (y en el total)
        campo: "total_s" (los dos con los mismos frames) o "media_ms" / "mediana_ms" (por frame; en la
        escalabilidad, donde el número de repeticiones puede ser distinto)
        Si la GPU tarda 0 en una etapa, la aceleración es infinita"""
    resultado = {}
    for etapa in resumen_cpu:
        if etapa not in resumen_gpu:
            continue
        cpu = resumen_cpu[etapa][campo]
        gpu = resumen_gpu[etapa][campo]
        if gpu > 0:
            resultado[etapa] = cpu / gpu
        else:
            resultado[etapa] = np.inf
    return resultado


def etapas(resumenes):
    """Etapas de todos los resúmenes, sin repetir: primero t_arbol y t_copia, después las demás en el orden en que
        aparecen y el total al final"""
    lista = []
    for etapa in PREPARACION:
        for nombre in resumenes:
            if etapa in resumenes[nombre] and etapa not in lista:
                lista.append(etapa)
    for nombre in resumenes:
        for etapa in resumenes[nombre]:
            if etapa != TOTAL and etapa not in lista:
                lista.append(etapa)
    lista.append(TOTAL)
    return lista


def texto_tabla(resumenes, acelera):
    """Tabla de texto: media, mediana y total de cada configuración por etapa, y después las aceleraciones
        resumenes: {configuración: resumir_tiempos}; acelera: {(gpu, cpu): aceleraciones}"""
    lista = etapas(resumenes)
    lineas = []
    for nombre in resumenes:
        lineas.append(nombre)
        lineas.append(f"  {'etapa':<18}  {'media (ms)':>11}  {'mediana (ms)':>12}  {'total (s)':>10}")
        for etapa in lista:
            if etapa not in resumenes[nombre]:
                continue
            fila = resumenes[nombre][etapa]
            lineas.append(f"  {etapa:<18}  {fila['media_ms']:>11.3f}  {fila['mediana_ms']:>12.3f}  "
                          f"{fila['total_s']:>10.2f}")
        lineas.append("")

    lineas.append("Aceleración de la GPU (total de la CPU / total de la GPU; - si la etapa no está en las dos)")
    cabecera = f"  {'etapa':<18}"
    for gpu, cpu in acelera:
        cabecera += f"  {gpu + ' / ' + cpu:>28}"
    lineas.append(cabecera)
    for etapa in lista:
        linea = f"  {etapa:<18}"
        for pareja in acelera:
            valor = acelera[pareja].get(etapa)
            if valor is None:
                linea += f"  {'-':>28}"
            else:
                linea += f"  {valor:>28.2f}"
        lineas.append(linea)
    return "\n".join(lineas)
