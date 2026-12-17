"""
Comprobación del radio de corte con la función de distribución radial g(r), y comparación de criterios.

Usa todos los frames. Los umbrales solo sirven para informar: el script no elige el radio.

USO (desde la carpeta raíz):    python scripts/validacion/g_r.py
    --solo-figuras: lo calcula igual (las curvas no se guardan), pero solo guarda las figuras
Se guarda en resultados/validacion/:
    g_r.png                  g(r) de cada clase
    g_r_H_temperatura.png    g(r) de H por temperatura
    factor_rc.png            % de partículas con las vecinas esperadas según el factor
    g_r.txt                  tablas (lo que se imprime)
    g_r.csv                  una fila por fichero
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")       # solo se guardan las figuras, no hace falta pantalla
import matplotlib.pyplot as plt
import numpy as np

from estructuras2d import distribucion_radial as dr
from estructuras2d import figuras
from estructuras2d import matriz as mt
from estructuras2d import parametros_orden as po
from estructuras2d import vecinos as v
from estructuras2d.figuras import con_coma
from estructuras2d.lectura import CLASES, leer_frames, listar_ficheros
from estructuras2d.redes import agitar


RAIZ = Path(__file__).resolve().parents[2]
CARPETA_DATOS = RAIZ / "datos" / "HSSS_2D"
CARPETA_SALIDA = RAIZ / "resultados" / "validacion"

FACTOR = v.FACTOR_RC                            # el criterio del TFG
FACTORES = [1.15, 1.20, 1.25, 1.30, 1.35, 1.40, 1.45, 1.50, 1.55, 1.60]
UMBRAL_G = 0.05                                 # g(1.3) en las clases ordenadas
UMBRAL_PUNTOS = 1.0                             # diferencia con el mejor factor
NJ = (4, 5, 6)
RUIDO = 0.02                                    # en unidades de d1
SEMILLA = 0
CRITERIO_RADIO = f"radio {FACTOR}*d1"
CRITERIOS = (CRITERIO_RADIO, "4 fijas", "5 fijas", "6 fijas")


def buscar(criterio, config):
    """Vecinas de una configuración con uno de los criterios"""
    if criterio == CRITERIO_RADIO:
        rc = v.radio_relativo(config.posiciones, config.caja, FACTOR)
        return v.radio_kdtree(config.posiciones, config.caja, rc)
    nj = int(criterio[0])
    return v.fijas_kdtree(config.posiciones, config.caja, nj)


def analizar_frame(config, etiqueta):
    """Todo lo que se calcula de un frame, en un diccionario"""
    datos = {}
    r, g = dr.calcular_g_r(config)
    posicion, altura = dr.primer_minimo(r, g)
    datos["r"] = r
    datos["g"] = g
    datos["r_minimo"] = posicion
    datos["g_minimo"] = altura
    datos["g_factor"] = dr.valor_en(r, g, FACTOR)
    if etiqueta in dr.VECINAS_ESPERADAS:
        datos["esperadas"] = dr.porcentaje_esperadas(config, FACTORES, dr.VECINAS_ESPERADAS[etiqueta])

    # criterios: psi y cambio al mover un poco las partículas
    d1 = v.distancia_primera_vecina(config.posiciones, config.caja)
    movida = agitar(config, RUIDO * d1, SEMILLA)
    datos["psi"] = {}
    datos["cambian"] = {}
    datos["cambio_psi"] = {}
    for criterio in CRITERIOS:
        antes = buscar(criterio, config)
        despues = buscar(criterio, movida)
        if criterio == CRITERIO_RADIO:
            n_radio = antes.n_vecinas
        medias = []
        cambios = []
        for k in po.ORDENES:
            modulo = np.abs(po.psi_k(antes, k))
            modulo_movida = np.abs(po.psi_k(despues, k))
            medias.append(np.nanmean(modulo))
            cambios.append(np.nanmean(np.abs(modulo_movida - modulo)))
        datos["psi"][criterio] = np.array(medias)
        datos["cambian"][criterio] = dr.porcentaje_cambian(antes, despues)
        datos["cambio_psi"][criterio] = np.mean(cambios)

    datos["sobran"] = {}
    datos["faltan"] = {}
    for nj in NJ:
        sobran, faltan = dr.sobrantes_y_perdidas(n_radio, nj)
        datos["sobran"][nj] = sobran
        datos["faltan"][nj] = faltan
    return datos


def columna(frames, nombre):
    """Array con un mismo dato de todos los frames"""
    valores = []
    for datos in frames:
        valores.append(datos[nombre])
    return np.array(valores)


def columna_criterio(frames, nombre, criterio):
    """Como columna, para los datos que dependen del criterio"""
    valores = []
    for datos in frames:
        valores.append(datos[nombre][criterio])
    return np.array(valores)


def tabla_minimos(por_clase, lineas):
    """Primer mínimo de g(r) y valor en FACTOR por clase"""
    lineas.append("Primer mínimo de g(r) (entre el primer pico y el segundo; r en unidades de d1)")
    lineas.append(f"  {'clase':<8}  {'frames':>6}  {'r mín (mediana)':>15}  {'g mín media':>11}  {'g mín máx':>9}  "
                  f"{f'g({FACTOR}) media':>12}  {f'g({FACTOR}) máx':>10}  {'sin hueco':>9}")
    for etiqueta, frames in por_clase.items():
        r_min = columna(frames, "r_minimo")
        g_min = columna(frames, "g_minimo")
        g_factor = columna(frames, "g_factor")
        sin_hueco = int(np.sum(g_min > dr.HUECO))
        lineas.append(f"  {etiqueta:<8}  {len(frames):>6}  {np.median(r_min):>15.2f}  {g_min.mean():>11.3f}  "
                      f"{g_min.max():>9.3f}  {g_factor.mean():>12.3f}  {g_factor.max():>10.3f}  {sin_hueco:>9}")
    lineas.append(f"  (sin hueco: frames con g > {dr.HUECO} en el mínimo)")
    lineas.append("")


def tabla_factores(por_clase, lineas):
    """% de partículas con las vecinas esperadas, por factor"""
    lineas.append("% de partículas con las vecinas esperadas (media de los frames; entre paréntesis, el peor frame)")
    cabecera = f"  {'clase':<8}"
    for factor in FACTORES:
        cabecera += f"  {factor:>13.2f}"
    lineas.append(cabecera)
    for etiqueta, frames in por_clase.items():
        if etiqueta not in dr.VECINAS_ESPERADAS:
            continue
        valores = columna(frames, "esperadas")
        texto = f"  {etiqueta:<8}"
        for i in range(len(FACTORES)):
            texto += f"  {valores[:, i].mean():>5.1f} ({valores[:, i].min():>5.1f})"
        lineas.append(texto)
    lineas.append("")


def comparar_umbrales(por_clase, lineas):
    """Compara los resultados con los umbrales, sin elegir el radio"""
    lineas.append(f"Comparación con los umbrales (g({FACTOR}) media <= {UMBRAL_G}; "
                  f"como mucho {UMBRAL_PUNTOS} punto menos que el mejor factor)")
    i_factor = FACTORES.index(FACTOR)
    for etiqueta, frames in por_clase.items():
        if etiqueta not in dr.VECINAS_ESPERADAS:
            continue
        g_media = columna(frames, "g_factor").mean()
        medias = columna(frames, "esperadas").mean(axis=0)
        mejor = np.argmax(medias)
        diferencia = medias[mejor] - medias[i_factor]
        cumple = g_media <= UMBRAL_G and diferencia <= UMBRAL_PUNTOS
        texto = "dentro" if cumple else "FUERA"
        lineas.append(f"  {etiqueta:<8}  g({FACTOR}) = {g_media:.3f}   mejor factor {FACTORES[mejor]:.2f} "
                      f"({medias[mejor]:.2f} %), con {FACTOR} {medias[i_factor]:.2f} %   -> {texto}")
    lineas.append("  El fluido no se compara: no tiene hueco entre capas ni un número de vecinas esperado.")
    lineas.append("")


def tabla_criterios(por_clase, lineas):
    """Comparación de los criterios de vecindad por clase"""
    lineas.append("Criterios de vecindad (media de los frames)")
    lineas.append(f"  sobran: % de las elegidas que están a {FACTOR}*d1 o más; "
                  f"faltan: % de las que hay a menos de {FACTOR}*d1 y no se eligen")
    lineas.append("  (sobran y faltan favorecen al radio por construcción)")
    lineas.append(f"  cambian: % de partículas con alguna vecina distinta al mover las partículas con "
                  f"ruido gaussiano de desviación {RUIDO}*d1 por coordenada (semilla {SEMILLA})")
    lineas.append("  cambio psi: media de | |psi_k|' - |psi_k| | en las partículas y los 4 órdenes")
    cabecera = f"  {'clase':<8}  {'criterio':<14}"
    for k in po.ORDENES:
        cabecera += f"  {'psi' + str(k):>6}"
    cabecera += f"  {'sobran %':>8}  {'faltan %':>8}  {'cambian %':>9}  {'cambio psi':>10}"
    lineas.append(cabecera)
    for etiqueta, frames in por_clase.items():
        for criterio in CRITERIOS:
            texto = f"  {etiqueta:<8}  {criterio:<14}"
            for valor in columna_criterio(frames, "psi", criterio).mean(axis=0):
                texto += f"  {valor:>6.3f}"
            sobran = 0.0
            faltan = 0.0
            if criterio != CRITERIO_RADIO:
                nj = int(criterio[0])
                sobran = columna_criterio(frames, "sobran", nj).mean()
                faltan = columna_criterio(frames, "faltan", nj).mean()
            cambian = columna_criterio(frames, "cambian", criterio).mean()
            cambio = columna_criterio(frames, "cambio_psi", criterio).mean()
            texto += f"  {sobran:>8.2f}  {faltan:>8.2f}  {cambian:>9.2f}  {cambio:>10.4f}"
            lineas.append(texto)
        lineas.append("")


def tabla_sin_hueco(por_clase, lineas):
    """Ficheros de las clases ordenadas con frames sin hueco limpio"""
    lineas.append(f"Ficheros de las clases ordenadas con frames sin hueco limpio (g > {dr.HUECO} en el mínimo)")
    for etiqueta, frames in por_clase.items():
        if etiqueta not in dr.VECINAS_ESPERADAS:
            continue
        conteo = {}
        for datos in frames:
            if datos["g_minimo"] > dr.HUECO:
                nombre = datos["info"].ruta.name
                conteo[nombre] = conteo.get(nombre, 0) + 1
        for nombre in sorted(conteo):
            lineas.append(f"  {etiqueta:<8}  {nombre:<40}  {conteo[nombre]:>2} frames")
    lineas.append("")


def guardar_csv(por_fichero):
    """Guarda g_r.csv: una fila por fichero, con presión y temperatura"""
    filas = []
    for nombre, frames in por_fichero.items():
        info = frames[0]["info"]
        fila = {
            "fichero": nombre,
            "etiqueta": info.etiqueta,
            "serie": info.serie,
            "presion": info.presion,
            "temperatura": info.temperatura,
            "r_minimo": np.median(columna(frames, "r_minimo")),
            "g_minimo_media": columna(frames, "g_minimo").mean(),
            "g_minimo_max": columna(frames, "g_minimo").max(),
            f"g_{FACTOR}_media": columna(frames, "g_factor").mean(),
            "frames_sin_hueco": int(np.sum(columna(frames, "g_minimo") > dr.HUECO)),
            f"esperadas_{FACTOR}_media": "",
            f"esperadas_{FACTOR}_peor": "",
        }
        if info.etiqueta in dr.VECINAS_ESPERADAS:
            valores = columna(frames, "esperadas")[:, FACTORES.index(FACTOR)]
            fila[f"esperadas_{FACTOR}_media"] = valores.mean()
            fila[f"esperadas_{FACTOR}_peor"] = valores.min()
        filas.append(fila)
    mt.guardar_csv(CARPETA_SALIDA / "g_r.csv", filas)


def figura_g_r(por_clase):
    """g(r) media de cada clase, con la banda entre el mínimo y el máximo de los frames"""
    fig, ejes = plt.subplots(5, 1, figsize=(8, 13), sharex=True)
    for ax, (etiqueta, frames) in zip(ejes, por_clase.items()):
        r = frames[0]["r"]
        g = columna(frames, "g")
        ax.fill_between(r, g.min(axis=0), g.max(axis=0), color="lightsteelblue", label="mín. y máx. de los frames")
        ax.plot(r, g.mean(axis=0), color="navy", linewidth=1.5, label="media")
        ax.axvline(FACTOR, color="tab:red", linestyle="--", label=f"{con_coma(FACTOR)}·d1")
        ax.axvline(np.median(columna(frames, "r_minimo")), color="tab:green", linestyle=":",
                   label="primer mínimo (mediana)")
        ax.set_ylabel("g(r)")
        ax.set_title(etiqueta, loc="left")
        ax.set_ylim(0, 6)
    ejes[0].legend(loc="upper right", fontsize=8)
    ejes[-1].set_xlabel("r / d1")
    ejes[-1].set_xlim(0.8, 2.4)
    fig.tight_layout()
    figuras.guardar_figura(fig, CARPETA_SALIDA / "g_r.png")


def figura_h_temperatura(frames):
    """g(r) de H por temperatura, con una ampliación del hueco"""
    temperaturas = set()
    for datos in frames:
        temperaturas.add(datos["info"].temperatura)
    fig, ejes = plt.subplots(1, 2, figsize=(12, 5))
    colores = plt.cm.viridis(np.linspace(0, 0.85, len(temperaturas)))
    for color, temperatura in zip(colores, sorted(temperaturas)):
        elegidos = []
        for datos in frames:
            if datos["info"].temperatura == temperatura:
                elegidos.append(datos)
        r = elegidos[0]["r"]
        g = columna(elegidos, "g").mean(axis=0)
        for ax in ejes:
            ax.plot(r, g, color=color, label=f"T = {con_coma(temperatura)}  ({len(elegidos)} frames)")
    for ax in ejes:
        ax.axvline(FACTOR, color="tab:red", linestyle="--")
        ax.set_xlabel("r / d1")
        ax.set_ylabel("g(r)")
    ejes[0].set_title("H: media por temperatura", loc="left")
    ejes[0].set_xlim(0.8, 2.4)
    ejes[0].set_ylim(0, 6)
    ejes[0].legend(fontsize=9)
    ejes[1].set_title("Ampliación del hueco", loc="left")
    ejes[1].set_xlim(1.1, 1.5)
    ejes[1].set_ylim(0, 0.5)
    fig.tight_layout()
    figuras.guardar_figura(fig, CARPETA_SALIDA / "g_r_H_temperatura.png")


def figura_factores(por_clase):
    """% de partículas con las vecinas esperadas según el factor"""
    fig, ax = plt.subplots(figsize=(8, 5))
    for etiqueta, frames in por_clase.items():
        if etiqueta not in dr.VECINAS_ESPERADAS:
            continue
        valores = columna(frames, "esperadas")
        ax.plot(FACTORES, valores.mean(axis=0), marker="o", label=f"{etiqueta} ({dr.VECINAS_ESPERADAS[etiqueta]})")
    ax.axvline(FACTOR, color="black", linestyle="--", label=f"{con_coma(FACTOR)}")
    ax.set_xlabel("factor (rc = factor·d1)")
    ax.set_ylabel("% con las vecinas esperadas")
    ax.legend()
    fig.tight_layout()
    figuras.guardar_figura(fig, CARPETA_SALIDA / "factor_rc.png")


def main():
    """Analiza todos los frames y guarda las tablas y las figuras"""
    argumentos = argparse.ArgumentParser(description="g(r) por clase y comparación de criterios")
    argumentos.add_argument("--solo-figuras", action="store_true", help="no guarda las tablas")
    opciones = argumentos.parse_args()
    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    por_clase = {}
    for etiqueta in CLASES.values():
        por_clase[etiqueta] = []
    por_fichero = {}

    for info in listar_ficheros(CARPETA_DATOS):
        por_fichero[info.ruta.name] = []
        for config in leer_frames(info.ruta):
            datos = analizar_frame(config, info.etiqueta)
            datos["info"] = info
            por_clase[info.etiqueta].append(datos)
            por_fichero[info.ruta.name].append(datos)

    lineas = []
    tabla_minimos(por_clase, lineas)
    tabla_factores(por_clase, lineas)
    comparar_umbrales(por_clase, lineas)
    tabla_sin_hueco(por_clase, lineas)
    tabla_criterios(por_clase, lineas)
    texto = "\n".join(lineas)
    print(texto)
    if not opciones.solo_figuras:
        (CARPETA_SALIDA / "g_r.txt").write_text(texto + "\n", encoding="utf-8")
        guardar_csv(por_fichero)
    figura_g_r(por_clase)
    figura_h_temperatura(por_clase["H"])
    figura_factores(por_clase)
    print(f"\nGuardado en {CARPETA_SALIDA}")


if __name__ == "__main__":
    main()
