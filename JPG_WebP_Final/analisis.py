"""Cálculos que usa el tablero. Cada fila corresponde a una foto distinta."""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


VARIABLES = ["ahorro_pct", "ssim_webp"]


def derivar(tabla):
    datos = tabla.copy()
    datos["megapixeles"] = datos.ancho * datos.alto / 1_000_000
    datos["jpg_kb"] = datos.jpg_bytes / 1000
    datos["webp_kb"] = datos.webp_bytes / 1000
    # Positivo significa que WebP ocupa menos espacio.
    datos["ahorro_kb"] = (datos.jpg_bytes - datos.webp_bytes) / 1000
    datos["ahorro_pct"] = 100 * (datos.jpg_bytes - datos.webp_bytes) / datos.jpg_bytes
    return datos


def limites_tukey(serie):
    q1, q3 = serie.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def preparar(datos, incidencia=False):
    """Conserva las mediciones. La copia con incidencias sirve exclusivamente para U3."""
    antes = datos[VARIABLES].copy()
    if incidencia and len(antes) >= 2:
        antes.iloc[0, 0] = np.nan
        antes.iloc[-1, 1] = 1.5  # Error de captura deliberado del índice SSIM.
    despues = antes.copy()
    resumen = []
    for nombre in VARIABLES:
        serie = antes[nombre]
        mediana = serie.median()
        imputada = serie.fillna(mediana)
        inferior, superior = limites_tukey(imputada)
        # Combina límites físicos con los de Tukey en la copia destinada a distancias.
        if nombre == "ssim_webp":
            inferior, superior = max(-1, inferior), min(1, superior)
        else:
            superior = min(100, superior)
        if inferior > superior:
            inferior = superior
        despues[nombre] = imputada.clip(inferior, superior)
        resumen.append({"Variable": nombre, "Faltantes": int(serie.isna().sum()),
                        "Mediana de imputación": mediana, "Extremos limitados": int((despues[nombre] != imputada).sum()),
                        "Límite inferior": inferior, "Límite superior": superior,
                        "Media antes": serie.mean(), "Media después": despues[nombre].mean()})
    z = pd.DataFrame(StandardScaler().fit_transform(despues), columns=VARIABLES, index=despues.index)
    return antes, despues, z, pd.DataFrame(resumen)


def prueba_pareada(datos):
    dif = datos.ahorro_kb
    if len(dif) < 2 or dif.nunique() < 2:
        return None
    prueba = stats.ttest_rel(datos.jpg_kb, datos.webp_kb)
    intervalo = prueba.confidence_interval(confidence_level=0.95)
    return dict(n=len(dif), media=dif.mean(), t=prueba.statistic, gl=int(prueba.df),
                p=prueba.pvalue, inferior=intervalo.low, superior=intervalo.high)


def ajustar_regresion(datos):
    if len(datos) < 3 or datos.megapixeles.nunique() < 2 or datos.webp_kb.nunique() < 2:
        return None
    return stats.linregress(datos.megapixeles, datos.webp_kb)


def agrupar(datos):
    _, _, z, _ = preparar(datos)
    maximo = min(6, len(z) - 1, len(z.drop_duplicates()))
    puntajes, modelos = {}, {}
    for k in range(2, maximo + 1):
        etiquetas = KMeans(n_clusters=k, random_state=2505, n_init=20).fit_predict(z)
        if 1 < len(np.unique(etiquetas)) < len(z):
            puntajes[k] = silhouette_score(z, etiquetas)
            modelos[k] = etiquetas
    if not puntajes:
        return puntajes, None, None
    elegido = max(puntajes, key=puntajes.get)
    grupos = datos.assign(grupo=modelos[elegido] + 1)
    perfiles = grupos.groupby("grupo").agg(fotos=("id_foto", "size"),
                                           ahorro_mediano_pct=("ahorro_pct", "median"),
                                           similitud_mediana=("ssim_webp", "median"))
    return puntajes, grupos, perfiles


def interpretar_grupo(ahorro, similitud, mediana_ahorro, mediana_ssim):
    if ahorro <= 0:
        return "JPG igual o más ligero", "Conservar JPG si la revisión visual confirma que sirve."
    if similitud < mediana_ssim:
        return "Menor similitud relativa", "Inspeccionar el detalle al 100 % y ensayar mayor calidad si hace falta."
    if ahorro >= mediana_ahorro:
        return "Ahorro alto y similitud alta", "Priorizar estas fotos en una prueba de publicación en WebP."
    return "Ahorro moderado y similitud alta", "Comparar el ahorro total de este lote con el trabajo de convertirlo."
