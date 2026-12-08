"""Tablero del proyecto final de Análisis y exploración de datos."""

from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import zipfile

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from scipy import stats
import streamlit as st

from analisis import (agrupar, ajustar_regresion, derivar, interpretar_grupo,
                      limites_tukey, preparar, prueba_pareada)
from medir import (CALIDAD, CATEGORIAS, EXTENSIONES_CARGA, TAMANOS, abrir_foto,
                   guardar_tabla_y_metodo, medir_foto)


BASE = Path(__file__).resolve().parent
TEAL, CORAL = "#00746a", "#ae493a"
CLASES = ["Sin clasificar", *CATEGORIAS.values()]
PLAN = "Plan del estudio (800, 1200 y 1600 px)"
TAMANOS_CARGA = {"Conservar dimensiones originales": None, **{f"Hasta {n} px": n for n in TAMANOS}}


def activar_carga():
    st.session_state["ver_archivo"] = False
    st.session_state["seccion"] = "Comparar y descargar"


def guardar_categoria(codigo, clave):
    st.session_state["categorias_propias"][codigo] = st.session_state[clave]


def medir_subidas(subidas, tamano, calidad):
    """Conserva las conversiones de esta sesión mientras el archivo siga seleccionado."""
    anteriores = st.session_state.get("conversiones", {})
    actuales, filas, versiones = {}, [], {}
    vistos, duplicados = set(), 0
    por_categoria = Counter()
    for subida in subidas:
        huella = hashlib.sha256(subida.getbuffer()).hexdigest()
        if huella in vistos:
            duplicados += 1
            continue
        vistos.add(huella)
        codigo = "F-" + huella[:16]
        categoria = st.session_state["categorias_propias"].get(codigo, CLASES[0])
        objetivo = TAMANOS[por_categoria[categoria] % len(TAMANOS)] if tamano == PLAN else TAMANOS_CARGA[tamano]
        clave = (huella, objetivo, calidad)
        nombre = Path(subida.name.replace("\\", "/")).name
        extension = Path(nombre).suffix.lower()
        if clave in anteriores:
            resultado = anteriores[clave]
        else:
            try:
                subida.seek(0)
                with abrir_foto(subida, extension, primer_fotograma=True) as imagen:
                    resultado = medir_foto(imagen, objetivo, calidad)
            except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError):
                resultado = f"No se pudo procesar «{nombre}». Comprueba que el archivo abra como imagen y vuelve a seleccionarlo."
        actuales[clave] = resultado
        if isinstance(resultado, str):
            st.warning(resultado)
            continue
        medidas, jpg, webp = resultado
        filas.append(dict(id_foto=codigo, objeto=Path(nombre).stem, categoria=categoria,
                          extension_origen=extension, origen_bytes=subida.size, calidad=calidad, **medidas))
        versiones[codigo] = {"jpg": jpg, "webp": webp}
        por_categoria[categoria] += 1
    st.session_state["conversiones"] = actuales
    if duplicados:
        st.caption(f"Archivos repetidos omitidos del conteo: {duplicados}.")
    return filas, versiones


def exportar_estudio(filas, versiones, calidad):
    salida = io.BytesIO()
    with zipfile.ZipFile(salida, "w") as paquete:
        for codigo, par in versiones.items():
            for extension, contenido in par.items():
                paquete.writestr(f"versiones/{codigo}.{extension}", contenido)
        guardar_tabla_y_metodo(paquete, filas, "estudio", calidad)
    return salida.getvalue()


def a_csv(tabla):
    return tabla.to_csv(index=False).encode("utf-8-sig")


def revisar_etiquetas(datos):
    plantilla = datos.loc[datos.categoria == "Etiquetas", ["id_foto", "par"]].copy()
    plantilla["legible_jpg"] = ""
    plantilla["legible_webp"] = ""
    if plantilla.empty:
        return
    st.markdown("**Lectura de etiquetas**")
    st.write("Antes de comprimir, elige una palabra pequeña que se lea en el original. "
             "Pide a otra persona que la lea en cada versión a tamaño real. Alterna cuál muestras primero. "
             "Registra «sí» si la lee correctamente y «no» si falla.")
    st.download_button("Descargar hoja de lectura", a_csv(plantilla), "lectura.csv", "text/csv")
    ruta = BASE / "lectura.csv"
    if not ruta.exists():
        st.caption("Al guardar la hoja completada como lectura.csv junto a app.py, aquí aparecerá el recuento.")
        return
    try:
        manual = pd.read_csv(ruta, dtype=str, keep_default_na=False)
        manual = plantilla[["id_foto", "par"]].merge(manual[plantilla.columns], on=["id_foto", "par"],
                                                     how="left", validate="one_to_one")
    except (OSError, ValueError, KeyError) as error:
        st.warning(f"Revisa las columnas y los identificadores de lectura.csv. {error}")
        return
    for columna in ("legible_jpg", "legible_webp"):
        manual[columna] = manual[columna].fillna("").str.strip().str.lower().replace({"si": "sí"})
    completas = manual[manual.legible_jpg.isin(["sí", "no"]) & manual.legible_webp.isin(["sí", "no"])]
    if completas.empty:
        st.info("Todavía faltan lecturas completas que correspondan a estas versiones.")
    else:
        n = len(completas)
        st.write(f"En {n} parejas revisadas, el texto se leyó correctamente en "
                 f"{(completas.legible_jpg == 'sí').sum()}/{n} JPG y "
                 f"{(completas.legible_webp == 'sí').sum()}/{n} WebP.")
    st.dataframe(manual.drop(columns="par"), hide_index=True)


def comparar(datos, archivo=None, versiones=None):
    propias = versiones is not None
    contexto = "propias" if propias else "guardado"
    categoria = "Todas"
    if datos.categoria.nunique() > 1:
        categoria = st.selectbox("Filtrar por tipo de foto", ["Todas", *sorted(datos.categoria.unique())],
                                 key="filtro_" + contexto)
    filtro = datos if categoria == "Todas" else datos[datos.categoria == categoria]
    if len(filtro) > 1:
        columnas = st.columns(3)
        columnas[0].metric("Fotos en esta selección", len(filtro))
        columnas[1].metric("Ahorro neto al usar WebP", f"{filtro.ahorro_kb.sum():,.1f} kB")
        porcentaje = 100 * (1 - filtro.webp_bytes.sum() / filtro.jpg_bytes.sum())
        columnas[2].metric("Ahorro sobre el total JPG", f"{porcentaje:.1f} %")
    por_id = filtro.set_index("id_foto")
    nombres = por_id.objeto + por_id.extension_origen if propias else por_id.objeto
    repetidos = set(nombres[nombres.duplicated(keep=False)])

    def mostrar_nombre(codigo):
        nombre = nombres[codigo]
        return f"{nombre} · {codigo[-6:]}" if nombre in repetidos else nombre

    codigo = filtro.id_foto.iloc[0]
    if len(filtro) > 1:
        codigo = st.selectbox("Imagen para comparar", filtro.id_foto.tolist(), format_func=mostrar_nombre,
                              key="foto_" + contexto)
    fila = por_id.loc[codigo]
    st.subheader(str(nombres[codigo]))
    if propias:
        st.caption(f"Original de {fila.ancho_origen} × {fila.alto_origen} px y {fila.origen_bytes/1000:.2f} kB. "
                   f"Ambas descargas tienen {fila.ancho} × {fila.alto} px y calidad {fila.calidad}.")
        par = versiones[codigo]
    else:
        st.caption(f"{fila.categoria} · {fila.ancho} × {fila.alto} píxeles en ambas versiones.")
        with zipfile.ZipFile(archivo) as paquete:
            par = {ext: paquete.read(f"versiones/{codigo}.{ext}") for ext in ("jpg", "webp")}
    base_descarga = codigo
    if propias:
        sufijo = "-" + codigo[-6:] if nombres[codigo] in repetidos else ""
        base_descarga = f"{fila.objeto}{sufijo}-catalogo"
    for col, extension in zip(st.columns(2), ("jpg", "webp")):
        formato = "JPG" if extension == "jpg" else "WebP"
        ssim = fila["ssim_" + extension]
        with col:
            st.metric(f"Peso {formato}", f"{fila[extension + '_kb']:.2f} kB")
            st.download_button(f"Descargar {formato}", par[extension],
                               f"{base_descarga}.{extension}",
                               "image/jpeg" if extension == "jpg" else "image/webp", on_click="ignore",
                               key=f"{contexto}-{codigo}-{fila.par}-{extension}")
            with Image.open(io.BytesIO(par[extension])) as vista:
                vista.thumbnail((700, 420), Image.Resampling.LANCZOS)
                st.image(vista, output_format="PNG", caption=(f"Similitud con la referencia (SSIM): {ssim:.4f}"
                                                              if pd.notna(ssim) else "SSIM requiere al menos 7 × 7 px."))
    ahorro = fila.ahorro_kb
    if ahorro == 0:
        st.write("Las dos versiones de esta foto ocupan el mismo número de bytes.")
    else:
        ligero = "WebP" if ahorro > 0 else "JPG"
        ahorro_relativo = 100 * abs(ahorro) / max(fila.jpg_kb, fila.webp_kb)
        st.write(f"Para ahorrar espacio, {ligero} ocupa {abs(ahorro):.2f} kB menos ({ahorro_relativo:.1f} %) en esta foto.")
    if pd.notna(fila.ssim_jpg) and pd.notna(fila.ssim_webp):
        if round(fila.ssim_jpg, 4) == round(fila.ssim_webp, 4):
            st.write("Las dos versiones tienen el mismo índice de similitud a cuatro decimales.")
        else:
            mas_fiel = "JPG" if fila.ssim_jpg > fila.ssim_webp else "WebP"
            st.write(f"{mas_fiel} conserva mejor el detalle según el índice de similitud de luminancia (SSIM). "
                     "Compara las letras o texturas que te interese conservar.")
    if propias:
        clave = "editar_clase_" + codigo
        st.selectbox("Categoría de esta imagen para el estudio", CLASES, index=CLASES.index(fila.categoria),
                     key=clave, on_change=guardar_categoria, args=(codigo, clave))
    if (datos.categoria == "Etiquetas").any():
        with st.expander("Comprobar si se leen las etiquetas"):
            revisar_etiquetas(datos)
    st.download_button("Descargar las mediciones del estudio", a_csv(datos.drop(columns="par")),
                       "mediciones_catalogo.csv", "text/csv")


def describir(datos):
    st.write("Cada punto de comparación corresponde a una foto. El ahorro es positivo cuando WebP ocupa menos espacio.")
    largo = datos.melt(id_vars="categoria", value_vars=["jpg_kb", "webp_kb"], var_name="formato", value_name="kB")
    largo["formato"] = largo.formato.map({"jpg_kb": "JPG", "webp_kb": "WebP"})
    tabla = largo.groupby(["categoria", "formato"]).kB.agg(
        fotos="count", media="mean", mediana="median", desv_estandar="std", rango=lambda x: x.max() - x.min())
    st.dataframe(tabla.round(3))
    st.caption("Todas las medidas de peso están en kB. La desviación estándar es muestral y requiere dos fotos por subgrupo.")
    fig = Figure(figsize=(9, 3.6), layout="constrained")
    hist, caja = fig.subplots(1, 2)
    bordes = np.histogram_bin_edges(largo.kB, bins="auto")
    for valores, color, formato in [(datos.jpg_kb, CORAL, "JPG"), (datos.webp_kb, TEAL, "WebP")]:
        hist.hist(valores, bins=bordes, alpha=0.6, color=color, label=formato)
    hist.set(xlabel="Peso (kB)", ylabel="Fotos", title="Distribución de pesos")
    hist.legend(frameon=False)
    categorias = sorted(datos.categoria.unique())
    caja.boxplot([datos.loc[datos.categoria == cat, "ahorro_kb"] for cat in categorias], tick_labels=categorias)
    caja.axhline(0, color="#888888", linewidth=0.8)
    caja.set(ylabel="JPG menos WebP (kB)", title="Ahorro por tipo de foto")
    st.pyplot(fig)
    filas = []
    for cat, bloque in datos.groupby("categoria"):
        inferior, superior = limites_tukey(bloque.ahorro_kb)
        atipicos = bloque[(bloque.ahorro_kb < inferior) | (bloque.ahorro_kb > superior)]
        for fila in atipicos.itertuples():
            filas.append({"Foto": fila.id_foto, "Categoría": cat, "Ahorro (kB)": fila.ahorro_kb,
                          "Límite inferior": inferior, "Límite superior": superior})
    if filas:
        st.write("Fotos fuera de las cercas de Tukey de su categoría (1.5 × rango intercuartílico). "
                 "Abre cada una en «Comparar» y documenta si el detalle o el fondo explican su tamaño.")
        st.dataframe(pd.DataFrame(filas), hide_index=True)
    else:
        st.write("La regla de Tukey no marcó ahorros atípicos dentro de los subgrupos de esta muestra.")


def limpieza(datos):
    incidencia = st.checkbox("Ensayar un faltante y un error de captura en una copia", disabled=len(datos) < 2)
    antes, despues, z, resumen = preparar(datos, incidencia)
    if incidencia:
        st.info("Ensayo documentado. Se ocultó un ahorro y se escribió 1.5 como SSIM de otra foto. "
                "Las mediciones, la prueba t y los grupos conservan sus datos de origen.")
    st.write("La mediana completa faltantes y resiste valores aislados. El capping limita los extremos "
             "para que una sola foto tenga menos influencia en las distancias. El z-score pone el ahorro y SSIM en escalas comparables.")
    st.dataframe(resumen.round(5), hide_index=True)
    detalle = pd.concat([datos.id_foto, antes.add_suffix("_antes"), despues.add_suffix("_despues"),
                         z.add_suffix("_z")], axis=1)
    st.dataframe(detalle.round(5), hide_index=True)


def inferencia(datos):
    st.markdown("**¿Cambia el peso medio de las fotos al cambiar el formato?**")
    st.write("La hipótesis nula es que la media de JPG menos WebP es cero. "
             "La alternativa bilateral permite que cualquiera de los dos formatos resulte más ligero.")
    resultado = prueba_pareada(datos)
    if resultado:
        r = resultado
        st.write(f"Con {r['n']} parejas, la diferencia media fue de {r['media']:.2f} kB. "
                 f"El IC del 95 % va de {r['inferior']:.2f} a {r['superior']:.2f} kB. "
                 f"t({r['gl']}) = {r['t']:.3f}, p = {r['p']:.3g}.")
        if r["inferior"] > 0:
            st.write("El intervalo indica un menor peso medio de WebP en las condiciones del estudio.")
        elif r["superior"] < 0:
            st.write("El intervalo indica un menor peso medio de JPG en las condiciones del estudio.")
        else:
            st.write("El intervalo incluye cero. La muestra es compatible con una diferencia media nula.")
    else:
        st.info("Se necesitan diferencias observadas que varíen para estimar el error estándar de la prueba t.")
    st.markdown("**¿Cómo se relacionan los megapíxeles con el peso del WebP?**")
    modelo = ajustar_regresion(datos)
    if modelo:
        st.write(f"Peso estimado en kB = {modelo.intercept:.2f} + ({modelo.slope:.2f} × megapíxeles). "
                 f"El coeficiente r de Pearson es {modelo.rvalue:.3f}. Interpreta esta asociación "
                 "en el intervalo de resoluciones observado. El contenido de la foto también influye.")
    else:
        st.info("La regresión requiere variación tanto en la resolución real como en el peso WebP.")
    fig = Figure(figsize=(10, 3.3), layout="constrained")
    qq, puntos, residuos = fig.subplots(1, 3)
    if resultado:
        stats.probplot(datos.ahorro_kb, dist="norm", plot=qq)
    qq.set(title="Q–Q de diferencias", xlabel="Cuantiles normales", ylabel="Diferencia (kB)")
    puntos.scatter(datos.megapixeles, datos.webp_kb, color=TEAL)
    puntos.set(title="Resolución y peso", xlabel="Megapíxeles", ylabel="WebP (kB)")
    if modelo:
        eje = np.array([datos.megapixeles.min(), datos.megapixeles.max()])
        puntos.plot(eje, modelo.intercept + modelo.slope * eje, color=CORAL)
        ajustados = modelo.intercept + modelo.slope * datos.megapixeles
        residuos.scatter(ajustados, datos.webp_kb - ajustados, color=TEAL)
    residuos.axhline(0, color=CORAL)
    residuos.set(title="Residuos del ajuste", xlabel="Peso estimado (kB)", ylabel="Residuo (kB)")
    st.pyplot(fig)
    st.caption("Revisa que las escenas sean independientes, que las diferencias sigan aproximadamente la recta Q–Q "
               "y que los residuos no dibujen curvas o un abanico marcado. Anota cualquier incumplimiento al exponer.")


def segmentos(datos):
    puntajes, grupos, perfiles = agrupar(datos)
    if grupos is None:
        st.info("Faltan perfiles distintos para evaluar la silueta.")
        return
    k = max(puntajes, key=puntajes.get)
    st.write(f"Se eligió k = {k} por su silueta media de {puntajes[k]:.3f}. "
             "Un valor mayor indica mejor separación relativa entre los grupos ensayados.")
    st.dataframe(pd.DataFrame({"k": list(puntajes), "Silueta media": list(puntajes.values())}), hide_index=True)
    if len(puntajes) == 1:
        st.caption("Esta muestra solo permite un valor de k evaluable.")
    for grupo, fila in perfiles.iterrows():
        nombre, accion = interpretar_grupo(fila.ahorro_mediano_pct, fila.similitud_mediana,
                                            datos.ahorro_pct.median(), datos.ssim_webp.median())
        st.markdown(f"**Grupo {grupo} · {nombre}**")
        st.write(f"{int(fila.fotos)} fotos, ahorro mediano {fila.ahorro_mediano_pct:.1f} % y "
                 f"SSIM WebP mediano {fila.similitud_mediana:.4f}. {accion}")
    fig = Figure(figsize=(7.5, 3.3), layout="constrained")
    ax = fig.subplots()
    for grupo, bloque in grupos.groupby("grupo"):
        ax.scatter(bloque.ahorro_pct, bloque.ssim_webp, label=f"Grupo {grupo}")
    ax.set(xlabel="Ahorro observado (%)", ylabel="SSIM WebP", title="Fotos del catálogo")
    ax.legend(frameon=False)
    st.pyplot(fig)
    st.dataframe(grupos[["id_foto", "categoria", "grupo", "ahorro_pct", "ssim_webp"]], hide_index=True)
    st.caption("K-means usa las variables limpias y estandarizadas. La gráfica y las medianas se muestran en sus unidades originales.")


st.set_page_config(page_title="JPG o WebP · Catálogo", layout="wide")
st.title("¿JPG o WebP para el catálogo?")
subidas = st.file_uploader("Selecciona o arrastra imágenes de tu computadora",
                          type=[e.lstrip(".") for e in EXTENSIONES_CARGA], accept_multiple_files=True,
                          key="subidas", on_change=activar_carga,
                          help="Puedes añadir varias tandas. Se compara el primer fotograma de imágenes animadas "
                               "y se usa un fondo blanco para la transparencia.")
archivo = BASE / "estudio.zip"
guardado = archivo.is_file() and st.checkbox("Ver el estudio guardado", key="ver_archivo")
st.session_state.setdefault("categorias_propias", {})
piloto, versiones = False, None
if guardado:
    try:
        with zipfile.ZipFile(archivo) as paquete:
            with paquete.open("mediciones.csv") as fuente:
                tabla = pd.read_csv(fuente, dtype={"id_foto": str, "objeto": str, "categoria": str},
                                    keep_default_na=False, na_values={"ssim_jpg": ["", "nan"], "ssim_webp": ["", "nan"]})
            datos = derivar(tabla)
            metodo = json.loads(paquete.read("metodo.json"))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        st.error(f"No se pudo leer el estudio guardado. Puedes seleccionar tus imágenes arriba. {error}")
        st.stop()
    piloto = metodo.get("fase") == "piloto"
    if piloto:
        st.caption(f"Piloto de {len(datos)} fotos · lado largo de hasta 800 px · calidad 80.")
else:
    if not subidas:
        st.session_state.pop("conversiones", None)
        st.session_state["categorias_propias"] = {}
        st.info("Elige la primera imagen para ver su peso, comparar la calidad y descargar tu versión preferida.")
        st.stop()
    with st.expander("Ajustes de conversión"):
        tamano = st.selectbox("Tamaño de las descargas", [*TAMANOS_CARGA, PLAN])
        calidad = st.slider("Calidad para ambos formatos", 1, 95, CALIDAD)
    with st.spinner("Preparando JPG y WebP…"):
        filas, versiones = medir_subidas(subidas, tamano, calidad)
    if not filas:
        st.stop()
    datos = derivar(pd.DataFrame(filas))

seccion = st.radio("Análisis", ["Comparar y descargar", "Distribuciones", "Limpieza", "Inferencia", "Segmentos"],
                   horizontal=True, key="seccion")
if seccion == "Comparar y descargar":
    comparar(datos, archivo, versiones)
    if versiones is not None:
        st.download_button("Guardar estudio completo (.zip)", exportar_estudio(filas, versiones, calidad),
                           "estudio.zip", "application/zip", on_click="ignore")
        st.caption("El ZIP reúne las dos versiones de cada imagen, los datos y los ajustes. "
                   "Descárgalo para conservar el trabajo después de cerrar la sesión.")
elif seccion == "Distribuciones":
    describir(datos)
elif seccion == "Limpieza":
    if datos.ssim_webp.notna().any():
        limpieza(datos)
    else:
        st.info("Agrega una foto de al menos 7 × 7 píxeles para disponer de una medición SSIM.")
elif piloto:
    st.info("Este archivo corresponde al piloto. Sube una colección de imágenes para explorar inferencias y segmentos.")
elif seccion == "Inferencia":
    if len(datos) > 1:
        inferencia(datos)
    else:
        st.info("Agrega más fotografías distintas para comparar las diferencias de peso entre pares.")
else:
    aptas = datos.dropna(subset=["ssim_webp"])
    if len(aptas) < 3:
        st.info("Para explorar grupos se necesitan al menos tres fotos distintas con SSIM calculable.")
    else:
        if len(aptas) < len(datos):
            st.caption(f"Se agrupan las {len(aptas)} fotos con SSIM calculable.")
        segmentos(aptas)
