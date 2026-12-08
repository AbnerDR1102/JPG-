# Comparador de imágenes JPG y WebP

Proyecto final de Ingeniería en Sistemas Computacionales para la materia Análisis y exploración de datos (INC-2505).

**Pregunta del proyecto.** ¿En qué fotografías de un catálogo conviene usar WebP para reducir el peso y conservar detalles que necesita el cliente, como las letras de una etiqueta?

## Probar la aplicación

1. Selecciona o arrastra una o varias imágenes desde tu computadora. La aplicación genera las dos versiones con iguales dimensiones y muestra su peso en kB y su similitud de luminancia (SSIM) frente a una referencia común.
2. Compara la vista previa y descarga el JPG o el WebP. Si te interesa un detalle pequeño, revisa la descarga a tamaño real.
3. Para analizar un lote, asigna una categoría a cada imagen. En las secciones de análisis encontrarás distribuciones, detección de atípicos con la regla de Tukey, preparación de datos, prueba t pareada con intervalo del 95 %, regresión lineal con correlación de Pearson y agrupamiento K-means con selección por silueta. El programa indica cuándo se necesitan más fotos o más variación.
4. Puedes descargar las mediciones como CSV o usar **Guardar estudio completo (.zip)** para conservar los datos y los archivos convertidos al cerrar la sesión.

## Publicar en Streamlit Community Cloud

Coloca los cinco archivos de este proyecto en la raíz del repositorio de GitHub. En Streamlit selecciona el repositorio y la rama que contiene los archivos, indica `app.py` como punto de entrada y elige Python 3.12. Las dependencias están en `requirements.txt`. [Guía oficial de publicación](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

La versión pública abre con el selector de imágenes. Para ofrecer además un estudio de ejemplo, puedes añadir a la raíz un `estudio.zip` exportado por la aplicación. Ese archivo contiene las copias de las fotos y sus nombres. Revisa qué imágenes quieres compartir antes de incorporarlo al repositorio.

## Ejecutar en Windows

Abre PowerShell en la carpeta del proyecto y ejecuta los comandos con Python 3.12 instalado.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```
