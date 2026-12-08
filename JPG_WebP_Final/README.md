# Comparador de imágenes JPG y WebP

Proyecto final de Ingeniería en Sistemas Computacionales para la materia Análisis y exploración de datos (INC-2505).

**Pregunta del proyecto.** ¿En qué fotografías de un catálogo conviene usar WebP para reducir el peso y conservar detalles que necesita el cliente, como las letras de una etiqueta?

## Probar la aplicación

1. Selecciona o arrastra una o varias imágenes desde tu computadora. La aplicación genera las dos versiones con iguales dimensiones y muestra su peso en kB y su similitud de luminancia (SSIM) frente a una referencia común.
2. Compara la vista previa y descarga el JPG o el WebP. Si te interesa un detalle pequeño, revisa la descarga a tamaño real.
3. Para analizar un lote, asigna una categoría a cada imagen. En las secciones de análisis encontrarás distribuciones, detección de atípicos con la regla de Tukey, preparación de datos, prueba t pareada con intervalo del 95 %, regresión lineal con correlación de Pearson y agrupamiento K-means con selección por silueta. El programa indica cuándo se necesitan más fotos o más variación.
4. Puedes descargar las mediciones como CSV o usar **Guardar estudio completo (.zip)** para conservar los datos y los archivos convertidos al cerrar la sesión.
