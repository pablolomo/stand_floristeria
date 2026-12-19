# Dataset del ejemplo común · «La mesa de fruta»

## 1. Fuente
- **Open Images Dataset V7**, de Google: https://storage.googleapis.com/openimages/web/index.html
  (la misma fuente y el mismo proceso que la práctica CV04 «Open Data Annotation Platform»).
- Ficheros usados (sección «Download → V7»): `oidv7-class-descriptions-boxable.csv`, `oidv6-train-annotations-bbox.csv`,
  `test-annotations-bbox.csv`, `train-images-boxable-with-rotation.csv` y `test-images-with-rotation.csv`.
- Imágenes descargadas del almacenamiento público de Open Images (`https://open-images-dataset.s3.amazonaws.com/<split>/<id>.jpg`).
- Fecha de descarga: 13/12/2026.

## 2. Licencia
- Texto de la página oficial (https://storage.googleapis.com/openimages/web/factsfigures_v7.html, apartado «Licenses»):
  «The annotations are licensed by Google LLC under CC BY 4.0 license. The images are listed as having a CC BY 2.0
  license. Note: while we tried to identify images that are licensed under a Creative Commons Attribution license, we
  make no representations or warranties regarding the license status of each image and you should verify the license
  for each image yourself.»
- Por eso solo se usan imágenes cuya columna `License` es https://creativecommons.org/licenses/by/2.0/ y se cita cada una:
  `datos/CREDITOS.csv` lleva, por imagen, autor, perfil, página original, título y licencia.
- CC BY obliga a **atribuir** (autor, fuente y licencia) e indicar si hay cambios: las imágenes se han **reducido** a 640 px
  de lado mayor. Permite copiar, redistribuir y adaptar, también con fines comerciales.

## 3. Contenido y submuestra
| Clase (`data.yaml`) | Clase de Open Images | Cajas train | Cajas val | Cajas prueba |
|---|---|---|---|---|
| 0 `manzana` | Apple | 236 | 87 | 27 |
| 1 `platano` | Banana | 220 | 37 | 23 |
| 2 `naranja` | Orange (fruit) | 320 | 94 | 36 |

- Imágenes: **300 de entrenamiento y 75 de validación** (split `train` de Open Images; 100 + 25 por clase según la clase
  principal de la imagen) y **40 de prueba aparte** (35 del split `test` y 5 del split `validation` de Open Images, que no
  se ven al entrenar ni al validar; 15 de manzana, 11 de plátano y 14 de naranja como clase principal).
- La prueba aparte se elige con el criterio **«condiciones de stand»**, aplicado mirando solo las etiquetas reales (nunca las
  predicciones): fruta entera y real (ni cortada, ni cocinada, ni caramelizada, ni de juguete), fuera del árbol y con todas
  las piezas visibles anotadas. Lista fija en `PRUEBA_TEST` y `PRUEBA_VALIDACION` del guion.
- Nombres sin tilde: `cv2.putText` no dibuja caracteres fuera de ASCII.
- Submuestra reproducible: `datos/preparar_dataset.py` con semilla 0. Por clase, baraja las imágenes válidas y reparte en orden.
- Filtros: sin ninguna caja de persona (Person, Man, Woman, Boy, Girl, Human …); sin cajas de grupo (`IsGroupOf`) ni de
  dibujo (`IsDepiction`) de las 3 clases; como mucho 15 cajas por imagen; licencia CC BY 2.0.

## 4. Datos personales
- Revisión visual de **todas** las imágenes elegidas (13/12/2026). Se descartan 12 con personas visibles (cara, cabeza o
  tronco: no las marcaba Open Images) y 14 dibujos, carteles, cuadros o esculturas. Lista en `CON_PERSONAS` y `DIBUJOS` del guion.
- Se admiten imágenes en las que solo aparece una mano sujetando la fruta: no identifica a nadie.

## 5. Limitaciones conocidas
- La prueba aparte son fotos de Open Images (Flickr) elegidas por parecerse a un stand, **no fotos tomadas en un stand**.
  El alumnado sí tiene que hacer su prueba aparte en condiciones de stand (requisito del proyecto).
- Las anotaciones de Open Images **no son exhaustivas**: hay piezas sin caja. Con la primera prueba (45 imágenes sin depurar:
  fruta cortada, cocinada, de juguete y piezas sin anotar) la precisión salía artificialmente baja (naranja 0,34), porque
  los aciertos sobre piezas sin anotar cuentan como falsos positivos. Por eso se depuró con el criterio del apartado 3.
- Las imágenes de entrenamiento y validación **no** se han depurado así: incluyen fruta cortada o cocinada y algunas piezas
  sin anotar. Es ruido de etiquetado conocido.
