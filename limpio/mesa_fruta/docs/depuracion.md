# Diario de depuración · Detector del stand

Cada entrada sigue el mismo método: **síntoma** (lo que se ve, con el mensaje real), **hipótesis**, **prueba** que la
confirma o la descarta, **causa**, **arreglo** y **cómo se comprueba** que ya no pasa.

## 1. pdoc no encuentra el módulo del procesador

**Síntoma.** Al generar la documentación desde la raíz del repositorio:

```console Salida real (sin las líneas de la traza)
$ pdoc --docformat google app/backend/processors/detector_stand.py -o docs/api
Warn: Cannot find spec for processors.detector_stand (from app/backend/processors/detector_stand.py):
ModuleNotFoundError: No module named 'mediapipe'
ValueError: No modules found matching spec: app/backend/processors/detector_stand.py
```

**Hipótesis.** El procesador no usa mediapipe. Si el error lo nombra, alguien lo importa antes que el procesador.

**Prueba.** El aviso dice `processors.detector_stand`: pdoc ha visto `processors/__init__.py` y ha importado el fichero
como parte del **paquete** `processors`. Importar un módulo de un paquete ejecuta antes su `__init__.py`, y el de la app
hace `from .face_blur import FaceBlurProcessor`, que importa mediapipe. En el entorno de conda de la práctica mediapipe
no está (solo hace falta dentro del contenedor). Es el mismo motivo por el que `tools/probar_detector.py` importa el
fichero suelto y no el paquete (lo dice su comentario).

**Causa.** El `__init__.py` del paquete carga dependencias que el procesador no necesita.

**Arreglo.** Darle a pdoc el **nombre del módulo** desde su carpeta, como hacen las herramientas, sin tocar la app. Con
`python -m pdoc` y no con `pdoc` a secas: `python -m` añade la carpeta actual a las rutas donde Python busca los módulos,
y el programa `pdoc` no. Con `pdoc --docformat google detector_stand` desde esa misma carpeta sale
`ValueError: No modules found matching spec: detector_stand` (salida real). La orden buena:

```sh
cd app/backend/processors                                         # la carpeta del procesador
python -m pdoc --docformat google detector_stand -o ../../../docs/api   # documenta el módulo suelto en docs/api
```

**Cómo se comprueba.** Se genera `docs/api/detector_stand.html` sin avisos, con las secciones de argumentos, valores
devueltos y excepciones de cada método.

**Segundo hallazgo, al revisar el HTML generado.** pdoc enseña el **valor** de cada constante del módulo. `MODELO` se
calculaba con `os.path.dirname(__file__)`, así que la página mostraba la ruta absoluta del equipo donde se generó
(con el nombre de usuario). Arreglo: `MODELO = os.environ.get("STAND_MODELO", "assets/stand.onnx")`, una ruta relativa a
`app/backend`, que es la carpeta de trabajo del contenedor (`/app`). Comprobado: la página ya no contiene la ruta, y la
app arrancada con `docker compose -f docker-compose.lite.yml up --build -d` carga el modelo y la operación 9 dibuja
cajas.

## 2. Cajas con coordenadas fuera del fotograma

**Síntoma.** Al comparar las detecciones del procesador sobre las 40 imágenes de la prueba aparte, algunas cajas tenían
coordenadas negativas o mayores que el tamaño de la imagen:

```console Salida real (resumida: 3 de 17 cajas, puntuaciones a 3 decimales)
4ee0ff6dfabf8303.jpg (-12, 3, 625, 369, 1, 0.818) (imagen 640x480)
4191193b13f43ec9.jpg (-2, 153, 343, 642, 0, 0.907) (imagen 480x640)
c097b6e1ae80fc02.jpg (3, 173, 482, 647, 2, 0.431) (imagen 480x640)
```

**Hipótesis.** Error al deshacer el *letterbox* (escala o relleno mal restados).

**Prueba.** Si fuera el *letterbox*, todas las cajas estarían desplazadas, también las del centro. No lo están: solo se
salen cajas de **fruta cortada por el borde** de la foto, y como mucho 12 px. El modelo predice la caja del objeto
entero, también la parte que queda fuera de la imagen. La hipótesis se descarta.

**Causa.** El posprocesado no limitaba las coordenadas al fotograma. En la app no se nota (OpenCV dibuja hasta el
borde), pero quien use las coordenadas (un recorte, una cuenta de área) recibe valores imposibles.

**Arreglo.** En `posprocesar`, recortar cada caja con `np.clip` a `[0, ancho − 1] × [0, alto − 1]`.

**Cómo se comprueba.** Las 40 imágenes otra vez: 17 de las 94 detecciones cambian, y solo en la coordenada que se
salía; clases y puntuaciones, idénticas. La precisión y la exhaustividad por clase del cuaderno 02 no cambian.
