# La mesa de fruta · detector del stand (ejemplo común de DCSW, proyecto 1)

Ejemplo común del taller del proyecto 1 de DCSW. **No se puede elegir como detector.** Este `README.md` es el modelo
de la plantilla del componente: los apartados, con estos números y estos títulos, son los mismos en todos los
proyectos.

## 1. Qué hace

Un stand de demostración con una mesa de fruta: el visitante deja una pieza delante de la cámara y la pantalla la
reconoce y la recuadra. El componente es un **procesador** de la app de la feria (perfil ligero): la operación 9, que
ejecuta un detector YOLO entrenado con 3 clases, `manzana`, `platano` y `naranja`, exportado a ONNX.

**Objetivo medible** (sobre la prueba aparte de 40 imágenes, `datos/prueba/`):

| Medida | Objetivo | Resultado |
|---|---|---|
| Precisión de cada clase | ≥ 0,70 | manzana 0,85 · plátano 0,83 · naranja **0,62** |
| Exhaustividad de cada clase | ≥ 0,70 | manzana 0,81 · plátano **0,65** · naranja 0,86 |
| FPS en la app (cabecera de la página) | ≥ 10 | 13,9–14,9 |

Se cumple en manzana y en los FPS; no en plátano ni en naranja. Por qué, en el apartado 8. Detalle en
`notebooks/02_evaluacion.ipynb`.

## 2. Requisitos

- **Para la app:** Docker con Compose, los puertos 80 y 8000 libres y conexión a internet la primera vez.
- **Para los cuadernos y las herramientas:** el entorno de conda de la práctica (`environment.yml`: Python 3.12,
  onnxruntime 1.17.0, NumPy 1.26.4, Pandas, Matplotlib, ultralytics 8.4.236 y pdoc).

```sh
conda env create -f environment.yml          # crea el entorno dcsw-pry1 (una vez)
conda activate dcsw-pry1                     # lo activa
```

## 3. Instalación y arranque

Desde la raíz del repositorio (si lo has descargado de la carpeta de Drive del curso, la carpeta `mesa_fruta`):

```sh
curl -L -o app/backend/assets/yolo26n.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt   # modelo de la operación 3 (5,3 MB): no va en el repositorio
sha256sum app/backend/assets/yolo26n.pt                       # debe empezar por 9b09cc8bf347
cd app                                                        # carpeta de la app
docker compose -f docker-compose.lite.yml up --build -d       # construye y arranca el perfil ligero (la primera vez, varios minutos)
curl -s http://localhost:8000/health                          # "operations" debe incluir el 9
```

Para parar: `docker compose -f docker-compose.lite.yml down`, desde `app/`.

## 4. Uso

Abre <http://localhost> en el navegador, permite el uso de la cámara y pulsa la tecla **9** o el botón **«Stand»**.
Se ve una caja por pieza de fruta, con la clase y su puntuación (de 0 a 1), y abajo el número de objetos y la latencia
de inferencia (mediana de las 30 últimas). **Sin cámara**, elige «Fitxer de vídeo…» en el selector de la cabecera con
un vídeo de la prueba aparte, que se crea así desde `app/backend`:

```sh
python tools/hacer_video.py ../../datos/prueba/images /tmp/prueba.webm   # 2 s por imagen, 640 × 480, WebM (VP8)
```

![La operación 9 del stand funcionando en la aplicación](capturaRealOp9.png)

Captura real de la app con cámara simulada (Chrome sin interfaz y un vídeo hecho con imágenes de la prueba aparte).

**Probar el componente fuera de la app** (sin Docker ni navegador), desde `app/backend`:

```sh
python tools/probar_detector.py assets/stand.onnx ../../datos/prueba/images /tmp/salida   # dibuja las cajas en cada imagen
```

## 5. El modelo

| | |
|---|---|
| Fichero | `app/backend/assets/stand.onnx` (9,4 MB) |
| De dónde sale | YOLO26n preentrenado, reentrenado con `notebooks/01_entrenamiento.ipynb`: 640 px, 100 épocas, semilla 0, CPU; `best.pt` de la época 49 |
| Clases | `{0: 'manzana', 1: 'platano', 2: 'naranja'}` (metadatos `names`; sin tilde porque `cv2.putText` no la dibuja) |
| Entrada | `[1, 3, 640, 640]`: un fotograma, 3 canales RGB, 640 × 640, valores de 0 a 1 |
| Salida | `[1, 7, 8400]`: 4 coordenadas de caja + 3 puntuaciones de clase, para 8400 candidatas |
| IR y opset | IR 8 · opset 17 |
| Versiones | Exportado con ultralytics 8.4.236 (torch 2.6.0); ejecutado con onnxruntime 1.17.0 |

Curvas del entrenamiento en `notebooks/runs/detect/runs/stand/results.csv` (lo guarda el cuaderno 01); dataset, fuente
y licencia en `docs/dataset.md`.

## 6. Cómo se integra

El procesador cumple el contrato de la app, `process(frame BGR) -> frame BGR del mismo tamaño`, y se engancha en los
cinco sitios de la app, marcados en el código con su número (busca `①` en VSCode):

| Sitio | Fichero | Qué se ha añadido para la operación 9 |
|---|---|---|
| ① | `app/backend/main.py` | `import` de `DetectorStandProcessor` y su atributo en `AppState` (líneas 35 y 57) |
| ② | `app/backend/main.py` | Su carga en `lifespan` (línea 93) |
| ③ | `app/backend/main.py` | La rama `elif op == 9` en `process_frame` (línea 268) |
| ④ | `app/backend/main.py` | El 9 en `VALID_OPS` (línea 47) |
| ⑤ | `app/frontend/static/index.html` y `app.js` | El botón `data-op="9"` (línea 93) y `9: "Stand"` en `OP_NAMES` (línea 58) |

**Para llevar este procesador a otra copia de la app:** copia `app/backend/processors/detector_stand.py` y
`app/backend/assets/stand.onnx`, añade los cinco sitios de la tabla y reconstruye con
`docker compose -f docker-compose.lite.yml up --build -d`. El procesador solo depende de onnxruntime, NumPy y OpenCV,
que ya están en el perfil ligero.

**Para añadir un procesador nuevo:** crea su fichero en `app/backend/processors/` con una clase que tenga
`process(frame) -> frame` y repite los cinco sitios con su número de operación.

## 7. Parámetros

| Variable de entorno | Valor | Qué hace |
|---|---|---|
| `STAND_CONF` | `0.40` | Umbral de confianza: se descartan las candidatas con puntuación menor |
| `STAND_IOU` | `0.45` | Umbral de solape del NMS: de dos cajas que solapan más que esto, se queda la de más puntuación |
| `STAND_MODELO` | `assets/stand.onnx` | Ruta del modelo, relativa a `app/backend` (en el contenedor, `/app`) |

El tamaño de entrada y las clases **no son parámetros**: el procesador los lee del modelo al arrancar. Para cambiar un
umbral, añádelo en `app/docker-compose.lite.yml`, servicio `backend`, apartado `environment` (por ejemplo,
`- STAND_CONF=0.50`), y vuelve a arrancar. La línea de arranque del backend muestra los valores en uso:

```sh
docker logs feria_backend_lite 2>&1 | grep DetectorStand     # desde app/: entrada, clases y umbrales cargados
```

## 8. Limitaciones

- **Plátano** (exhaustividad 0,65): en Open Images muchos racimos están anotados plátano a plátano y el modelo marca el
  racimo como un solo objeto.
- **Naranja** (precisión 0,62): 8 de sus 19 falsos positivos salen de una sola imagen con caramelos naranjas.
- **La prueba aparte no son fotos de un stand**, sino fotos de Open Images elegidas por parecerse a uno: la fruta
  ocupa más parte de la imagen que en el entrenamiento.
- Entrenado en CPU, sin GPU: 1 h 45 min para 100 épocas.

Detalle en `docs/limitaciones.md`. Errores encontrados y cómo se resolvieron, en `docs/depuracion.md`.

## 9. Documentación de la API

Generada con pdoc a partir de los *docstrings* del procesador, en `docs/api/detector_stand.html`. Se regenera así:

```sh
cd app/backend/processors                                         # la carpeta del procesador
python -m pdoc --docformat google detector_stand -o ../../../docs/api   # documenta el módulo suelto en docs/api
```

Se ejecuta desde la carpeta del procesador, con el nombre del módulo (no con la ruta del fichero) y con
`python -m pdoc` (no con `pdoc` a secas): por qué, en `docs/depuracion.md`, entrada 1.

🖼 img/pdoc_detector_stand.png

## 10. Decisiones

En `docs/decisiones.md`: las librerías del procesador (onnxruntime frente a ultralytics, con medidas) y el modelo
elegido (tamaño de entrada y época).

## 11. Versiones

Historia en git con un commit por paso del trabajo. La versión entregada lleva la etiqueta `v1.0`:

```sh
git tag -a v1.0 -m "Versión entregada"      # etiqueta anotada sobre el último commit
git push origin v1.0                        # las etiquetas no se suben con git push: hay que subirlas aparte
```

## 12. Uso de IA

El ejemplo común es material del profesor: cada cifra de este `README.md` se ha ejecutado y comprobado. **En tu
proyecto, este apartado es tu declaración de uso de IA.**

**Código que no es mío:** la app de la feria (FeriaEstudiante, perfil ligero), del material del módulo; el procesador
parte del ejemplo común del taller.
