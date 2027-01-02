# Floristería · Detector del stand

## 1. Qué hace

Stand interactivo de **floristería** para la Feria del Estudiante: reconoce y recuadra cuatro clases de flores (`rosa`, `lirio`, `girasol`, `lavanda`) sobre la mesa mediante la **operación 9 (`Stand`)** de la aplicación web de la feria, ejecutando un modelo YOLO propio exportado a ONNX en CPU.

**Objetivo medible** (fijado antes de entrenar en [`mi_plan.md`](mi_plan.md) el `19/12/2026`, requisito R1) y resultado sobre la prueba aparte (`41` imágenes en [`notebooks/02_evaluacion.ipynb`](notebooks/02_evaluacion.ipynb)):

- **Precisión mínima por clase (`≥ 0,75`):** **CUMPLE en las 4 clases** (`rosa 0,95`, `girasol 0,89`, `lirio 0,88`, `lavanda 0,75`).
- **Exhaustividad mínima por clase (`≥ 0,70`):** **NO CUMPLE** (`lirio 0,67`, `rosa 0,59`, `girasol 0,55`, `lavanda 0,10`).
- **Velocidad en la app (`≥ 10 FPS`):** **NO CUMPLE en flujo completo (`6,3 FPS` en `capturaRealOp9.png`)**, aunque la inferencia pura ONNX en CPU tarda `75 ms` de mediana en la app (`69,0 ms` fuera de ella, ~13,3–14,5 FPS teóricos).

---

## 2. Requisitos

- **Para ejecutar la aplicación:** Docker con Docker Compose (`docker compose`), puertos `80` (frontend Nginx) y `8000` (backend FastAPI) libres, y conexión a internet la primera vez para descargar el modelo de la operación 3 y construir la imagen del contenedor.
- **Para ejecutar los cuadernos y herramientas de prueba/documentación:** entorno Python `3.12` creado desde [`environment.yml`](environment.yml):
  ```bash
  conda env create -f environment.yml
  conda activate dcsw-pry1
  ```
- **Librerías del procesador (`app/backend/processors/detector_stand.py`):** no importa `ultralytics` ni `torch`; únicamente utiliza las librerías del perfil ligero de la app (versiones verificadas en mi entorno):
  - `onnxruntime 1.17.0`
  - `numpy 1.26.4`
  - `opencv-python (cv2) 4.11.0`

---

## 3. Instalación y arranque

Desde la raíz del repositorio (`stand_floristeria/`):

```bash
# 1. Descargar el modelo base YOLO26n que necesita la operación 3 (no se versiona en git)
curl -L -o app/backend/assets/yolo26n.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt

# 2. Comprobar su huella SHA-256 (debe empezar por 9b09cc8bf347)
sha256sum app/backend/assets/yolo26n.pt

# 3. Entrar en la carpeta de la app, construir y arrancar el perfil ligero en segundo plano
cd app
docker compose -f docker-compose.lite.yml up --build -d

# 4. Esperar unos 30 s al healthcheck y verificar que el backend está healthy y cargó las 4 clases
curl -s http://localhost:8000/health
docker logs feria_backend_lite 2>&1 | grep -E 'DetectorStand\]|listo'
```

Abre `http://localhost` en el navegador (o usa `FERIA_HTTP_PORT=8080 docker compose -f docker-compose.lite.yml up --build -d` y abre `http://localhost:8080` si el puerto `80` está ocupado). Para detener los contenedores desde `app/`:

```bash
docker compose -f docker-compose.lite.yml down
```

---

## 4. Uso

1. En `http://localhost`, pulsa la **tecla `9`** o haz clic en el botón **`Stand`** del panel derecho.
2. En pantalla aparecen las cajas delimitadoras con color fijo por especie, el nombre de la flor y su puntuación de confianza; abajo se muestra el número de objetos y la latencia mediana de las últimas 30 inferencias (`75 ms`), y arriba en la cabecera los `FPS` totales (`6,3 FPS`).
3. **Prueba sin cámara (vídeo grabado):** selecciona **`Fitxer de vídeo...`** en la cabecera de la app y carga `/tmp/prueba.webm` (generado a partir de las 41 fotos de `datos/prueba/images/` a `0,5 fps` con `ffmpeg` en VP8/WebM). Las operaciones `2` (*Cares ocultes*), `3` (*Objectes*) y `8` (*Grisos*) siguen funcionando con normalidad. Para crear el video desde `app/backend`, con el entorno Python activado:	
   ```bash
   python tools/hacer_video.py ../../datos/prueba/images /tmp/prueba.webm
   ```

![Operación 9 del stand de floristería funcionando](capturaRealOp9.png)

4. **Prueba fuera de la app (sin Docker ni WebSocket):** desde `app/backend`, con el entorno Python activado:
   ```bash
   python tools/probar_detector.py assets/stand.onnx ../../datos/prueba/images /tmp/salida_prueba
   ```

---

## 5. El modelo

- **Fichero:** `app/backend/assets/stand.onnx` (`9,4 MB`).
- **Origen y entrenamiento:** variante **`yolo26n.pt`** entrenada en Google Colab (GPU) durante **`200` épocas** con tamaño de entrada **`640 × 640`** píxeles ([`notebooks/01_entrenamiento.ipynb`](notebooks/01_entrenamiento.ipynb)). Se exportó el *checkpoint* óptimo **`best.pt` correspondiente a la época `120`** (`mAP50-95 = 0,449`, `mAP50 = 0,648` en validación). El origen, las licencias y el recuento de las `185` imágenes (`115` train, `29` val, `41` prueba) están en [`docs/dataset.md`](docs/dataset.md) y [`datos/CREDITOS.csv`](datos/CREDITOS.csv).
- **Clases (metadatos del ONNX):** `{0: 'rosa', 1: 'lirio', 2: 'girasol', 3: 'lavanda'}`.
- **Tensores y formato:** entrada `images` de forma **`[1, 3, 640, 640]`** (`float32` RGB normalizado en `[0, 1]`); salida `output0` de forma **`[1, 8, 8400]`** (`4` coordenadas `cx, cy, w, h` + `4` puntuaciones de clase para `8400` candidatas); formato **IR 8 · `opset 17`**, exportado con `ultralytics 8.4.236` y ejecutado con `onnxruntime 1.17.0`.
- **Curvas de entrenamiento:** registradas época a época en [`notebooks/runs/detect/runs/stand/results.csv`](notebooks/runs/detect/runs/stand/results.csv) (parámetros en `args.yaml`).

---

## 6. Cómo se integra

El procesador `DetectorStandProcessor` cumple el contrato de la aplicación **`process(frame: np.ndarray) -> np.ndarray`** (recibe un fotograma BGR `uint8` `(alto, ancho, 3)` y devuelve otro del mismo tamaño y tipo) y está conectado en los **cinco puntos** de la app:

| Sitio | Fichero | Línea(s) | Función / Bloque | Qué hace |
|---|---|---|---|---|
| **①** | `app/backend/main.py` | `35` y `57` | Import y `AppState` | Importa `DetectorStandProcessor` y reserva `detector_stand` en el estado global. |
| **②** | `app/backend/main.py` | `93–94` | `lifespan` | Instancia `DetectorStandProcessor()` una sola vez al arrancar el servidor. |
| **③** | `app/backend/main.py` | `268–269` | `process_frame` | Enruta `elif op == 9:` hacia `state.detector_stand.process(frame)`. |
| **④** | `app/backend/main.py` | `47` | `VALID_OPS` | Incluye el `9` en `(2, 3, 8, 9)` para aceptar la operación en `/health` y `POST /operation/9`. |
| **⑤** | `app/frontend/static/index.html` y `app.js` | `93` y `58` | `ops-grid` y `OP_NAMES` | Define el botón `data-op="9"` y su etiqueta `"Stand"` en la interfaz web. |

- **Cómo llevar este procesador a otra copia de la app:** como es un componente autocontenido (un único fichero Python que solo depende de `onnxruntime`, `numpy` y `cv2` del perfil ligero más su archivo `.onnx`), basta con copiar `app/backend/processors/detector_stand.py` y `app/backend/assets/stand.onnx` a la otra copia, añadir los cinco sitios anteriores y reconstruir el contenedor.
- **Cómo añadir un procesador nuevo (operación `10`):** crear `app/backend/processors/mi_operacion.py` con una clase que exponga `process(self, frame: np.ndarray) -> np.ndarray` devolviendo un fotograma BGR del mismo tamaño, y añadir los mismos 5 puntos en `main.py` (import + atributo en `AppState`, carga en `lifespan`, rama `elif op == 10:` en `process_frame` y `10` en `VALID_OPS`), en `index.html` (`data-op="10"`) y en `app.js` (`10: "Nombre"` en `OP_NAMES`).

---

## 7. Parámetros

El procesador lee su configuración mediante variables de entorno (definidas en `app/docker-compose.lite.yml`, sección `environment` del servicio `backend`), mientras que el tamaño de entrada (`640`) y los nombres de las 4 clases se leen automáticamente de los metadatos de `stand.onnx`:

- **`STAND_CONF` (`0.35` por defecto):** umbral mínimo de confianza para conservar una detección. Se ajustó desde `0.40` a `0.35` tras comprobar que `0.40` dejaba 9 de las 41 imágenes sin detecciones y `0.25` introducía falsos positivos sobre la madera.
- **`STAND_IOU` (`0.45` por defecto):** umbral de intersección sobre unión (IoU) empleado en la supresión de no-máximos (`cv2.dnn.NMSBoxes`).
- **`STAND_MODELO` (`assets/stand.onnx` por defecto):** ruta relativa al directorio de trabajo `/app` del contenedor.

Para modificarlos sin tocar el código, edita `environment` en `app/docker-compose.lite.yml` (por ejemplo `- STAND_CONF=0.40`) y reinicia el servicio (`docker compose -f docker-compose.lite.yml up -d`). Puedes verificar los valores activos en el registro de arranque:

```bash
docker logs feria_backend_lite 2>&1 | grep DetectorStand
```

---

## 8. Limitaciones

- **Lavanda (exhaustividad `0,10`; 3 aciertos y 27 falsos negativos):** Origen: datos. La causa más probable es un criterio de anotación distinto: en entrenamiento se anotó cada espiga (caja mediana: 1,5 % de la imagen) y en la prueba, ramos enteros como una sola caja (9,8 %). El modelo aprendió a buscar espigas, y una detección de una espiga no alcanza IoU ≥ 0,5 con la caja de un ramo. No se ha reanotado la prueba después de ver los resultados. La mejora sería unificar el criterio y volver a entrenar y evaluar.
- **Flores de perfil o semicerradas (`lirio` `0,67`, `rosa` `0,59`):** el predominio de tomas frontales en el entrenamiento reduce la confianza en vistas laterales.
- **Velocidad efectiva en la app (`6,3 FPS` frente a `10 FPS`):** la ejecución en CPU sin GPU dedicada junto con la codificación JPEG/Base64 por WebSocket limita la tasa total de fotogramas, pese a que la inferencia ONNX pura tarda `75 ms` (`~13,3 FPS` teóricos).

El análisis detallado con sus cifras y propuestas de mejora con más recursos está en [`docs/limitaciones.md`](docs/limitaciones.md), y los errores resueltos durante el desarrollo en [`docs/depuracion.md`](docs/depuracion.md) (no quedan fallos de código sin resolver).

---

## 9. Documentación de la API

La documentación HTML de la API del procesador se genera automáticamente con `pdoc` a partir de sus *docstrings* en estilo Google y se encuentra en [`docs/api/detector_stand.html`](docs/api/detector_stand.html). Para regenerarla tras modificar algún *docstring*, ejecuta desde la raíz del repositorio:

```bash
cd app/backend/processors                                            # carpeta del procesador
python -m pdoc --docformat google detector_stand -o ../../../docs/api # escribe docs/api/detector_stand.html
```

---

## 10. Decisiones

Las decisiones técnicas del proyecto están razonadas en [`docs/decisiones.md`](docs/decisiones.md):

1. **Librerías del procesador:** ejecutar `stand.onnx` (`opset 17`) con **`onnxruntime 1.17.0` + NumPy + OpenCV** en lugar de `.pt` con `ultralytics`, por ser más rápido en mi CPU (**`69,0 ms`** frente a **`76,2 ms`** medidos con `tools/medir_tiempos.py`), evitar `torch` (> 700 MB) en el contenedor y mantener licencias permisivas.
2. **Modelo elegido:** entrenar **`yolo26n.pt`** a **`640 × 640` px** durante **`200` épocas** exportando **`best.pt` de la época `120`** (`mAP50-95 = 0,449`, evitando el sobreajuste posterior) y fijar **`STAND_CONF = 0.35`** para equilibrar precisión (`≥ 0,75` en las 4 clases) y exhaustividad.

---

## 11. Versiones

El desarrollo sigue una historia lineal en Git con un *commit* descriptivo por cada paso del plan, dejando fuera del repositorio mediante `.gitignore` los modelos `.pt`, las cachés `__pycache__/` y los pesos intermedios de `runs/`. La versión entregada lleva la **etiqueta anotada `v1.0`** creada y publicada desde la raíz del repositorio con:

```bash
git tag -a v1.0 -m "Versión entregada: stand de floristería (operación 9, ONNX opset 17 y documentación)"
git push origin main && git push origin v1.0
```

---

## 12. Uso de IA

- **Asistente de IA (Google):** utilizado como apoyo para revisar la redacción y estructura en Markdown de la documentación (`docs/depuracion.md`, `docs/decisiones.md`, `docs/limitaciones.md` y `README.md`), pulir los *docstrings* en estilo Google de `detector_stand.py` y resolver incidencias de entorno (`ffmpeg` para generar `/tmp/prueba.webm`). Todas las capturas de datos, anotaciones en CVAT, entrenamientos en Colab, pruebas con `probar_detector.py` y `medir_tiempos.py`, métricas en `02_evaluacion.ipynb` y verificaciones en Docker han sido ejecutadas y comprobadas por el autor.
- **Código reutilizado (citado):** la aplicación web de la feria (perfil ligero `app/`), la estructura base del procesador `app/backend/processors/detector_stand.py`, las herramientas de evaluación (`app/backend/tools/probar_detector.py`, `medir_tiempos.py`, `hacer_video.py`) y la plantilla de los cuadernos `notebooks/01_entrenamiento.ipynb` y `notebooks/02_evaluacion.ipynb` proceden del ejemplo común del taller *«La mesa de fruta»* (IES Dr. Lluís Simarro, curso 2026–27), adaptados al stand de floristería.
- **Claude (Anthropic):** guía paso a paso, revisión del repositorio y redacción propuesta de las explicaciones sobre el criterio de anotación de lavanda y la elección del umbral.

