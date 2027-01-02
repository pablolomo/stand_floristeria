# Decisiones técnicas — Stand de floristería

## 1. Librerías del procesador

**Contexto.** El detector del stand (`app/backend/processors/detector_stand.py`) se ejecuta en CPU dentro del contenedor Docker del servidor (`feria_backend_lite`) para cada fotograma recibido por WebSocket en la operación 9, reconociendo cuatro clases de flores (`rosa`, `lirio`, `girasol`, `lavanda`) sobre entradas de `640 × 640` píxeles.

**Opciones.**

| Criterio | `.pt` con `ultralytics` | `.onnx` (`opset 17`) con `onnxruntime` + NumPy + OpenCV |
|---|---|---|
| **Qué hace por mí / qué escribo yo** | Resuelve *letterbox*, inferencia y NMS internamente en una llamada (`model.predict()`). | `onnxruntime` ejecuta el grafo optimizado; yo implemento *letterbox*, normalización NCHW y posprocesado/NMS en NumPy y OpenCV (~35 líneas). |
| **Dependencias y peso** | Arrastra `torch`, `torchvision` y dependencias de `ultralytics` (> 700 MB en disco y mayor tiempo de importación). | Solo requiere `onnxruntime` (`1.17.0`, ~24 MB), `numpy` (`1.26.4`) y `opencv-python` (`4.11.0`), ya presentes en el perfil ligero. |
| **Licencia** | `AGPL-3.0` (*copyleft* fuerte; obliga a liberar el código derivado si se distribuye o sirve en red). | `MIT` (`onnxruntime`), `BSD` (`NumPy`) y `Apache 2.0` (`OpenCV`), todas permisivas. |
| **Riesgo de versiones / seguridad** | Los ficheros `.pt` usan `pickle` (requieren `weights_only=False` y son sensibles a cambios de versión de `ultralytics`). | Formato estándar abierto (IR 8, `opset 17`) independiente de PyTorch, con metadatos de entrada y clases incrustados. |

**Mi medida.** Ejecutando `python tools/medir_tiempos.py assets/stand.onnx ../../datos/prueba/images ../../notebooks/runs/detect/runs/stand/weights/best.pt` desde `app/backend` (mediana de 3 pasadas sobre las 41 imágenes de prueba en mi CPU):
- **`detectar()` con `.onnx` + `onnxruntime` (preprocesado + modelo + posprocesado):** **`69,0 ms`** (`65,8 ms` de `session.run` y `3,3 ms` —un 5 %— en Python).
- **`.pt` con `ultralytics` (preprocesado + modelo + NMS):** **`76,2 ms`**.
- El procesador `detector_stand.py` no importa `ultralytics` ni `torch`.

**Decisión.** Ejecutar el modelo exportado en formato ONNX (`app/backend/assets/stand.onnx`, `opset 17`) usando **`onnxruntime 1.17.0`** junto con **`NumPy 1.26.4`** y **`OpenCV 4.11.0`** por dos razones principales:
1. **Menor latencia en CPU (`69,0 ms` frente a `76,2 ms`, un 9,4 % más rápido)** gracias a la optimización del grafo completo que realiza `ort.InferenceSession` al arrancar.
2. **Contenedor ligero y licencia permisiva**, evitando instalar PyTorch (`torch` + `torchvision`) en el servidor de producción y eliminando las restricciones de la licencia `AGPL-3.0`.

**Cuándo la cambiaría.** Cambiaría a otro proveedor de ejecución de `onnxruntime` (como `CUDAExecutionProvider` o `OpenVINOExecutionProvider`) o a `ultralytics` con TensorRT si el stand pasara a ejecutarse en un equipo con GPU dedicada y necesitáramos superar los `15 FPS` con modelos más pesados, asumiendo a cambio una imagen Docker mucho mayor y dependencias ligadas al hardware. Documentación oficial consultada: [ONNX Runtime Python API (`InferenceSession` y `run`)](https://onnxruntime.ai/docs/api/python/api_summary.html).

---

## 2. El modelo elegido

**Contexto.** El objetivo fijado antes de entrenar en `mi_plan.md` es alcanzar una **precisión ≥ 0,75** y una **exhaustividad ≥ 0,70** en cada una de las cuatro clases (`rosa`, `lirio`, `girasol`, `lavanda`) y **≥ 10 FPS** en la app. El dataset consta de `144` imágenes anotadas (`115` en `train` y `29` en `val`, con al menos `40` cajas por clase) y `41` imágenes de prueba aparte (`datos/prueba/`), donde las espigas de lavanda y las flores en ramo ocupan una fracción pequeña del fotograma.

**Opciones.**

| Parámetro | Opción elegida | Alternativa considerada | Ventaja e inconveniente para el stand |
|---|---|---|---|
| **Variante de YOLO** | `yolo26n.pt` (*nano*) | `yolo26s.pt` (*small*) | `yolo26n` es la variante más ligera y rápida en CPU (`69,0 ms` fuera de la app); `yolo26s` mejoraría algo la exhaustividad en lavanda, pero duplicaría la latencia en CPU alejando aún más los FPS del objetivo. |
| **Tamaño de entrada** | `640 × 640` px | `416 × 416` px | `640` conserva el detalle fino de los pétalos y de las espigas delgadas de `lavanda`; bajar a `416` reduciría la latencia, pero degradaría aún más la detección de flores pequeñas. |
| **Épocas de entrenamiento** | `200` épocas (con selección automática de `best.pt`) | `100` épocas | Con un dataset de `115` imágenes de entrenamiento, `200` épocas dan margen suficiente para converger en Google Colab (GPU) y dejar que `ultralytics` guarde el mejor punto (`best.pt`). |
| **Umbral de confianza (`STAND_CONF`)** | `0,35` | `0,40` (por defecto) o `0,25` | `0,40` dejaba 9 de 41 fotos sin detecciones (sobre todo `lavanda` y flores de perfil); `0,25` introducía falsos positivos sobre la madera (`prueba_31.jpg`). `0,35` equilibra precisión (≥ 0,75 en las 4 clases) y exhaustividad. |

**Mi medida.** Analizando `notebooks/runs/detect/runs/stand/results.csv` y la evaluación en `notebooks/02_evaluacion.ipynb` sobre las `41` imágenes de prueba aparte:
- **Mejor época (`best.pt`):** **época `120`**, con **`mAP50-95 = 0,449`** y **`mAP50 = 0,648`** en validación.
- **Última época (`200`):** **`mAP50-95 = 0,401`** y **`mAP50 = 0,605`**, lo que confirma un ligero sobreajuste a partir de la época `120` que `best.pt` evita automáticamente.
- **Métricas en prueba aparte (`STAND_CONF = 0,35`):** Precisión `0,95` (`rosa`), `0,88` (`lirio`), `0,89` (`girasol`) y `0,75` (`lavanda`) —todas cumplen ≥ 0,75—; exhaustividad `0,59`, `0,67`, `0,55` y `0,10`; latencia mediana en la app `75 ms` y `6,3 FPS` (`capturaRealOp9.png`).

**Decisión.** Entrenar **`yolo26n.pt`** a **`640 × 640` píxeles** durante **`200` épocas** (exportando el checkpoint `best.pt` de la época `120` a `stand.onnx` con `opset 17`) y fijar el umbral del procesador en **`STAND_CONF = 0,35`** (manteniendo `STAND_IOU = 0,45`):
1. **`yolo26n` a `640 px`** ofrece el mejor compromiso entre resolución espacial para distinguir detalles florales y velocidad de inferencia en CPU (`69–75 ms`).
2. **`200` épocas con selección de `best.pt` (época `120`)** permite alcanzar el máximo `mAP50-95` (`0,449`) sin arrastrar el sobreajuste de las últimas 80 épocas.
3. **`STAND_CONF = 0,35`** recupera detecciones válidas de `lirio` y `lavanda` sin comprometer el objetivo de precisión (`≥ 0,75` en todas las clases).
> **Aviso sobre la medida:** el umbral `0,35` se eligió comparando resultados sobre la prueba aparte. Por eso la prueba no es una medida totalmente independiente y las cifras pueden ser algo optimistas. Lo correcto habría sido elegir el umbral con el conjunto de validación.


**Cuándo la cambiaría.** Reduciría el entrenamiento a `130–140` épocas (ya que a partir de la `120` no mejora la validación) y entrenaría la variante `yolo26s` con más capturas de espigas de `lavanda` y ramos densos si dispusiéramos de GPU en el equipo del stand para compensar el aumento de latencia y subir la exhaustividad por encima de `0,70`. El objetivo fijado en `mi_plan.md` el `19/12` (`precisión ≥ 0,75`, `exhaustividad ≥ 0,70`, `10 FPS`) **no se ha modificado** tras evaluar.

