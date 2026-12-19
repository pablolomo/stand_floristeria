# Decisiones técnicas · La mesa de fruta

Dos registros, siempre con las mismas cinco partes: **Contexto**, **Opciones**, **Mi medida**, **Decisión** y
**Cuándo la cambiaría**. Las cifras son del equipo donde se ejecutó el ejemplo (CPU, sin GPU): en otro cambian los
milisegundos, pero la proporción debe parecerse.

**Cómo se han medido las cifras del registro 1:** sobre las 40 imágenes de `datos/prueba/`, 3 pasadas, mediana, con
el entorno de conda de la práctica (Python 3.12, onnxruntime 1.17.0, ultralytics 8.4.236, torch 2.6.0 CPU) y
`time.perf_counter()` alrededor de cada llamada: `app/backend/tools/medir_tiempos.py` (`.pt` frente a `.onnx`).

## 1. Librerías del procesador (2.h)

**Contexto.** El procesador de la operación 9 ejecuta un YOLO26n reentrenado con 3 clases en el servidor de la app, en
CPU, en cada fotograma (unos 15 por segundo). El modelo se entrena con ultralytics, que trae su propio pre y
posprocesado; para ejecutarlo hay que elegir con qué librerías.

**Opciones.**

| | ultralytics (`.pt`, sobre PyTorch) | onnxruntime + NumPy + OpenCV (`.onnx`) |
|---|---|---|
| Qué hace por mí | Todo: *letterbox*, modelo, NMS y coordenadas | Solo el modelo: el pre y el posprocesado los escribo yo |
| Dependencias que arrastra | torch, torchvision, ultralytics y las suyas | onnxruntime; NumPy y OpenCV ya los usa la app |
| Licencia | AGPL-3.0 (ultralytics) | MIT (onnxruntime), BSD (NumPy), Apache 2.0 (OpenCV) |
| Riesgo de versiones | La app venía con ultralytics 8.3.0, que no carga YOLO26 | El IR del `.onnx` tiene que ser 9 o menor para onnxruntime 1.17.0 |

**Mi medida.**

| Medida | `.pt` con ultralytics | `.onnx` con onnxruntime |
|---|---|---|
| Tiempo por imagen (preprocesado + modelo + NMS), mediana | 35,5 ms | 28,8 ms |
| Tiempo de `import` | 1,03 s | 0,11 s |
| Paquete principal instalado | `torch`: 711 MB | `onnxruntime`: 24 MB |
| Tamaño del fichero del modelo | 5 466 494 bytes | 9 854 299 bytes |

**Decisión.** **onnxruntime, NumPy y OpenCV** para el procesador. Es un 19 % más rápido que ultralytics, arranca 10
veces antes y arrastra 30 veces menos. Lo que cuesta, escribir el pre y el posprocesado, se queda en 30 líneas de código (`letterbox`, `preprocesar` y `posprocesar`). ultralytics se queda solo en el cuaderno de entrenamiento, donde su comodidad sí compensa.

**Cuándo la cambiaría.** Si el posprocesado creciera (por ejemplo, seguimiento de objetos entre fotogramas) y pasara
del 20 % del tiempo, buscaría una librería que ya lo haga en vez de escribirlo. Si cambiara de versión de onnxruntime,
volvería a medir antes de subir: es la librería que ejecuta la red.

## 2. El modelo elegido (3.a)

**Contexto.** Objetivo: precisión y exhaustividad ≥ 0,70 en cada clase sobre la prueba aparte y ≥ 10 FPS en la app.
Dataset: 300 imágenes de entrenamiento y 75 de validación; la fruta ocupa desde casi toda la imagen hasta piezas
pequeñas en una bandeja.

**Opciones.**

| | YOLO26n a 416 px, 50 épocas | YOLO26n a 640 px, 100 épocas | YOLO26s (variante mayor) |
|---|---|---|---|
| Ventaja que se esperaba | Rápido de entrenar y de ejecutar | Ve mejor las piezas pequeñas | Más capacidad |
| Inconveniente | Las piezas pequeñas quedan en pocos píxeles | Doble de latencia | Más lento; con 300 imágenes, riesgo de sobreajuste |

**Mi medida.** Los dos primeros, entrenados y medidos sobre la misma prueba aparte (`notebooks/02_evaluacion.ipynb`):

| Modelo | manzana P / R | plátano P / R | naranja P / R | Inferencia | FPS en la app |
|---|---|---|---|---|---|
| 416 px, 50 épocas | 1,00 / 0,56 | 0,79 / 0,65 | 0,62 / 0,94 | 13 ms | 15,0 |
| 640 px, 100 épocas | 0,85 / 0,81 | 0,83 / 0,65 | 0,62 / 0,86 | 26–27 ms | 13,9–14,9 |

Y la curva del entrenamiento de 640 px (`notebooks/runs/detect/runs/stand/results.csv`, que guarda el cuaderno 01): la mejor época es la **49**
(mAP50-95 0,512 sobre `val`), que es la que guarda `best.pt`. Después el mAP50-95 se queda en torno a 0,47 mientras la
pérdida de entrenamiento sigue bajando: sobreajuste.

**Decisión.** **YOLO26n a 640 px**, con el `best.pt` de la época 49. Con 416 px no cumplía en ninguna clase (manzana
se quedaba en R 0,56); con 640 cumple en manzana. Duplica la latencia, pero los FPS siguen por encima de 10. La
variante `n` porque cabe de sobra en CPU y el dataset es pequeño.

**Cuándo la cambiaría.** Si los FPS en el equipo del stand bajaran de 10, volvería a 416 px y aceptaría perder
exhaustividad en manzana. Al reentrenar, con `epochs=60` ahorraría cerca del 40 % del tiempo (1 h 45 min en CPU) sin
perder la mejor época. No subiría a YOLO26s sin antes arreglar las etiquetas de plátano (`docs/limitaciones.md`): el
fallo de esa clase no es de capacidad del modelo.
