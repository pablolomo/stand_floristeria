# Limitaciones conocidas — Stand de floristería

## 1. Baja exhaustividad en espigas de `lavanda` y ramos agrupados (`girasol`, `rosa`)

- **Qué limita.** El volumen y la variedad angular del dataset de entrenamiento (`144` imágenes entre `train` y `val`), así como el reducido tamaño relativo y bajo contraste de las espigas finas de lavanda frente a fondos oscuros.
- **Medida.** En la evaluación sobre la prueba aparte (`notebooks/02_evaluacion.ipynb`, `41` imágenes, `STAND_CONF = 0,35`), las cuatro clases cumplen el objetivo de precisión (`≥ 0,75`), pero la exhaustividad se queda por debajo del `0,70` fijado en `mi_plan.md`: `lavanda` alcanza `0,10` (`3` VP frente a `27` FN), `girasol` `0,55` (`39` VP, `32` FN), `rosa` `0,59` (`19` VP, `13` FN) y `lirio` `0,67` (`14` VP, `7` FN).
- **Por qué no depende de ti.** La disponibilidad de imágenes con licencia abierta (`Open Images V7`) limpias de personas y en condiciones similares a un stand es limitada, y el tiempo de captura y anotación manual en CVAT está acotado al calendario del proyecto. El código del detector y del posprocesado funciona correctamente.
- **Qué harías con más recursos.** Ampliaría el dataset propio hasta unas `300–400` imágenes incorporando tomas de perfil, flores semicerradas, ramos con oclusiones y espigas de lavanda sobre distintos fondos y distancias, y entrenaría la variante `yolo26s` para elevar la exhaustividad de todas las clases por encima de `0,70` manteniendo la precisión actual.

## 2. Velocidad de fotogramas en la aplicación (`6,3 FPS` frente a `10 FPS`)

- **Qué limita.** La capacidad de cómputo en CPU del equipo anfitrión (sin GPU dedicada) unida a la sobrecarga de codificación/decodificación JPEG en Base64 y envío por WebSocket entre el navegador y el contenedor Docker.
- **Medida.** Aunque la inferencia pura del modelo ONNX tarda **`69,0 ms`** fuera de la app (`tools/medir_tiempos.py`) y **`75 ms`** de mediana dentro de la app (equivalente a `~13,3 FPS` teóricos), la tasa efectiva medida en la cabecera de la aplicación tras estabilizarse (`capturaRealOp9.png`) es de **`6,3 FPS`** frente al objetivo de `10 FPS` fijado en `mi_plan.md`.
- **Por qué no depende de ti.** El portátil del stand no dispone de GPU compatible con CUDA/TensorRT y la arquitectura cliente-servidor mediante WebSocket forma parte de la aplicación base de la feria, que no debe modificarse.
- **Qué harías con más recursos.** Desplegaría el backend en un equipo con GPU dedicada habilitando `CUDAExecutionProvider` en `onnxruntime` (o exportando a TensorRT), lo que reduciría la inferencia por debajo de `15 ms` y permitiría alcanzar el tope de `15 FPS` (`TARGET_FPS`) del frontend.

