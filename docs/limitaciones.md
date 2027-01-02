# Limitaciones conocidas — Stand de floristería

## 1. Baja exhaustividad en espigas de `lavanda` y ramos agrupados

- **Qué limita.** El criterio de etiquetado entre particiones y la oclusión parcial en ramos densos reducen la tasa de detección (exhaustividad) en ciertas clases.
- **Medida.** **Lavanda (exhaustividad `0,10`; 3 aciertos y 27 falsos negativos).** Origen: datos. La causa más probable es un criterio de anotación distinto: en entrenamiento se anotó cada espiga (caja mediana: 1,5 % de la imagen) y en la prueba, ramos enteros como una sola caja (9,8 %). El modelo aprendió a buscar espigas, y una detección de una espiga no alcanza IoU ≥ 0,5 con la caja de un ramo. No se ha reanotado la prueba después de ver los resultados. La mejora sería unificar el criterio y volver a entrenar y evaluar. Por otro lado, en ramos densos de `girasol` (`0,55`) y `rosa` (`0,59`), el solapamiento de cabezas florales provoca falsos negativos cuando varias instancias quedan parcialmente ocultas.
- **Por qué no depende de ti.** En la captura real de un mostrador de floristería, los ramos comerciales presentan flores agrupadas y solapadas desde distintos ángulos que no siempre pueden separarse físicamente ni resolverse con una arquitectura ligera (`yolo26n`) sin perder velocidad en CPU.
- **Qué harías con más recursos.** Unificaría el criterio de anotación de `lavanda` entre `train`, `val` y `prueba` (etiquetando siempre espigas individuales o siempre ramos completos), volvería a entrenar y evaluar el modelo, y ampliaría el dataset propio con más tomas de ramos densos y flores de perfil.

## 2. Velocidad de fotogramas en la aplicación (`6,3 FPS` frente a `10 FPS`)

- **Qué limita.** La ejecución en CPU sin GPU dedicada junto con la codificación JPEG/Base64 y el envío continuo por WebSocket entre el navegador y el contenedor Docker.
- **Medida.** La inferencia pura ONNX tarda `69,0 ms` fuera de la app (`tools/medir_tiempos.py`) y `75 ms` de mediana dentro de ella (`~13,3 FPS` teóricos), pero la tasa efectiva en la cabecera de la app (`capturaRealOp9.png`) se sitúa en **`6,3 FPS`** frente a los `10 FPS` pedidos en `mi_plan.md`.
- **Por qué no depende de ti.** El portátil del stand carece de GPU compatible con CUDA/TensorRT y la arquitectura WebSocket pertenece a la aplicación base de la feria.
- **Qué harías con más recursos.** Desplegaría el backend sobre GPU con `CUDAExecutionProvider` en `onnxruntime` (o TensorRT) para bajar la inferencia de `15 ms` y alcanzar los `15 FPS` (`TARGET_FPS`) que admite el frontend.
