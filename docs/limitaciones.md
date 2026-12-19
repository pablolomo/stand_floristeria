# Limitaciones · La mesa de fruta

Aquí solo va lo que falta por un recurso ajeno (imágenes, etiquetas, equipo). Los **errores del modelo** se comentan
en `notebooks/02_evaluacion.ipynb`
(los caramelos naranjas tomados por naranjas, por ejemplo), y no cumplir el objetivo en plátano y naranja es un
**resultado**, no una limitación.

## 1. Etiquetas de plátano pieza a pieza

```text
Qué limita:                   las etiquetas de Open Images: muchos racimos están anotados plátano a plátano,
                              y el modelo marca el racimo entero como un solo objeto.
Medida:                       exhaustividad de plátano 0,65 sobre la prueba aparte (objetivo 0,70), igual con
                              416 px y con 640 px: cambiar el modelo no la mueve.
Por qué no depende de mí:     las cajas vienen hechas en el dataset; volver a anotar 220 cajas de entrenamiento
                              y 37 de validación con un criterio único queda fuera del tiempo del proyecto.
Qué haría con más recursos:   reanotar los racimos con un criterio fijo (una caja por racimo, o una por pieza
                              visible en todos) y medir otra vez la exhaustividad de plátano en la misma prueba.
```

## 2. La prueba aparte no está hecha en un stand

```text
Qué limita:                   no hay fotos de una mesa de fruta real en un stand; la prueba son 40 fotos de
                              Open Images elegidas por parecerse a una (fruta entera, fuera del árbol, todas
                              las piezas anotadas).
Medida:                       40 imágenes de prueba (35 del split test y 5 del split validation de Open Images).
Por qué no depende de mí:     el ejemplo común tiene que poder repetirse con datos abiertos y licencia comprobada.
Qué haría con más recursos:   hacer 30 fotos de la mesa del stand con la cámara de la app y la luz de la feria,
                              y comparar precisión y exhaustividad por clase con las de esta prueba.
```

## 3. Entrenamiento en CPU

```text
Qué limita:                   el equipo no tiene GPU.
Medida:                       100 épocas a 640 px en 6320 s (1 h 45 min, unos 63 s por época), salida de
                              notebooks/01_entrenamiento.ipynb.
Por qué no depende de mí:     es el equipo disponible; Colab no se ha usado para no depender de su sesión.
Qué haría con más recursos:   con GPU, probar YOLO26s y más épocas y compararlos sobre la misma prueba aparte.
```
