# Dataset — Stand de floristería

## 1. Fuente
- **Origen:** Subconjunto descargado de [Open Images Dataset v7](https://googleapis.com) (clases originales mapeadas a `rosa`, `lirio`, `girasol` y `lavanda`).
- **Fecha de descarga:** 29/12/2026.
- **Trazabilidad:** El identificador único (`image_id`), autor, licencia, enlace directo y página original de cada una de las 144 imágenes incluidas en entrenamiento y validación están registrados en [`datos/CREDITOS.csv`](../datos/CREDITOS.csv).

## 2. Licencia
- **Licencia de las imágenes:** Las imágenes proceden de Open Images v7 bajo licencia **Creative Commons Attribution 2.0 Generic (CC BY 2.0)**, cuyos términos oficiales pueden consultarse en [creativecommons.org/licenses/by/2.0/](https://creativecommons.org/licenses/by/2.0/).
- **Obligaciones cumplidas:** La licencia CC BY 2.0 permite copiar, redistribuir y adaptar el material para cualquier fin siempre que se reconozca la autoría, se enlace la licencia y se indiquen los cambios realizados. En este proyecto se cumple mediante el registro individualizado de autor, licencia y URL original en `datos/CREDITOS.csv`, además de documentar el reetiquetado manual realizado en CVAT.

## 3. Contenido
El conjunto de entrenamiento y validación consta de **144 imágenes** repartidas en un **80 % para entrenamiento (`train`)** y un **20 % para validación (`val`)**, con **4 clases** (`rosa`, `lirio`, `girasol`, `lavanda`) en formato YOLO (`datos/dataset/data.yaml`):

| Carpeta | Imágenes | Proporción | Función |
| :--- | :---: | :---: | :--- |
| `datos/dataset/train/images` | 115 | 79,9 % | Ajustar los pesos del modelo durante el entrenamiento |
| `datos/dataset/val/images` | 29 | 20,1 % | Evaluar cada época y seleccionar el mejor modelo (`best.pt`) |
| `datos/prueba/images` *(Paso 4)* | *Pendiente* | — | Evaluación final independiente en condiciones de stand |
| **Total (train + val)** | **144** | **100 %** | — |

**Recuento de cajas anotadas por clase (train + val):**

| ID | Clase | Cajas anotadas | Mínimo exigido (R2) |
| :---: | :--- | :---: | :---: |
| 0 | `rosa` | 90 | 40 |
| 1 | `lirio` | 96 | 40 |
| 2 | `girasol` | 151 | 40 |
| 3 | `lavanda` | 278 | 40 |
| — | **Total** | **615** | **160** |

## 4. Datos personales
- **Revisión manual en CVAT:** Se inspeccionaron una a una las 153 imágenes iniciales descargadas antes de realizar la partición.
- **Imágenes descartadas:** Se eliminaron **9 imágenes** del lote inicial por no cumplir los criterios del stand (presencia de personas o partes del cuerpo no permitidas, ilustraciones en lugar de flores reales o imágenes no válidas), dejando **144 imágenes** finales libres de datos personales (únicamente contienen flores, fondos neutros o naturales y, puntualmente, manos sujetando una flor).

## 5. Limitaciones conocidas
- **Desequilibrio entre clases:** La clase `lavanda` acumula 278 cajas (frente a 90 de `rosa` o 96 de `lirio`) debido a que en los ramos densos cada espiga floral individual lleva su propia caja. Esto puede hacer que el modelo tenga mayor sensibilidad hacia `lavanda` que hacia las clases con menos ejemplos.
- **Ligero desenfoque en planos secundarios:** Alrededor de un 5 % de las cajas corresponden a flores situadas en segundo plano con desenfoque ligero (*bokeh*), lo que ayuda a tolerar el desenfoque real de cámara en directo, pero puede reducir ligeramente la precisión en flores lejanas o pequeñas.
- **Diferencia de dominio respecto al stand:** Las imágenes proceden de fotografías variadas de Open Images (exteriores y estudio), por lo que su iluminación y fondo difieren parcialmente de la mesa de feria (que se evaluará específicamente con las 30 imágenes propias de `datos/prueba/` en el Paso 4).
