# Dataset — Stand de floristería

## 1. Fuente
- **Conjunto de entrenamiento y validación (`datos/dataset/`):** Subconjunto descargado de [Open Images Dataset v7](https://storage.googleapis.com/openimages/web/index.html) el **29/12/2026** (clases originales mapeadas a `rosa`, `lirio`, `girasol` y `lavanda`) y revisado/reetiquetado manualmente en CVAT. El identificador único (`image_id`), autor, licencia, enlace directo y página original de cada una de las 144 imágenes están registrados en [`datos/CREDITOS.csv`](../datos/CREDITOS.csv).
- **Conjunto de prueba aparte (`datos/prueba/`):** **41 fotografías propias** tomadas con teléfono móvil el **30/12/2026** sobre una mesa en condiciones simuladas de stand de floristería (flores individuales y combinadas, distintos ángulos, distancias e iluminación interior), anotadas manualmente en CVAT. En lavanda el criterio no fue el mismo: en entrenamiento se anotó cada espiga y en prueba los ramos compactos se anotaron como un solo bloque.

## 2. Licencia
- **Imágenes de Open Images v7 (`datos/dataset/`):** Publicadas bajo licencia **Creative Commons Attribution 2.0 Generic (CC BY 2.0)**, cuyos términos oficiales pueden consultarse en [https://creativecommons.org](https://creativecommons.org/licenses/by/2.0/). Esta licencia permite copiar, redistribuir y adaptar el material para cualquier fin siempre que se reconozca la autoría, se enlace la licencia y se indiquen los cambios realizados, obligación que se cumple mediante el registro individualizado en `datos/CREDITOS.csv` y la documentación del reetiquetado en CVAT.
- **Imágenes propias de prueba (`datos/prueba/`):** Obra propia del autor del proyecto (Pablo López Mollá), cedida para uso educativo, evaluación y reproducción del proyecto bajo licencia **Creative Commons Attribution 4.0 International (CC BY 4.0)** ([https://creativecommons.org](https://creativecommons.org/licenses/by/4.0/)).

## 3. Contenido
El dataset completo consta de **185 imágenes** organizadas en tres particiones con **4 clases** (`0: rosa`, `1: lirio`, `2: girasol`, `3: lavanda`) en formato YOLO (`datos/dataset/data.yaml`):

| Carpeta | Imágenes | Proporción (train/val) | Función |
| :--- | :---: | :---: | :--- |
| `datos/dataset/train/images` | 115 | 79,9 % | Ajustar los pesos del modelo durante el entrenamiento |
| `datos/dataset/val/images` | 29 | 20,1 % | Evaluar cada época, evitar sobreajuste y elegir `best.pt` |
| `datos/prueba/images` | 41 | — *(aparte)* | Evaluación final independiente en condiciones reales de stand |
| **Total** | **185** | — | — |

**Recuento de cajas anotadas por clase en cada partición:**

| ID | Clase | Cajas `train + val` | Mínimo exigido (R2) | Cajas `prueba` | Total cajas |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 0 | `rosa` | 90 | 40 | 32 | **122** |
| 1 | `lirio` | 96 | 40 | 21 | **117** |
| 2 | `girasol` | 151 | 40 | 71 | **222** |
| 3 | `lavanda` | 278 | 40 | 30 | **308** |
| — | **Total** | **615** | **160** | **154** | **769** |

## 4. Datos personales
- **Revisión de entrenamiento y validación:** Se inspeccionaron una a una las 153 imágenes iniciales descargadas de Open Images antes de particionar. Se eliminaron **9 imágenes** por contener personas, ilustraciones o no representar flores reales, dejando **144 imágenes** libres de datos personales.
- **Revisión de prueba aparte:** Se capturaron 52 fotografías propias sobre mesa en interior sin presencia de personas ni reflejos identificables. Tras revisarlas una a una para eliminar tomas duplicadas, desenfocadas o flores artificiales, se seleccionaron **41 imágenes** finales completamente libres de datos personales.

## 5. Limitaciones conocidas
- **Desequilibrio entre clases:** En `train + val`, `lavanda` acumula 278 cajas (frente a 90 de `rosa` o 96 de `lirio`) porque en ramos densos se anotó cada espiga visible. En `prueba`, `girasol` acumula 71 cajas al incluir ramos con múltiples cabezas florales pequeñas.
- **Variación de agrupación en lavanda y girasol:** En `prueba` conviven espigas sueltas de lavanda con ramos compactos atados (anotados en bloque por su zona floral morada), así como girasoles grandes aislados y ramos con cabezas pequeñas o parcialmente ocluidas, lo que puede provocar falsos negativos en instancias pequeñas o agrupadas.
- **Ligero desenfoque en planos secundarios:** Alrededor de un 10 % de las cajas de entrenamiento corresponden a flores en segundo plano con desenfoque ligero (*bokeh*), útil frente al desenfoque de cámara pero susceptible de reducir la precisión en bordes poco nítidos.
- **Diferencia de dominio entre particiones:** `train` y `val` provienen de fotografías variadas de Open Images (exteriores y estudio), mientras que `prueba` se tomó en mesa interior con iluminación doméstica simulando el stand real.
