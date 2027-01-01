"""
Detector del stand de floristería (operación 9): un YOLO propio exportado a ONNX (opset 17) y ejecutado con
onnxruntime para reconocer flores (`rosa`, `lirio`, `girasol`, `lavanda`).

No usa torch ni ultralytics: solo onnxruntime, NumPy y OpenCV.

Contrato de la app: `process(frame BGR) -> frame BGR del mismo tamaño`. Esta clase cumple ese contrato con un
modelo ONNX.

Cada fotograma pasa por cuatro etapas, un método cada una:

1. `preprocesar`: letterbox a `size × size`, BGR → RGB, HWC → NCHW, `float32` en.
2. `inferir`: el modelo; salida `[1, 4 + n_clases, N]` (`[1, 8, 8400]` con 4 clases y 640 px: cx, cy, w, h y
   la puntuación de cada flor).
3. `posprocesar`: filtro de confianza, NMS, deshacer el letterbox y recortar las cajas al fotograma.
4. `dibujar`: cajas, clase y puntuación, y una línea con el número de objetos y la latencia.

Parámetros (variables de entorno, se leen al importar):

- `STAND_CONF` (0.35): umbral de confianza.
- `STAND_IOU` (0.45): umbral de solape del NMS.
- `STAND_MODELO` (`assets/stand.onnx`): ruta del modelo.
"""
import ast
import os
import time
from collections import deque

import cv2
import numpy as np
import onnxruntime as ort

# Relativa a app/backend, que es la carpeta de trabajo del contenedor (/app). No se calcula con __file__: pdoc
# enseñaría la ruta absoluta del equipo donde se genera la documentación.
MODELO = os.environ.get("STAND_MODELO", "assets/stand.onnx")

CONF = float(os.environ.get("STAND_CONF", "0.35"))   # umbral de confianza
IOU = float(os.environ.get("STAND_IOU", "0.45"))     # umbral de solape para NMS

GRIS_RELLENO = 114          # el gris con el que YOLO rellena el letterbox al entrenar
ESCALA_PIXEL = 255.0        # los píxeles llegan en [0, 255] y el modelo los espera en [0, 1]
N_COORDENADAS = 4           # las 4 primeras filas de la salida son la caja (cx, cy, w, h); el resto, una por clase
VENTANA_LATENCIA = 30       # cuántas inferencias entran en la mediana que se ve en el vídeo

# Un color fijo por clase (BGR), para que la misma clase se vea siempre igual
COLORES = [
    (80, 50, 230),    # 0: rosa (rojo rosado intenso)
    (240, 220, 80),   # 1: lirio (cian claro / blanco azulado)
    (0, 220, 255),    # 2: girasol (amarillo brillante)
    (240, 120, 200),  # 3: lavanda (violeta claro)
]
BLANCO = (255, 255, 255)
FUENTE, TAM_FUENTE, GROSOR = cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
MARGEN = 12                 # píxeles entre el texto y el borde (o la caja)


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    """Redimensiona sin deformar y rellena con gris hasta `size × size`.

    Args:
        img: imagen BGR `uint8` de forma `(alto, ancho, 3)`.
        size: lado del cuadrado de salida (el tamaño de entrada del modelo).

    Returns:
        `(lienzo, r, left, top)`: el lienzo `uint8` `(size, size, 3)`, la escala aplicada y el relleno
        a la izquierda y arriba, en píxeles. Con `r`, `left` y `top` se deshace el cambio en `posprocesar`.
    """
    h, w = img.shape[:2]
    r = min(size / h, size / w)                       # escala que cabe en los dos ejes
    nh, nw = round(h * r), round(w * r)
    top, left = (size - nh) // 2, (size - nw) // 2    # relleno centrado
    lienzo = np.full((size, size, 3), GRIS_RELLENO, np.uint8)
    lienzo[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh))
    return lienzo, r, left, top

class DetectorStandProcessor:
    """Detecta flores del stand (`rosa`, `lirio`, `girasol`, `lavanda`) con un modelo ONNX propio.

    El tamaño de entrada y las clases se leen del propio modelo al crear el objeto: no se escriben a mano.

    Attributes:
        size: lado de la entrada del modelo, en píxeles (`640` en este stand).
        clases: `{índice: nombre}`, leído de los metadatos `names` del ONNX.
        tiempos: cola con las últimas `VENTANA_LATENCIA` latencias de `inferir`, en ms.
    """

    def __init__(self, ruta_modelo: str = MODELO):
        """Carga el modelo ONNX y lee de él el tamaño de entrada y las clases.

        Args:
            ruta_modelo: ruta del fichero `.onnx`.

        Raises:
            FileNotFoundError: si no existe el modelo en `ruta_modelo`.
            ValueError: si el número de clases de la salida no coincide con el de los metadatos.
        """
        if not os.path.exists(ruta_modelo):
            raise FileNotFoundError(f"No existe el modelo {ruta_modelo}: cópialo a backend/assets/")
        self.sesion = ort.InferenceSession(ruta_modelo, providers=["CPUExecutionProvider"])
        entrada = self.sesion.get_inputs()[0]
        self.nombre_entrada = entrada.name
        self.size = int(entrada.shape[2])             # imgsz de la exportación, grabado en el modelo

        # ultralytics guarda {0: 'clase', ...} en los metadatos del ONNX
        meta = self.sesion.get_modelmeta().custom_metadata_map
        self.clases = ast.literal_eval(meta["names"]) if "names" in meta else {}
        n_salida = self.sesion.get_outputs()[0].shape[1] - N_COORDENADAS
        if len(self.clases) != n_salida:
            raise ValueError(f"El modelo tiene {n_salida} clases y los metadatos {len(self.clases)}")

        self.tiempos = deque(maxlen=VENTANA_LATENCIA)
        print(f"[DetectorStand] {os.path.basename(ruta_modelo)} · entrada {entrada.shape} · "
              f"clases {self.clases} · conf {CONF} · iou {IOU}")

    def preprocesar(self, frame: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        """Convierte un fotograma BGR en el tensor de entrada del modelo.

        Args:
            frame: fotograma BGR `uint8` de forma `(alto, ancho, 3)`, de cualquier tamaño.

        Returns:
            `(x, r, left, top)`: `x` es `float32` de forma `(1, 3, size, size)` en RGB y rango;
            `r`, `left` y `top` son la escala y los rellenos de `letterbox`.
        """
        x, r, left, top = letterbox(frame, self.size)
        x = x[:, :, ::-1].transpose(2, 0, 1)[None]                # BGR -> RGB, HWC -> NCHW
        x = np.ascontiguousarray(x, dtype=np.float32) / ESCALA_PIXEL
        return x, r, left, top

    def inferir(self, x: np.ndarray) -> np.ndarray:
        """Ejecuta el modelo ONNX y guarda su latencia en `tiempos`.

        Args:
            x: tensor `float32` de salida de `preprocesar`, de forma `(1, 3, size, size)`.

        Returns:
            Matriz `float32` de forma `(1, 4 + n_clases, N)` (`(1, 8, 8400)` con 4 clases y 640 px):
            una columna por candidata.
        """
        t = time.perf_counter()
        y = self.sesion.run(None, {self.nombre_entrada: x})[0]
        self.tiempos.append((time.perf_counter() - t) * 1000)
        return y

    def posprocesar(self, y: np.ndarray, r: float, left: int, top: int,
                    alto: int, ancho: int) -> list[tuple[int, int, int, int, int, float]]:
        """Pasa de la salida cruda del modelo a las detecciones del fotograma.

        Filtra por `CONF`, aplica NMS con `IOU`, deshace el letterbox y recorta cada caja al fotograma.

        Args:
            y: matriz `float32` de salida de `inferir`, de forma `(1, 4 + n_clases, N)`.
            r: escala aplicada por `preprocesar`.
            left: relleno horizontal a la izquierda en píxeles.
            top: relleno vertical superior en píxeles.
            alto: alto del fotograma original en píxeles.
            ancho: ancho del fotograma original en píxeles.

        Returns:
            Lista `[(x0, y0, x1, y1, clase, puntuación)]` con coordenadas en píxeles del fotograma.
            Devuelve lista vacía `[]` si ninguna candidata supera `CONF`.
        """
        pred = y[0].T                                              # (N, 4 + n): una fila por candidata
        puntuaciones = pred[:, N_COORDENADAS:].max(axis=1)         # la mejor clase de cada candidata
        clases = pred[:, N_COORDENADAS:].argmax(axis=1)
        ok = puntuaciones > CONF
        if not ok.any():                                           # caso límite: nada por encima del umbral
            return []
        cajas, puntuaciones, clases = pred[ok, :N_COORDENADAS].copy(), puntuaciones[ok], clases[ok]
        cajas[:, 0] -= cajas[:, 2] / 2                             # centro -> esquina superior izquierda
        cajas[:, 1] -= cajas[:, 3] / 2

        # NMS: de varias cajas que solapan sobre el mismo objeto, se queda la de más puntuación
        indices = cv2.dnn.NMSBoxes(cajas.tolist(), puntuaciones.tolist(), CONF, IOU)
        resultado = []
        for i in np.array(indices).flatten():
            cx0, cy0, w, h = cajas[i]
            x0, y0 = (cx0 - left) / r, (cy0 - top) / r             # deshacer el letterbox
            x1, y1 = x0 + w / r, y0 + h / r
            # caso límite: una caja que se sale del fotograma (objeto cortado en el borde) se recorta
            x0, x1 = np.clip([x0, x1], 0, ancho - 1)
            y0, y1 = np.clip([y0, y1], 0, alto - 1)
            resultado.append((int(x0), int(y0), int(x1), int(y1), int(clases[i]), float(puntuaciones[i])))
        return resultado

    def detectar(self, frame: np.ndarray) -> list[tuple[int, int, int, int, int, float]]:
        """Ejecuta las tres primeras etapas seguidas: fotograma → detecciones.

        Args:
            frame: fotograma BGR `uint8` de forma `(alto, ancho, 3)`.

        Returns:
            Lista `[(x0, y0, x1, y1, clase, puntuación)]` en píxeles del fotograma, o `[]` si no hay detecciones.
        """
        x, r, left, top = self.preprocesar(frame)
        y = self.inferir(x)
        return self.posprocesar(y, r, left, top, *frame.shape[:2])

    def latencia_ms(self) -> float:
        """Devuelve la mediana de las últimas `VENTANA_LATENCIA` inferencias, en ms (0.0 si aún no hay)."""
        return float(np.median(self.tiempos)) if self.tiempos else 0.0

    def dibujar(self, frame: np.ndarray, detecciones: list) -> np.ndarray:
        """Dibuja las detecciones sobre una copia del fotograma.

        Args:
            frame: fotograma BGR `uint8` de forma `(alto, ancho, 3)`; no se modifica.
            detecciones: lista `[(x0, y0, x1, y1, clase, puntuación)]` devuelta por `posprocesar`.

        Returns:
            Copia BGR `uint8` de forma `(alto, ancho, 3)` con las cajas, etiquetas y pie de latencia.
        """
        salida = frame.copy()
        for x0, y0, x1, y1, c, p in detecciones:
            color = COLORES[c % len(COLORES)]
            cv2.rectangle(salida, (x0, y0), (x1, y1), color, GROSOR)
            cv2.putText(salida, f"{self.clases[c]} {p:.2f}", (x0, max(y0 - MARGEN // 2, MARGEN + 2)),
                        FUENTE, TAM_FUENTE, color, GROSOR, cv2.LINE_AA)
        # Abajo, para no tapar etiquetas. Solo ASCII: cv2.putText no dibuja tildes ni «·» (saldrían «??»)
        cv2.putText(salida, f"{len(detecciones)} obj | inferencia {self.latencia_ms():.0f} ms "
                            f"(mediana {VENTANA_LATENCIA})",
                    (10, salida.shape[0] - MARGEN), FUENTE, TAM_FUENTE, BLANCO, GROSOR, cv2.LINE_AA)
        return salida

    def process(self, frame: np.ndarray) -> np.ndarray:
        """Cumple el contrato de la app: recibe un fotograma BGR y lo devuelve con las detecciones dibujadas.

        Args:
            frame: fotograma BGR `uint8` de forma `(alto, ancho, 3)`.

        Returns:
            Fotograma BGR `uint8` de forma `(alto, ancho, 3)` con las cajas y la latencia superpuestas.
        """
        return self.dibujar(frame, self.detectar(frame))
