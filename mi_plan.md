# Mi plan · Pablo Lopez Molla · Floristeria

## 1. Calendario

| Paso | Fecha prevista | Hecho |
|---|---|---|
| 1. Prepara tu repositorio | 22-12-2026 | [ x ] |
| 2. Fija tu stand y tu objetivo | 22-12-2026 | [ x ] |
| 3. Reúne y anota tu dataset | 28-12-2026 | [ x ] |
| 4. Haz tu prueba aparte | 29-12-2026 | [ x ] |
| 5. Entrena y exporta tu modelo | 30-12-2026 | [ x ] |
| 6. Adapta tu procesador y pon tu modelo en la app | 02-01-2027 | [ x ] |
| 7. Evalúa sobre tu prueba aparte | 02-01-2027 | [ x ] |
| 8. Escribe tu diario de depuración | 04-01-2027 | [ x ] |
| 9. Escribe docs/decisiones.md | 04-01-2027 | [ x ] |
| 10. Documenta tu código y genera docs/api/ | 04-01-2027| [ x ] |
| 11. Escribe tu README | 05-01-2027 | [ x ] |
| 12. Etiqueta v1.0, revisa y entrega (hasta el viernes 8/1) | 07-01-2027 | [ x ] |

## 2. Mi stand y mi objetivo (requisito R1: no se cambia después sin explicarlo en el registro 2)

Clases: rosa, lirio, girasol, lavanda
| Clase | Precisión mínima | Exhaustividad mínima |
|---|---|---|
| rosa | 75 | 70 |
| lirio | 75 | 70 |
| girasol | 75 | 70 |
| lavanda | 75 | 70 |
FPS mínimos en la app: 10
Por qué estas cifras: Molesta más en el stand un objeto inventado, ya que no detectaria que tipo de flor es.

## 3. Decisiones de mi stand

a) Mis imágenes (paso 3 · docs/dataset.md):
Dataset abierto de OpenImage con licencia y anotadas con CVAT si es necesario.
b) Mi prueba aparte (paso 4 · docs/dataset.md):
Fotos mias de las flores desde distintos angulos en una mesa.
c) Dónde entrenaré (paso 5):
Colab, por la capacidad de la GPU.
d) Con qué modelo empezaré (paso 5 · registro 2):
Modelo yolo26n.pt (el más nuevo), tamaño de entrada de 640 para que se vean bien los detalles de las flores y 200 epocas que pueda aprender mejor.
e) Opcional: Algun error mostraré.

## 4. Vídeo y/o defensa (en firme)

- Vídeo: no
- Defensa: no

## 5. Dudas para preguntar en clase
