# Diario de depuración — Stand de floristería

## 1. `hacer_video.py` no genera `/tmp/prueba.webm` por el códec VP80 en OpenCV

- **Síntoma.** Al ejecutar `python tools/hacer_video.py ../../datos/prueba/images /tmp/prueba.webm` desde `app/backend`, OpenCV imprime `OpenCV: FFMPEG: tag 0x30385056/'VP80' is not supported with codec id 139 and format 'webm / WebM'` y termina sin crear el fichero en disco.
- **Hipótesis.** El paquete `opencv-python` instalado en el entorno `dcsw-pry1` no tiene habilitado el codificador `VP80` para contenedores WebM, aunque el binario `ffmpeg` del sistema sí incluya soporte `libvpx`.
- **Prueba.** Se ejecutó `ls -lh /tmp/prueba.webm` tras lanzar `hacer_video.py` (el archivo no existía) y se comprobó con `ffmpeg -version` que el sistema dispone de `--enable-libvpx`.
- **Causa.** Limitación del backend FFMPEG empaquetado dentro de `opencv-python` (`codec id 139` / `VP80`) al inicializar `cv2.VideoWriter` sobre `.webm` en este equipo.
- **Arreglo.** Se generó el vídeo de prueba directamente con el `ffmpeg` del sistema a `0,5 fps` (2 s por foto) con códec `libvpx` y relleno gris (`0x727272`) equivalente al *letterbox*:
  `ffmpeg -y -framerate 0.5 -pattern_type glob -i '../../datos/prueba/images/*.jpg' -vf "scale=640:480:force_original_aspect_ratio=decrease,pad=640:480:(ow-iw)/2:(oh-ih)/2:color=0x727272" -c:v libvpx -b:v 1M -pix_fmt yuv420p /tmp/prueba.webm`
- **Comprobación.** `ls -lh /tmp/prueba.webm` confirma la creación del vídeo de `5,0 MB` (41 fotogramas, 1 min 22 s) y el navegador lo reproduce correctamente como fuente de vídeo en la app.

## 2. Umbral `STAND_CONF = 0.40` demasiado estricto para `lavanda` y flores de perfil (y falsos positivos con `0.25`)

- **Síntoma.** Al ejecutar `python tools/probar_detector.py assets/stand.onnx ../../datos/prueba/images /tmp/salida_prueba` con el umbral por defecto (`conf 0.4 · iou 0.45`), 9 de las 41 imágenes de prueba devolvieron `0 detecciones · []` (principalmente tomas de `lavanda` y `rosa` de perfil, como `prueba_21.jpg` a `prueba_27.jpg` y `prueba_34.jpg` a `prueba_38.jpg`).
- **Hipótesis.** Varias instancias válidas de `lavanda` y flores parcialmente de perfil tienen puntuaciones de confianza entre `0.25` y `0.39`, quedando descartadas por el corte inicial en `0.40`.
- **Prueba.** Se ejecutó `STAND_CONF=0.25 python tools/probar_detector.py assets/stand.onnx ../../datos/prueba/images /tmp/salida_prueba_025` y se compararon las detecciones generadas en `/tmp/salida_prueba_025` frente a `/tmp/salida_prueba`.
- **Causa.** El umbral `0.40` penaliza en exceso la exhaustividad (*recall*) en clases con menor puntuación media (`lavanda`), mientras que bajar hasta `0.25` reduce demasiado la precisión al aceptar detecciones espurias sobre el fondo de madera (por ejemplo, un falso positivo `lavanda 0.27` en `prueba_31.jpg`).
- **Arreglo.** Se estableció un punto intermedio fijando `CONF = float(os.environ.get("STAND_CONF", "0.35"))` en `app/backend/processors/detector_stand.py`.
- **Comprobación.** Al relanzar `probar_detector.py` con `conf 0.35` sobre las 41 fotos de prueba y sobre los casos límite (`/tmp/limite`), se recuperan detecciones válidas (`prueba_15.jpg` pasa de `['rosa']` a `['rosa', 'lirio']` y `prueba_18.jpg` de `['lirio', 'rosa']` a `['lirio', 'rosa', 'lirio']`), se eliminan los falsos positivos sobre la mesa vacía, `negra.jpg` devuelve `0 detecciones · []` y en la app (`capturaRealOp9.png`) se detectan `8 obj` simultáneamente con una mediana de inferencia de `75 ms` (`6,3 FPS`).

## 3. `http://localhost` no responde inmediatamente tras levantar `docker compose`

- **Síntoma.** Justo después de terminar `docker compose -f docker-compose.lite.yml up --build -d`, al abrir `http://localhost` en el navegador aparece «Problema al cargar la página», mientras que `http://localhost:8000` ya responde `{"detail":"Not Found"}`.
- **Hipótesis.** El puerto `80` estaba ocupado por otro servicio o el contenedor `feria_frontend_lite` (Nginx) todavía estaba esperando a que el backend superase su comprobación de salud (*healthcheck*).
- **Prueba.** Se revisó `app/docker-compose.lite.yml` y el estado de arranque con `docker logs feria_backend_lite --tail 30`.
- **Causa.** En `app/docker-compose.lite.yml`, el servicio `frontend` tiene configurado `depends_on: backend: condition: service_healthy` con `start_period: 30s` e `interval: 15s`, por lo que Docker no arranca Nginx hasta que pasan unos 30–45 segundos de inicio y `/health` responde `200 OK`.
- **Arreglo.** No fue necesario modificar el puerto ni la configuración; bastó con esperar a que el contenedor `feria_backend_lite` pasara a estado `healthy` y recargar `http://localhost`.
- **Comprobación.** Al recargar `http://localhost` tras completar el inicio, la interfaz web cargó con normalidad, conectó con el backend (`Connectat`) y ejecutó las operaciones `2`, `3` y `9` sin errores.
