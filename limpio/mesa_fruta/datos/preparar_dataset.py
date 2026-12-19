"""
Prepara el dataset del ejemplo común («La mesa de fruta») a partir de Open Images V7.

Clases: manzana (Apple), platano (Banana), naranja (Orange (fruit)).
- Entrenamiento y validación: imágenes del split «train» de Open Images.
- Prueba aparte: 40 imágenes de los splits «test» y «validation» de Open Images, elegidas con el criterio
  «condiciones de stand» (ver PRUEBA_TEST más abajo). Nunca se ven al entrenar ni al validar.

Filtros por imagen (para que no haya personas ni cajas ambiguas):
- ninguna caja de Person, Man, Woman, Boy, Girl ni de ninguna clase «Human …»;
- ninguna caja de las 3 clases marcada como grupo (IsGroupOf) o como dibujo (IsDepiction);
- como mucho 15 cajas de las 3 clases; licencia CC BY 2.0.
Además, revisión visual de todas las imágenes elegidas (lista EXCLUIDAS de abajo).

Uso (desde la carpeta datos, con los CSV de Open Images en CARPETA_CSV):
    python preparar_dataset.py CARPETA_CSV
Crea dataset/ (train, val), prueba/ (images, labels), data.yaml y CREDITOS.csv.
"""
import concurrent.futures as cf
import io
import os
import sys
import urllib.request

import pandas as pd
from PIL import Image

CSV = sys.argv[1]
CLASES = {"Apple": "manzana", "Banana": "platano", "Orange (fruit)": "naranja"}  # sin tildes: cv2.putText no las dibuja
POR_CLASE = {"train": 100, "val": 25, "prueba": 15}   # imágenes por clase en cada parte
SEMILLA = 0
LADO_MAX = 640                                        # se guardan reducidas: el modelo entra a 416
# Revisión visual (13/12/2026): imágenes con personas visibles (cara, cabeza o tronco; una mano sola se admite)
CON_PERSONAS = {'25f486a1a8e01815', '12d724812211b002', '01591f796baa6571', '1d6fbdec1303b995', 'f7cb94b068939713', '016b6237ac3ceaf2', 'f9078701abbf1eae', '1a8a09212b9a87da', '7703298e10aea184', '8296e399067d33a6', '1a95b6d21999688d', 'af24be1a374c9657'}
# … y dibujos, carteles o anuncios que no marcan IsDepiction
DIBUJOS = {'0d55571fb82738a1', '2733a92645369cc1', '5702034ace5725f7', '044a124015f87fad', '2f2112e171a01d43', 'eb10a67823ea8148', '3c1ff0adc9bfc3a4', 'c56560e6b587cd2a', 'c1ab2817558e82d6', 'e64ce3fead2f8002', '41630dd67da2f17c', 'a62290d4e7d99acb', '0935a4b02465512b', 'dd2895e2455e2e06'}
EXCLUIDAS = CON_PERSONAS | DIBUJOS

clases = pd.read_csv(os.path.join(CSV, "oidv7-class-descriptions-boxable.csv"), header=None, names=["id", "name"])
nombre_a_id = dict(zip(clases.name, clases.id))
ids_objetivo = {nombre_a_id[n]: i for i, n in enumerate(CLASES)}
humanos = {nombre_a_id[n] for n in clases.name if n in ("Person", "Man", "Woman", "Boy", "Girl") or n.startswith("Human")}


def candidatas(f_cajas, f_imagenes):
    """Imágenes válidas de un split: sus cajas de las 3 clases y su información de licencia."""
    cajas = pd.read_csv(f_cajas, usecols=["ImageID", "LabelName", "XMin", "XMax", "YMin", "YMax", "IsGroupOf", "IsDepiction"])
    con_humanos = set(cajas.ImageID[cajas.LabelName.isin(humanos)])
    obj = cajas[cajas.LabelName.isin(ids_objetivo)].copy()
    ambiguas = set(obj.ImageID[(obj.IsGroupOf == 1) | (obj.IsDepiction == 1)])
    obj = obj[~obj.ImageID.isin(con_humanos | ambiguas)]
    obj = obj[obj.groupby("ImageID").ImageID.transform("size") <= 15]
    obj["clase"] = obj.LabelName.map(ids_objetivo)
    info = pd.read_csv(f_imagenes, usecols=["ImageID", "Subset", "OriginalLandingURL", "License", "Author", "AuthorProfileURL", "Title"])
    info = info[info.License == "https://creativecommons.org/licenses/by/2.0/"]
    obj = obj[obj.ImageID.isin(set(info.ImageID))]
    return obj, info.set_index("ImageID")


def elegir(obj, cuantas, semilla):
    """Por clase: baraja con la semilla las imágenes cuya clase principal (la de más cajas) es esa,
    quita las descartadas en la revisión y reparte en orden: las primeras para la 1.ª parte, las siguientes para la 2.ª…"""
    principal = obj.groupby("ImageID").clase.agg(lambda s: s.value_counts().index[0])
    partes = [[] for _ in cuantas]
    for c in range(len(CLASES)):
        ids = pd.Series(sorted(principal[principal == c].index)).sample(frac=1, random_state=semilla)
        ids = [i for i in ids if i not in EXCLUIDAS]          # una descartada se sustituye por la siguiente
        inicio = 0
        for k, n in enumerate(cuantas):
            partes[k] += ids[inicio:inicio + n]
            inicio += n
    return partes


def descargar(split, image_id, destino):
    """Descarga del bucket público de Open Images, reduce a LADO_MAX y guarda en JPEG."""
    if os.path.exists(destino):
        return
    url = f"https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg"
    img = Image.open(io.BytesIO(urllib.request.urlopen(url, timeout=60).read())).convert("RGB")
    img.thumbnail((LADO_MAX, LADO_MAX))
    img.save(destino, quality=90)


def escribir(parte, carpeta, split, ids, obj, info, creditos):
    os.makedirs(os.path.join(carpeta, "images"), exist_ok=True)
    os.makedirs(os.path.join(carpeta, "labels"), exist_ok=True)
    with cf.ThreadPoolExecutor(16) as ex:
        list(ex.map(lambda i: descargar(split, i, os.path.join(carpeta, "images", f"{i}.jpg")), ids))
    for i in ids:
        lineas = [f"{r.clase} {(r.XMin + r.XMax) / 2:.6f} {(r.YMin + r.YMax) / 2:.6f} "
                  f"{r.XMax - r.XMin:.6f} {r.YMax - r.YMin:.6f}" for r in obj[obj.ImageID == i].itertuples()]
        with open(os.path.join(carpeta, "labels", f"{i}.txt"), "w") as f:
            f.write("\n".join(lineas) + "\n")
        r = info.loc[i]
        creditos.append({"parte": parte, "fichero": f"{i}.jpg", "autor": r.Author, "perfil": r.AuthorProfileURL,
                         "original": r.OriginalLandingURL, "titulo": r.Title, "licencia": r.License})


creditos = []
obj_tr, info_tr = candidatas(os.path.join(CSV, "oidv6-train-annotations-bbox.csv"),
                             os.path.join(CSV, "train-images-boxable-with-rotation.csv"))
train, val = elegir(obj_tr, (POR_CLASE["train"], POR_CLASE["val"]), SEMILLA)
escribir("train", "dataset/train", "train", train, obj_tr, info_tr, creditos)
escribir("val", "dataset/val", "train", val, obj_tr, info_tr, creditos)

# Prueba aparte: imágenes de los splits «test» y «validation» de Open Images (nunca usados para entrenar ni validar),
# elegidas en la revisión visual de sus ETIQUETAS REALES, sin mirar predicciones, con el criterio «condiciones de stand»:
# fruta entera y real (ni cortada, ni cocinada, ni de juguete), fuera del árbol y con todas las piezas visibles anotadas.
PRUEBA_TEST = ['4cb6c76e449a3675', 'ec27531967696a52', '7ec0563820191541', 'c097b6e1ae80fc02', '10628bb9eeafafbb', 'd787ca9fb579fc45', '60e323b9155aeab8', '1124df73ba9c7557', '4191193b13f43ec9', 'bb199b34c5805576', '9cdd30e74b74b80f', '1f18f7093bba01cd', '90cca5b0354cd6ec', '592180124eb246e1', '0da61cd490c57814', 'eeb93d366d6c69e7', '2fdf75881f68dd04', 'f7fea5f364e984c0', 'ea253b194255032a', '4ee0ff6dfabf8303', '3c9eccf612faecda', '6588c7e400ff6f42', '839a08e17cdbd22b', '3e6bca02d6eb3c66', '89ed54d428adb296', '63c3715137ac75b3', 'b96617249dd370d7', 'b45601a88c3f48ee', '777db5187bd548c0', '410690d34ff17eb4', 'cf2db30d704d71e4', 'f868c27b6d8a11b8', 'a8ff8a7b30e2d957', '6d7f17b17e058de9', '1af39790f0957012']
PRUEBA_VALIDACION = ['f0f7bbb186ba2c15', '500ef7bbed25b42d', '52c33abf081b58ce', '1ec9c56575adf1c5', '79f629405dd16464']
for split, ids in (("test", PRUEBA_TEST), ("validation", PRUEBA_VALIDACION)):
    obj_p, info_p = candidatas(os.path.join(CSV, f"{split}-annotations-bbox.csv"),
                               os.path.join(CSV, f"{split}-images-with-rotation.csv"))
    escribir("prueba", "prueba", split, ids, obj_p, info_p, creditos)
prueba = PRUEBA_TEST + PRUEBA_VALIDACION

with open("dataset/data.yaml", "w") as f:
    f.write("train: train/images\nval: val/images\nnames:\n")
    f.write("".join(f"  {i}: {n}\n" for i, n in enumerate(CLASES.values())))
pd.DataFrame(creditos).to_csv("CREDITOS.csv", index=False)
for parte, ids in (("train", train), ("val", val), ("prueba", prueba)):
    print(f"{parte}: {len(ids)} imágenes")
