"""
preparacion_DS.py
Dataset balanceado con:
Train 70%
Val 15%
Test 15%
Augmentation SOLO en train
"""

import os
import shutil
import random
import numpy as np
from PIL import Image
import cv2

# ── Configuración ─────────────────────────

SEED = 42
IMG_SIZE = 224

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(
    BASE_DIR,
    "Alzheimer (Preprocessed Data)"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "dataset_balanceado"
)

CLASES = [
    "Non_Demented",
    "Very_Mild_Demented",
    "Mild_Demented",
    "Moderate_Demented",
]

random.seed(SEED)
np.random.seed(SEED)

# ── Augmentation ─────────────────────────

def augmentar(img_pil):

    img = np.array(img_pil.convert("L"))

    if random.random() < 0.5:

        angle = random.uniform(-10, 10)

        h, w = img.shape

        M = cv2.getRotationMatrix2D(
            (w/2, h/2),
            angle,
            1
        )

        img = cv2.warpAffine(img, M, (w, h))

    if random.random() < 0.4:

        s = random.uniform(0.95, 1.05)

        h, w = img.shape

        new_w = max(1, int(w*s))
        new_h = max(1, int(h*s))

        img = cv2.resize(img, (new_w, new_h))
        img = cv2.resize(img, (w, h))

    if random.random() < 0.5:

        beta = random.uniform(0.90, 1.10)

        img = np.clip(
            img * beta,
            0,
            255
        ).astype(np.uint8)

    if random.random() < 0.5:

        alpha = random.uniform(0.90, 1.10)

        mean = img.mean()

        img = np.clip(
            mean + alpha * (img - mean),
            0,
            255
        ).astype(np.uint8)

    return Image.fromarray(img).convert("RGB")

# ── Patient ID ─────────────────────────

def get_patient_id(fname):

    partes = fname.split("_")

    if len(partes) >= 2:

        return f"{partes[0]}_{partes[1]}"

    return fname

# ── Copiar imagen ─────────────────────

def copiar(src, dst):

    with Image.open(src) as img:

        img = img.convert("RGB")

        img = img.resize(
            (IMG_SIZE, IMG_SIZE),
            Image.Resampling.LANCZOS
        )

        img.save(dst, quality=95)

# ── MAIN ──────────────────────────────

def preparar():

    if os.path.exists(OUTPUT_DIR):

        print("Limpiando dataset antiguo...")
        shutil.rmtree(OUTPUT_DIR)

    # Crear carpetas

    for split in ["train", "val", "test"]:

        for clase in CLASES:

            os.makedirs(
                os.path.join(
                    OUTPUT_DIR,
                    split,
                    clase
                ),
                exist_ok=True
            )

    print(f"Output: {OUTPUT_DIR}\n")

    # ── Procesar clases ─────────────

    for clase in CLASES:

        ruta_clase = os.path.join(
            DATA_DIR,
            clase
        )

        if not os.path.exists(ruta_clase):

            print(f"❌ No se encuentra {ruta_clase}")
            continue

        archivos = sorted([
            f for f in os.listdir(ruta_clase)
            if f.lower().endswith(
                (".jpg", ".png", ".jpeg")
            )
        ])

        pacientes = {}

        for f in archivos:

            pid = get_patient_id(f)

            pacientes.setdefault(
                pid,
                []
            ).append(f)

        lista_pids = sorted(
            pacientes.keys()
        )

        # ── Split 70/15/15 ─────────

        random.shuffle(lista_pids)

        n = len(lista_pids)

        n_train = int(n * 0.70)
        n_val = int(n * 0.15)

        train_pids = lista_pids[:n_train]

        val_pids = lista_pids[
            n_train:n_train + n_val
        ]

        test_pids = lista_pids[
            n_train + n_val:
        ]

        # ── Generar rutas ─────────

        def rutas_de(pids):

            return [
                os.path.join(ruta_clase, f)
                for pid in pids
                for f in pacientes[pid]
            ]

        rutas_train = rutas_de(train_pids)
        rutas_val = rutas_de(val_pids)
        rutas_test = rutas_de(test_pids)

        # ── Tamaño objetivo ─────────

        total_imgs = (
            len(rutas_train)
            + len(rutas_val)
            + len(rutas_test)
        )

        target_train = int(total_imgs * 0.70)

        rutas_orig = rutas_train.copy()

        out_train = os.path.join(
            OUTPUT_DIR,
            "train",
            clase
        )

        # Copiar reales

        for i, ruta in enumerate(rutas_train):

            copiar(
                ruta,
                os.path.join(
                    out_train,
                    f"{clase}_{i:05d}.jpg"
                )
            )

        # ── Augmentation ─────────

        faltan = target_train - len(rutas_train)

        contador = len(rutas_train)

        idx = 0

        print(
            f"{clase}: {len(rutas_train)} reales → "
            f"{faltan} sintéticas"
        )

        while faltan > 0:

            src = rutas_orig[
                idx % len(rutas_orig)
            ]

            with Image.open(src) as im:

                img_aug = augmentar(im)

            img_aug = img_aug.resize(
                (IMG_SIZE, IMG_SIZE),
                Image.Resampling.LANCZOS
            )

            fname = (
                f"{clase}_aug_{contador:05d}.jpg"
            )

            img_aug.save(
                os.path.join(
                    out_train,
                    fname
                ),
                quality=95
            )

            faltan -= 1
            contador += 1
            idx += 1

        # ── VAL ─────────

        for i, ruta in enumerate(rutas_val):

            copiar(
                ruta,
                os.path.join(
                    OUTPUT_DIR,
                    "val",
                    clase,
                    f"{clase}_{i:05d}.jpg"
                )
            )

        # ── TEST ─────────

        for i, ruta in enumerate(rutas_test):

            copiar(
                ruta,
                os.path.join(
                    OUTPUT_DIR,
                    "test",
                    clase,
                    f"{clase}_{i:05d}.jpg"
                )
            )

        print(
            f"✅ {clase}: "
            f"{len(rutas_train)} train | "
            f"{len(rutas_val)} val | "
            f"{len(rutas_test)} test"
        )

    print("\n✅ Dataset balanceado listo")

if __name__ == "__main__":

    preparar()