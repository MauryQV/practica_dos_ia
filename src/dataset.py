import os
from skimage import io
from src.config import DRIVE_DATASET, CATEGORIES

def load_image_paths():
    rutas = {}
    for categoria in CATEGORIES:
        carpeta = os.path.join(DRIVE_DATASET, categoria)
        rutas[categoria] = [
            os.path.join(carpeta, x) for x in os.listdir(carpeta)
            if x.lower().endswith((".jpg", ".png", ".jpeg",".webp"))
        ]
    return rutas
