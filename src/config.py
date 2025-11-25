import os

# Ruta a la carpeta de Drive
DRIVE_DATASET = r"G:\Mi unidad\datasets_contaminacion"

# Subcarpetas
CATEGORIES = ["limpio", "contaminado"]

# Carpeta local donde guardar HOG y etiquetas
LOCAL_HOG = os.path.join("data", "hog")

os.makedirs(LOCAL_HOG, exist_ok=True)
