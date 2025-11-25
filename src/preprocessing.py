# src/preprocessing.py
import numpy as np
from skimage import io, color, transform, exposure
from skimage.feature import hog

def extract_hog(path):
    try:
        img = io.imread(path)
        
        # 1. Limpieza de canales (quitar transparencia si existe)
        if len(img.shape) == 3 and img.shape[2] == 4:
            img = img[:, :, :3]
            
        # 2. Redimensionar (Importante para uniformidad)
        img = transform.resize(img, (128, 64)) 
        
        # --- NUEVO: EXTRACTOR DE COLOR ---
        # Calculamos el promedio de color de la imagen (Rojo, Verde, Azul)
        # Esto le dice al modelo: "¿Es la imagen muy marrón? ¿Muy azul?"
        # Aplanamos la imagen para calcular medias por canal
        mean_color = img.mean(axis=(0, 1)) # Devuelve 3 valores: [R_promedio, G_promedio, B_promedio]
        
        # Calculamos también la desviación estándar (qué tanto varía el color)
        std_color = img.std(axis=(0, 1))   # Devuelve 3 valores
        
        # Unimos características de color (6 valores en total)
        color_features = np.concatenate([mean_color, std_color])
        # ---------------------------------

        # 3. HOG (Formas)
        gray = color.rgb2gray(img)
        hog_features = hog(
            gray,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm='L2-Hys'
        )
        
        # --- COMBINACIÓN FINAL ---
        # Pegamos los números del color junto con los del HOG
        # Hacemos que el color "pese" más multiplicándolo (truco)
        final_features = np.hstack([hog_features, color_features * 5]) 
        
        return final_features

    except Exception as e:
        print(f"Error procesando {path}: {e}")
        return None
    
# --- NUEVA FUNCION PARA VISUALIZAR EN LA APP ---
def get_hog_visuals_for_app(path):
    try:
        img = io.imread(path)

        # Eliminar canal alfa si existe
        if len(img.shape) == 3 and img.shape[2] == 4:
            img = img[:, :, :3]

        img_original = img.copy()  # <- Mantenemos la imagen REAL

        # Convertimos a gris y redimensionamos solo para el HOG
        img_resized = transform.resize(img, (64, 128))
        gray = color.rgb2gray(img_resized)

        # Visualización del HOG
        _, hog_image = hog(
            gray,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            visualize=True
        )

        hog_image_rescaled = exposure.rescale_intensity(hog_image, out_range=(0, 255))
        hog_image_rescaled = hog_image_rescaled.astype(np.uint8)

        return img_original, hog_image_rescaled, img_resized.shape

    except Exception as e:
        print(f"Error visualizando {path}: {e}")
        return None, None, None
