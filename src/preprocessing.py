# src/preprocessing.py
import numpy as np
from skimage import io, color, transform, exposure
from skimage.feature import hog

def extract_hog(path): 
    try:
        img = io.imread(path)

        # Quitar canal alfa
        if len(img.shape) == 3 and img.shape[2] == 4:
            img = img[:, :, :3]

        # Redimensionar (coherente)
        img = transform.resize(img, (128, 64))

        # Color features
        mean_color = img.mean(axis=(0, 1))
        std_color  = img.std(axis=(0, 1))
        color_features = np.concatenate([mean_color, std_color])

        # HOG
        gray = color.rgb2gray(img)
        hog_features = hog(
            gray,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm='L2-Hys'
        )

        # Combinar
        final_features = np.hstack([hog_features, color_features * 5])

        return final_features

    except Exception as e:
        print(f"Error procesando {path}: {e}")
        return None



def get_hog_visuals_for_app(path):
    try:
        img = io.imread(path)

        # Quitar alfa
        if len(img.shape) == 3 and img.shape[2] == 4:
            img = img[:, :, :3]

        img_original = img.copy()

        # MISMA RESOLUCIÓN QUE extract_hog
        img_resized = transform.resize(img, (128, 64))
        gray = color.rgb2gray(img_resized)

        # Visual HOG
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
