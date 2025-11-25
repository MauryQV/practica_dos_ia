import numpy as np
import joblib
from src.dataset import load_image_paths
from src.preprocessing import extract_hog
from src.train import train_knn
from src.evaluate import evaluate
from src.config import LOCAL_HOG

import os

def main():
    print("leyendo imágenes desde Google Drive...")
    rutas = load_image_paths()

    X, y = [], []

    for categoria, lista in rutas.items():
        for img_path in lista:
            hog_vector = extract_hog(img_path)
            X.append(hog_vector)
            y.append(categoria)

    X = np.array(X)
    y = np.array(y)

    np.save(os.path.join(LOCAL_HOG, "X.npy"), X)
    np.save(os.path.join(LOCAL_HOG, "y.npy"), y)

    model, X_test, y_test = train_knn(X, y)

    acc, cm, f1 = evaluate(model, X_test, y_test)

    print("\nRESULTADOS")
    print("Accuracy:", acc)
    print("Matriz de confusión:\n", cm)
    print("F1-score:", f1)
    
    
    ruta_modelo = os.path.join("data", "modelo_entrenado.pkl")
    joblib.dump(model, ruta_modelo)
    print(f"Modelo guardado exitosamente en: {ruta_modelo}")

if __name__ == "__main__":
    main()
