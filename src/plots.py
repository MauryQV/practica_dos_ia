import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

def plot_confusion_matrix(cm, class_names, save_path=None):
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names,
                yticklabels=class_names)

    plt.xlabel("Predicción")
    plt.ylabel("Real")
    plt.title("Matriz de Confusión")

    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"Matriz de confusión guardada en: {save_path}")

    plt.close()
