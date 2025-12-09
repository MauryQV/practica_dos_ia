from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)

def evaluate(model, X_test, y_test):
    # Predicción de clases
    pred = model.predict(X_test)

    # Métricas principales
    acc = accuracy_score(y_test, pred)
    cm = confusion_matrix(y_test, pred)
    precision = precision_score(y_test, pred, average="weighted")
    recall = recall_score(y_test, pred, average="weighted")
    f1 = f1_score(y_test, pred, average="weighted")

    return acc, cm, precision, recall, f1

