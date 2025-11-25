from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

def evaluate(model, X_test, y_test):
    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)
    cm = confusion_matrix(y_test, pred)
    f1 = f1_score(y_test, pred, average="weighted")

    return acc, cm, f1
