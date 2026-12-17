from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score)


def compute_metrics(network, inputs, targets, threshold=0.5):
    actual = targets.ravel()
    predicted = (network.predict(inputs).ravel() >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(actual, predicted),
        # zero_division=0: score 0 when nothing was predicted as class 1.
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1": f1_score(actual, predicted, zero_division=0),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=[0, 1]),
    }
