"""
Target: 1 = bad credit risk, 0 = good.
"""
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

from nn import (NN, Config, Model, compute_metrics, load_csv, load_model, save_model,
                select_features, split_dataset)

FOLDER = Path(__file__).resolve().parent
DATA_PATH = FOLDER.parent / "data" / "german_credit.csv"
MODEL_PATH = FOLDER / "german_credit_model.json"


def show(name, metrics):
    print(f"{name}: accuracy {metrics['accuracy']:.3f}, precision {metrics['precision']:.3f}, "
          f"recall {metrics['recall']:.3f}, F1 {metrics['f1']:.3f}")
    print(f"  confusion matrix [[TN, FP], [FN, TP]]: {metrics['confusion_matrix'].tolist()}")


def main():
    data = load_csv(DATA_PATH, "bad_risk")
    # The baseline uses every feature. The GA can pass a shorter list here.
    features = list(range(len(data.feature_names)))

    raw_train, raw_validation, raw_test = split_dataset(data, 0.70, 0.15, seed=42)
    train = select_features(raw_train, features)
    validation = select_features(raw_validation, features)
    test = select_features(raw_test, features)
    print(f"Rows: {len(train.inputs)} train, {len(validation.inputs)} validation, "
          f"{len(test.inputs)} test")

    scaler = StandardScaler()
    train_x = scaler.fit_transform(train.inputs)
    validation_x = scaler.transform(validation.inputs)
    test_x = scaler.transform(test.inputs)

    network = NN(len(features), Config(learning_rate=0.05, epochs=100, batch_size=16,
                                       loss="BinaryCrossEntropy"))
    network.add_layer(16, "ReLU")
    network.add_layer(1, "Sigmoid")
    history = network.train(train_x, train.targets)
    print(f"Training loss: {history[0]:.3f} -> {history[-1]:.3f}")

    show("Validation", compute_metrics(network, validation_x, validation.targets))
    show("Test", compute_metrics(network, test_x, test.targets))

    model = Model(network, scaler, features)
    save_model(model, MODEL_PATH)
    loaded = load_model(MODEL_PATH)
    same = np.array_equal(model.predict(raw_test.inputs), loaded.predict(raw_test.inputs))
    print(f"Reloaded model gives identical predictions: {same}")


if __name__ == "__main__":
    main()
