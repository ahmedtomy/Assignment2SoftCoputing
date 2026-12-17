import json
from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import StandardScaler

from .config import Config
from .network import NN


@dataclass
class Model:
    network: NN
    scaler: StandardScaler   # Fitted on the selected features.
    selected_features: list  # Column indices in the raw row.

    def predict(self, raw_rows):
        rows = np.atleast_2d(np.asarray(raw_rows, dtype=float))
        return self.network.predict(self.scaler.transform(rows[:, self.selected_features]))


def _check_sizes(model):
    size = model.network.input_size
    if not model.network.layers:
        raise ValueError("Model has no layers.")
    if (len(model.selected_features) != size or
            model.scaler.mean_.shape != (size,) or
            model.scaler.scale_.shape != (size,)):
        raise ValueError("Network, scaler and selected features have different sizes.")


def save_model(model, path):
    _check_sizes(model)
    config = model.network.config
    content = {
        "config": {
            "learningRate": float(config.learning_rate),
            "epochs": int(config.epochs),
            "batchSize": int(config.batch_size),
            "seed": int(config.seed),
            "loss": config.loss,
        },
        "selectedFeatures": [int(column) for column in model.selected_features],
        "means": model.scaler.mean_.tolist(),
        "deviations": model.scaler.scale_.tolist(),
        "layers": [
            {"activation": layer.activation,
             "biases": layer.biases.tolist(),
             "weights": layer.weights.tolist()}
            for layer in model.network.layers
        ],
    }
    text = json.dumps(content, indent=1, allow_nan=False)
    with open(path, "w") as file:
        file.write(text)


def load_model(path):
    with open(path) as file:
        content = json.load(file)
    try:
        saved = content["config"]
        config = Config(learning_rate=saved["learningRate"], epochs=saved["epochs"],
                        batch_size=saved["batchSize"], seed=saved["seed"], loss=saved["loss"])
        selected = content["selectedFeatures"]
        if any(type(column) is not int or column < 0 for column in selected):
            raise ValueError("Selected features must be non-negative whole numbers.")

        network = NN(len(selected), config)
        for saved_layer in content["layers"]:
            weights = np.array(saved_layer["weights"], dtype=float)
            biases = np.array(saved_layer["biases"], dtype=float)
            network.add_layer(len(weights), saved_layer["activation"])
            layer = network.layers[-1]
            if weights.shape != layer.weights.shape or biases.shape != layer.biases.shape:
                raise ValueError("Layer sizes do not match.")
            if not (np.isfinite(weights).all() and np.isfinite(biases).all()):
                raise ValueError("Weights and biases must be finite.")
            layer.weights, layer.biases = weights, biases

        # Rebuild the fitted scaler from its saved mean and deviation.
        scaler = StandardScaler()
        scaler.mean_ = np.array(content["means"], dtype=float)
        scaler.scale_ = np.array(content["deviations"], dtype=float)
        scaler.n_features_in_ = len(selected)
        if not (np.isfinite(scaler.mean_).all() and (scaler.scale_ > 0).all()):
            raise ValueError("Scaler values are invalid.")
        model = Model(network, scaler, selected)
        _check_sizes(model)
        return model
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid model file {path}: {error!r}") from error
