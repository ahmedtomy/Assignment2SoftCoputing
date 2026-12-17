import numpy as np

from .config import Config
from .layer import Layer


class NN:
    def __init__(self, input_size, config=None):
        if input_size <= 0:
            raise ValueError("Network input size must be greater than zero.")
        self.input_size = input_size
        self.config = config or Config()
        self.layers = []
        self.generator = np.random.default_rng(self.config.seed)

    def add_layer(self, output_size, activation):
        previous_size = self.layers[-1].output_size if self.layers else self.input_size
        self.layers.append(Layer(previous_size, output_size, activation, self.generator))

    def forward(self, inputs):
        if not self.layers:
            raise RuntimeError("Add a layer before calling forward().")
        if inputs.ndim != 2 or inputs.shape[1] != self.input_size:
            raise ValueError("Network input size mismatch.")
        for layer in self.layers:
            inputs = layer.forward(inputs)
        return inputs

    def predict(self, inputs):
        """Accepts many rows (returns a matrix) or a single row (returns a vector)."""
        inputs = np.asarray(inputs, dtype=float)
        if inputs.ndim == 1:
            return self.forward(inputs.reshape(1, -1))[0]
        return self.forward(inputs)

    def evaluate(self, inputs, targets):
        """Returns the average loss."""
        inputs, targets = self._validate(inputs, targets)
        self.forward(inputs)
        return float(self._loss(targets))

    def train(self, inputs, targets):
        """Mini-batch gradient descent. Returns the average loss of each epoch."""
        inputs, targets = self._validate(inputs, targets)
        history = []
        for _ in range(self.config.epochs):
            order = self.generator.permutation(len(inputs))
            total = 0.0
            for start in range(0, len(order), self.config.batch_size):
                batch = order[start:start + self.config.batch_size]
                self.forward(inputs[batch])
                total += self._loss(targets[batch]) * len(batch)
                self._update(self._backpropagate(targets[batch]))
            history.append(float(total / len(inputs)))
        return history

    def _loss(self, targets):
        output = self.layers[-1]
        if self.config.loss == "BinaryCrossEntropy":
            # Computed from z instead of the sigmoid output, which avoids log(0).
            z = output.last_z
            return np.mean(np.maximum(z, 0) - z * targets + np.log1p(np.exp(-np.abs(z))))
        return np.mean((output.last_output - targets) ** 2)

    def _backpropagate(self, targets):
        """Returns (weight gradient, bias gradient) per layer, first layer first."""
        output = self.layers[-1]
        # delta = d(loss)/dz. Dividing by targets.size averages over the batch and outputs.
        delta = (output.last_output - targets) / targets.size
        if self.config.loss == "MSE":
            delta = 2 * delta * output.derivative()
        # For cross-entropy with sigmoid the derivative cancels out, so nothing is added.

        gradients = []
        for index in reversed(range(len(self.layers))):
            layer = self.layers[index]
            gradients.append((delta.T @ layer.last_input, delta.sum(axis=0)))
            if index > 0:
                delta = (delta @ layer.weights) * self.layers[index - 1].derivative()
        return gradients[::-1]

    def _update(self, gradients):
        for layer, (weight_gradient, bias_gradient) in zip(self.layers, gradients):
            layer.weights -= self.config.learning_rate * weight_gradient
            layer.biases -= self.config.learning_rate * bias_gradient

    def _validate(self, inputs, targets):
        inputs = np.asarray(inputs, dtype=float)
        targets = np.asarray(targets, dtype=float)
        if not self.layers:
            raise RuntimeError("Add a layer before training or evaluating.")
        if len(inputs) == 0 or len(inputs) != len(targets):
            raise ValueError("Provide one target row per input and at least one sample.")
        if (inputs.ndim != 2 or inputs.shape[1] != self.input_size or
                targets.ndim != 2 or targets.shape[1] != self.layers[-1].output_size):
            raise ValueError("Sample dimensions do not match the network.")
        if not (np.isfinite(inputs).all() and np.isfinite(targets).all()):
            raise ValueError("Inputs and targets must be finite.")
        if self.config.loss == "BinaryCrossEntropy":
            if self.layers[-1].activation != "Sigmoid":
                raise ValueError("Binary cross-entropy requires sigmoid outputs.")
            if targets.min() < 0 or targets.max() > 1:
                raise ValueError("Targets must be in [0, 1] for binary cross-entropy.")
        return inputs, targets
