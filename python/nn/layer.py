import numpy as np

from .activation import ACTIVATIONS


class Layer:
    """Fully connected layer: output = activation(input @ weights.T + biases)."""

    def __init__(self, input_size, output_size, activation, generator):
        if input_size <= 0 or output_size <= 0:
            raise ValueError("Layer sizes must be greater than zero.")
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unknown activation: {activation}")
        self.activation = activation
        # Xavier initialization keeps the starting values at a reasonable scale.
        limit = np.sqrt(6.0 / (input_size + output_size))
        self.weights = generator.uniform(-limit, limit, (output_size, input_size))
        self.biases = np.zeros(output_size)

    @property
    def input_size(self):
        return self.weights.shape[1]

    @property
    def output_size(self):
        return self.weights.shape[0]

    def forward(self, inputs):
        """inputs has one row per sample. Values are kept for backpropagation."""
        self.last_input = inputs
        self.last_z = inputs @ self.weights.T + self.biases
        self.last_output = ACTIVATIONS[self.activation][0](self.last_z)
        return self.last_output

    def derivative(self):
        return ACTIVATIONS[self.activation][1](self.last_z)
