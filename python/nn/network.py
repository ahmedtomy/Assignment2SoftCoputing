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
        #convert the input to a numpy array float 
        inputs = np.asarray(inputs, dtype=float)
        #check if the input is a single row and the user provided a single row
        if inputs.ndim == 1:
        #reshape the input to a 2D array with one row 3lshan forward func needs 2D array
            return self.forward(inputs.reshape(1, -1))[0]
        return self.forward(inputs)

    def evaluate(self, inputs, targets):
        """Returns the average loss."""
        #validate the input and targets
        inputs, targets = self._validate(inputs, targets)
        #forward the input through the network
        self.forward(inputs)
        #calculate the loss
        return float(self._loss(targets))

    def train(self, inputs, targets):
        """Mini-batch gradient descent. Returns the average loss of each epoch."""
        #validate the input and targets
        inputs, targets = self._validate(inputs, targets)
        history = []
        #train the network for the number of epochs
        for _ in range(self.config.epochs):
            #generate a random order of the input
            order = self.generator.permutation(len(inputs))
            #initialize the total loss to 0
            total = 0.0
            #train the network for the number of epochs
            #order = [3, 1, 5, 0, 2, 4] #We get:
            #Batch 1 → [3, 1]
            #Batch 2 → [5, 0]
            #Batch 3 → [2, 4]
            for start in range(0, len(order), self.config.batch_size):
                #get the batch of the input
                batch = order[start:start + self.config.batch_size]
                #forward the input through the network
                self.forward(inputs[batch])
                #calculate the loss
                total += self._loss(targets[batch]) * len(batch)
                self._update(self._backpropagate(targets[batch]))
            history.append(float(total / len(inputs)))
        return history

    def _loss(self, targets):
        #get the output of the last layer
        output = self.layers[-1]
        #if the loss function is binary cross-entropy
        if self.config.loss == "BinaryCrossEntropy":
            # Computed from z instead of the sigmoid output, which avoids log(0).
            z = output.last_z
            #calculate the loss
            return np.mean(np.maximum(z, 0) - z * targets + np.log1p(np.exp(-np.abs(z))))
        return np.mean((output.last_output - targets) ** 2)

    def _backpropagate(self, targets):
        """Returns (weight gradient, bias gradient) per layer, first layer first."""
        #get the output of the last layer
        output = self.layers[-1]
        #Calculate output delta
        delta = (output.last_output - targets) / targets.size
        #if the loss function is mean squared error
        if self.config.loss == "MSE":
            delta = 2 * delta * output.derivative()
        # For cross-entropy with sigmoid the derivative cancels out, so nothing is added.

        #initialize the gradients of the weights and biases
        gradients = []
        #reverse the layers and get the gradients of the weights and biases
        for index in reversed(range(len(self.layers))):
            layer = self.layers[index]
            #calculate the gradients of the weights and biases
            gradients.append((delta.T @ layer.last_input, delta.sum(axis=0)))
            #if the index is greater than 0
            if index > 0:
                #calculate the delta of the previous layer
                delta = (delta @ layer.weights) * self.layers[index - 1].derivative()
        #reverse the gradients
        return gradients[::-1]

    def _update(self, gradients):
        #update the weights and biases
        for layer, (weight_gradient, bias_gradient) in zip(self.layers, gradients):
            #update the weights
            layer.weights -= self.config.learning_rate * weight_gradient
            #update the biases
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
