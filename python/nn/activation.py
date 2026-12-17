"""Activation functions and their derivatives. z is the value before activation."""
import numpy as np


def relu(z):
    return np.maximum(z, 0.0)


def relu_derivative(z):
    return (z > 0).astype(float)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))  # clip avoids overflow


def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1.0 - s)


def tanh_derivative(z):
    return 1.0 - np.tanh(z) ** 2


# name: (function, derivative)
ACTIVATIONS = {
    "ReLU": (relu, relu_derivative),
    "Sigmoid": (sigmoid, sigmoid_derivative),
    "Tanh": (np.tanh, tanh_derivative),
}
