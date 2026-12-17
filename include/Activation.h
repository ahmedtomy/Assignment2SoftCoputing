#pragma once
enum class ActivationType { ReLU, Sigmoid, Tanh };
class Activation {
public:
    static float apply(float x, ActivationType type);
    // x is the pre-activation value (z).
    static float derivative(float x, ActivationType type);
};
