#include "Activation.h"
#include <cmath>
float Activation::apply(float x, ActivationType type) {
    switch (type) {
        case ActivationType::ReLU: return x > 0.0f ? x : 0.0f;
        case ActivationType::Sigmoid: return 1.0f / (1.0f + std::exp(-x));
        case ActivationType::Tanh: return std::tanh(x);
    }
    return x;
}
float Activation::derivative(float x, ActivationType type) {
    switch (type) {
        case ActivationType::ReLU: return x > 0.0f ? 1.0f : 0.0f;
        case ActivationType::Sigmoid: {
            const float s = apply(x, ActivationType::Sigmoid);
            return s * (1.0f - s);
        }
        case ActivationType::Tanh: {
            const float t = std::tanh(x);
            return 1.0f - t * t;
        }
    }
    return 1.0f;
}
