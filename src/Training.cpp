#include "NN.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace {
void validate(const NN& network, const NN::Matrix& inputs, const NN::Matrix& targets) {
    const auto& layers = network.getLayers();
    if (layers.empty()) throw std::logic_error("Add a layer before training or evaluating.");
    if (inputs.empty() || inputs.size() != targets.size())
        throw std::invalid_argument("Provide one target row per input and at least one sample.");

    const bool binary = network.getConfig().loss == LossType::BinaryCrossEntropy;
    if (binary && layers.back().getActivation() != ActivationType::Sigmoid)
        throw std::invalid_argument("Binary cross-entropy requires sigmoid outputs.");

    for (std::size_t i = 0; i < inputs.size(); ++i) {
        if (inputs[i].size() != layers.front().getInputSize() ||
            targets[i].size() != layers.back().getOutputSize())
            throw std::invalid_argument("Sample dimensions do not match the network.");
        for (float x : inputs[i])
            if (!std::isfinite(x)) throw std::invalid_argument("Inputs must be finite.");
        for (float y : targets[i])
            if (!std::isfinite(y) || (binary && (y < 0 || y > 1)))
                throw std::invalid_argument("Targets must be finite and in [0,1] for binary loss.");
    }
}

double sampleLoss(const Layer& output, const std::vector<float>& target, LossType loss) {
    double total = 0;
    for (std::size_t j = 0; j < target.size(); ++j) {
        if (loss == LossType::BinaryCrossEntropy) {
            const double z = output.getLastZ()[j];
            total += std::max(z, 0.0) - z * target[j] + std::log1p(std::exp(-std::abs(z)));
        } else {
            const double error = output.getLastOutput()[j] - target[j];
            total += error * error;
        }
    }
    return total / target.size();
}

struct Gradient {
    NN::Matrix weights;
    std::vector<float> biases;

    explicit Gradient(const Layer& layer)
        : weights(layer.getOutputSize(), std::vector<float>(layer.getInputSize())),
          biases(layer.getOutputSize()) {}
};

void backpropagate(const std::vector<Layer>& layers, const std::vector<float>& target,
                   LossType loss, std::vector<Gradient>& gradients) {
    const Layer& output = layers.back();
    std::vector<float> delta(target.size());
    for (std::size_t j = 0; j < target.size(); ++j) {
        delta[j] = (output.getLastOutput()[j] - target[j]) / target.size();
        if (loss == LossType::MSE)
            delta[j] *= 2 * Activation::derivative(output.getLastZ()[j], output.getActivation());
    }

    for (std::size_t l = layers.size(); l-- > 0;) {
        const Layer& layer = layers[l];
        Gradient& gradient = gradients[l];
        for (std::size_t j = 0; j < delta.size(); ++j) {
            gradient.biases[j] += delta[j];
            for (std::size_t i = 0; i < layer.getInputSize(); ++i)
                gradient.weights[j][i] += delta[j] * layer.getLastInput()[i];
        }
        if (l == 0) break;

        const Layer& previous = layers[l - 1];
        std::vector<float> previousDelta(previous.getOutputSize());
        for (std::size_t i = 0; i < previousDelta.size(); ++i) {
            for (std::size_t j = 0; j < delta.size(); ++j)
                previousDelta[i] += layer.getWeights()[j][i] * delta[j];
            previousDelta[i] *= Activation::derivative(previous.getLastZ()[i], previous.getActivation());
        }
        delta.swap(previousDelta);
    }
}
}

float NN::evaluate(const Matrix& inputs, const Matrix& targets) {
    validate(*this, inputs, targets);
    double total = 0;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        predict(inputs[i]);
        total += sampleLoss(layers.back(), targets[i], config.loss);
    }
    return static_cast<float>(total / inputs.size());
}

std::vector<float> NN::train(const Matrix& inputs, const Matrix& targets) {
    validate(*this, inputs, targets);
    std::vector<std::size_t> order(inputs.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::vector<float> history;
    std::vector<Gradient> gradients;
    for (const Layer& layer : layers) gradients.emplace_back(layer);

    for (int epoch = 0; epoch < config.epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), generator);
        double total = 0;
        for (std::size_t start = 0; start < order.size(); start += config.batchSize) {
            const auto end = std::min(start + config.batchSize, order.size());
            for (std::size_t k = start; k < end; ++k) {
                const auto index = order[k];
                forward(inputs[index]);
                total += sampleLoss(layers.back(), targets[index], config.loss);
                backpropagate(layers, targets[index], config.loss, gradients);
            }

            const float step = config.learningRate / (end - start);
            for (std::size_t l = 0; l < layers.size(); ++l) {
                Layer& layer = layers[l];
                Gradient& gradient = gradients[l];
                for (std::size_t j = 0; j < layer.getOutputSize(); ++j) {
                    layer.getBiases()[j] -= step * gradient.biases[j];
                    gradient.biases[j] = 0;
                    for (std::size_t i = 0; i < layer.getInputSize(); ++i) {
                        layer.getWeights()[j][i] -= step * gradient.weights[j][i];
                        gradient.weights[j][i] = 0;
                    }
                }
            }
        }
        history.push_back(static_cast<float>(total / inputs.size()));
    }
    return history;
}
