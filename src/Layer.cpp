#include "Layer.h"
#include <cmath>
#include <stdexcept>
Layer::Layer(std::size_t in, std::size_t out, ActivationType act,
             std::mt19937& generator)
    : activation(act), inputSize(in), outputSize(out) {
    if (!in || !out) throw std::invalid_argument("Layer sizes must be greater than zero.");
    const float limit = std::sqrt(6.0f / static_cast<float>(in + out));
    std::uniform_real_distribution<float> dist(-limit, limit);
    weights.resize(out, std::vector<float>(in));
    biases.assign(out, 0.0f);
    for (auto& row : weights)
        for (float& w : row) w = dist(generator);
}
std::vector<float> Layer::forward(const std::vector<float>& input) {
    if (input.size() != inputSize) throw std::invalid_argument("Layer input size mismatch.");
    lastInput = input;
    lastZ.assign(outputSize, 0.0f);
    lastOutput.assign(outputSize, 0.0f);
    for (std::size_t n=0; n<outputSize; ++n) {
        float sum = biases[n];
        for (std::size_t i=0; i<inputSize; ++i) sum += weights[n][i]*input[i];
        lastZ[n] = sum;
        lastOutput[n] = Activation::apply(sum, activation);
    }
    return lastOutput;
}
std::size_t Layer::getInputSize() const { return inputSize; }
std::size_t Layer::getOutputSize() const { return outputSize; }
ActivationType Layer::getActivation() const { return activation; }
const std::vector<std::vector<float>>& Layer::getWeights() const { return weights; }
std::vector<std::vector<float>>& Layer::getWeights() { return weights; }
const std::vector<float>& Layer::getBiases() const { return biases; }
std::vector<float>& Layer::getBiases() { return biases; }
void Layer::setWeights(const std::vector<std::vector<float>>& v) {
    if (v.size()!=outputSize) throw std::invalid_argument("Weight output dimension mismatch.");
    for (const auto& row:v)
        if (row.size()!=inputSize) throw std::invalid_argument("Weight input dimension mismatch.");
    weights=v;
}
void Layer::setBiases(const std::vector<float>& v) {
    if (v.size()!=outputSize) throw std::invalid_argument("Bias dimension mismatch.");
    biases=v;
}
const std::vector<float>& Layer::getLastInput() const { return lastInput; }
const std::vector<float>& Layer::getLastZ() const { return lastZ; }
const std::vector<float>& Layer::getLastOutput() const { return lastOutput; }
