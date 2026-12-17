#include "NN.h"
#include <stdexcept>
NN::NN(std::size_t in, const Config& cfg)
    : config(cfg), inputSize(in), currentSize(in), generator(cfg.seed) {
    if (!in) throw std::invalid_argument("Network input size must be greater than zero.");
    if (cfg.learningRate<=0 || cfg.epochs<=0 || cfg.batchSize<=0)
        throw std::invalid_argument("Learning rate, epochs and batch size must be positive.");
}
void NN::addLayer(std::size_t out, ActivationType act) {
    if (!out) throw std::invalid_argument("Layer output size must be greater than zero.");
    layers.emplace_back(currentSize, out, act, generator);
    currentSize=out;
}
std::vector<float> NN::forward(const std::vector<float>& input) {
    if (input.size()!=inputSize) throw std::invalid_argument("Network input size mismatch.");
    if (layers.empty()) throw std::logic_error("Add a layer before calling forward().");
    std::vector<float> result=input;
    for (Layer& layer:layers) result=layer.forward(result);
    return result;
}
std::vector<float> NN::predict(const std::vector<float>& input) { return forward(input); }
const Config& NN::getConfig() const { return config; }
const std::vector<Layer>& NN::getLayers() const { return layers; }
std::vector<Layer>& NN::getLayers() { return layers; }
