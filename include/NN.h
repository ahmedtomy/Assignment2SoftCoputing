#pragma once
#include "Config.h"
#include "Layer.h"
#include <cstddef>
#include <random>
#include <vector>
class NN {
public:
    NN(std::size_t inputSize, const Config& config = Config{});
    void addLayer(std::size_t outputSize, ActivationType activation);
    std::vector<float> forward(const std::vector<float>& input);
    std::vector<float> predict(const std::vector<float>& input);
    using Matrix = std::vector<std::vector<float>>;
    std::vector<float> train(const Matrix& inputs, const Matrix& targets);
    float evaluate(const Matrix& inputs, const Matrix& targets);
    const Config& getConfig() const;
    const std::vector<Layer>& getLayers() const;
    std::vector<Layer>& getLayers();
private:
    std::vector<Layer> layers;
    Config config;
    std::size_t inputSize, currentSize;
    std::mt19937 generator;
};
