#pragma once
#include "Activation.h"
#include <cstddef>
#include <random>
#include <vector>
class Layer {
public:
    Layer(std::size_t inputSize, std::size_t outputSize,
          ActivationType activation, std::mt19937& generator);
    std::vector<float> forward(const std::vector<float>& input);
    std::size_t getInputSize() const;
    std::size_t getOutputSize() const;
    ActivationType getActivation() const;
    const std::vector<std::vector<float>>& getWeights() const;
    std::vector<std::vector<float>>& getWeights();
    const std::vector<float>& getBiases() const;
    std::vector<float>& getBiases();
    void setWeights(const std::vector<std::vector<float>>& newWeights);
    void setBiases(const std::vector<float>& newBiases);
    const std::vector<float>& getLastInput() const;
    const std::vector<float>& getLastZ() const;
    const std::vector<float>& getLastOutput() const;
private:
    std::vector<std::vector<float>> weights; // [neuron][input]
    std::vector<float> biases;
    ActivationType activation;
    std::size_t inputSize, outputSize;
    std::vector<float> lastInput, lastZ, lastOutput;
};
