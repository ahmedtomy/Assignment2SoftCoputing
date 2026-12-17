#pragma once
#include <cstdint>
enum class LossType { MSE, BinaryCrossEntropy };
struct Config {
    float learningRate = 0.01f;
    int epochs = 1000;
    int batchSize = 32;
    std::uint32_t seed = 42;
    LossType loss = LossType::MSE;
};
