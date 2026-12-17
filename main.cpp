#include "NN.h"
#include <iostream>
#include <vector>
int main() {
    Config config;
    config.learningRate=0.01f;
    config.epochs=1000;
    config.batchSize=4;
    config.seed=42;
    NN network(2, config);
    network.addLayer(4, ActivationType::ReLU);
    network.addLayer(1, ActivationType::Sigmoid);
    const std::vector<float> prediction=network.predict({0.5f, 0.8f});
    std::cout << "Prediction: " << prediction[0] << '\\n';
}
