"""XOR is not linearly separable, so solving it requires a hidden layer."""
from nn import NN, Config

inputs = [[0, 0], [0, 1], [1, 0], [1, 1]]
targets = [[0], [1], [1], [0]]

network = NN(2, Config(learning_rate=0.5, epochs=5000, batch_size=4, seed=42,
                       loss="BinaryCrossEntropy"))
network.add_layer(4, "Tanh")
network.add_layer(1, "Sigmoid")

print(f"Loss before training: {network.evaluate(inputs, targets):.4f}")
network.train(inputs, targets)
print(f"Loss after training: {network.evaluate(inputs, targets):.4f}")
for row, target in zip(inputs, targets):
    print(f"{row[0]} XOR {row[1]} = {network.predict(row)[0]:.4f} (expected {target[0]})")
