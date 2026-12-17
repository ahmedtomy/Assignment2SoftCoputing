# Credit Risk Prediction with a Neural Network

A neural network written from scratch in Python that predicts whether a loan
applicant is a good or bad credit risk. NumPy is used for matrix maths, pandas for
reading the dataset, and scikit-learn for splitting, normalization and evaluation
metrics. The network itself does not use any neural network library.

The genetic algorithm (GA) part of the hybrid system is not included yet.

## Setup

The project uses [uv](https://docs.astral.sh/uv/) to manage Python and the libraries.

1. Install uv (once per computer):

   ```bash
   # macOS / Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh

   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

   Open a new terminal afterwards and check it with `uv --version`.

2. From the project folder (the one containing `pyproject.toml`), run:

   ```bash
   uv sync
   ```

   This creates a `.venv` folder with the exact library versions listed in `uv.lock`.
   If Python 3.12 is missing, uv downloads it.

## Run

Run these from the project folder. There is no need to activate `.venv`.

| Command | What it does |
|---|---|
| `uv run python/german_credit.py` | Trains and scores the network, then saves and reloads the model |
| `uv run python/xor_demo.py` | Small example: learns XOR |

## Keeping uv in sync

| Situation | Command |
|---|---|
| You pulled changes from GitHub | `uv sync` |
| You need a new library | `uv add <name>` |
| You want to remove a library | `uv remove <name>` |
| The environment is broken | Delete `.venv`, then run `uv sync` |

After `uv add` or `uv remove`, commit both `pyproject.toml` and `uv.lock` so that
everyone gets the same versions. Do not commit `.venv`, and do not use `pip install`:
uv does not record it, so it will not reach your teammates.

## Using the network in your code

Put your script in the `python/` folder so that it can import `nn`:

```python
from sklearn.preprocessing import StandardScaler

from nn import (NN, Config, Model, compute_metrics, load_csv, load_model, save_model,
                select_features, split_dataset)

data = load_csv("data/german_credit.csv", "bad_risk")
train, validation, test = split_dataset(data, 0.70, 0.15, seed=42)

# Choose feature columns by number.
columns = [0, 1, 2, 4]
train_part = select_features(train, columns)
validation_part = select_features(validation, columns)

# Learn the scaling from the training rows only.
scaler = StandardScaler()
train_x = scaler.fit_transform(train_part.inputs)
validation_x = scaler.transform(validation_part.inputs)

# Define and train the network.
config = Config(learning_rate=0.05, epochs=100, batch_size=16, loss="BinaryCrossEntropy")
network = NN(len(columns), config)
network.add_layer(16, "ReLU")
network.add_layer(1, "Sigmoid")
network.train(train_x, train_part.targets)

metrics = compute_metrics(network, validation_x, validation_part.targets)
print(metrics["accuracy"], metrics["f1"])

# Save, load and predict from raw rows. The output is the risk score, from 0 to 1.
save_model(Model(network, scaler, columns), "my_model.json")
model = load_model("my_model.json")
print(model.predict(test.inputs[0]))
```

Available activations are `ReLU`, `Sigmoid` and `Tanh`. Available losses are `MSE` and
`BinaryCrossEntropy`, which needs a `Sigmoid` output layer.

Use the validation set to compare settings, and the test set only for the final result.

## Project structure

```
data/german_credit.csv    Dataset
python/german_credit.py   Main demo
python/xor_demo.py        XOR demo
python/nn/
    config.py             Hyperparameters
    activation.py         Activation functions and derivatives
    layer.py              Fully connected layer
    network.py            Forward pass, backpropagation, training, evaluation
    dataset.py            CSV loading, splitting, feature selection
    metrics.py            Accuracy, precision, recall, F1, confusion matrix
    model.py              Saving and loading models as JSON
```

## Dataset

UCI Statlog (German Credit Data), numeric version: 1000 applicants and 24 numeric
features. The target `bad_risk` is 1 for a bad risk (300 rows) and 0 for a good
risk (700 rows). Always answering "good" already gives 70% accuracy, so check F1 and
recall as well as accuracy.

Source: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data
