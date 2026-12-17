from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class Dataset:
    feature_names: list
    inputs: np.ndarray   # [row, feature]
    targets: np.ndarray  # [row, 0], the shape NN.train expects


def load_csv(path, target_column):
    table = pd.read_csv(path, na_values="?").dropna().astype(float)
    if target_column not in table.columns:
        raise ValueError(f"Target column not found: {target_column}")
    if table.empty:
        raise ValueError(f"Dataset has no usable rows: {path}")
    features = table.drop(columns=target_column)
    return Dataset(list(features.columns), features.to_numpy(),
                   table[[target_column]].to_numpy())


def split_dataset(data, train_ratio, validation_ratio, seed):
    rows = len(data.inputs)
    train_x, rest_x, train_y, rest_y = train_test_split(
        data.inputs, data.targets, train_size=round(rows * train_ratio),
        stratify=data.targets, random_state=seed)
    validation_x, test_x, validation_y, test_y = train_test_split(
        rest_x, rest_y, train_size=round(rows * validation_ratio),
        stratify=rest_y, random_state=seed)
    return (Dataset(data.feature_names, train_x, train_y),
            Dataset(data.feature_names, validation_x, validation_y),
            Dataset(data.feature_names, test_x, test_y))


def select_features(data, columns):
    columns = list(columns)
    if not columns:
        raise ValueError("Select at least one feature.")
    if min(columns) < 0 or max(columns) >= len(data.feature_names):
        raise ValueError("Feature index out of range.")
    return Dataset([data.feature_names[c] for c in columns],
                   data.inputs[:, columns], data.targets)
