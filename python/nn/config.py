from dataclasses import dataclass


@dataclass
class Config:
    learning_rate: float = 0.01
    epochs: int = 1000
    batch_size: int = 32
    seed: int = 42
    loss: str = "MSE"  # "MSE" or "BinaryCrossEntropy"

    def __post_init__(self):
        if self.learning_rate <= 0 or self.epochs <= 0 or self.batch_size <= 0:
            raise ValueError("Learning rate, epochs and batch size must be positive.")
        if self.loss not in ("MSE", "BinaryCrossEntropy"):
            raise ValueError(f"Unknown loss: {self.loss}")
