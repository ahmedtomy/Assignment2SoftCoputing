"""Sequential hybrid: raw row -> NN (probability of bad credit) -> fuzzy system (risk score)."""
import numpy as np
from sklearn.metrics import f1_score

from nn import compute_metrics

RISK_LEVELS = ((35, "low"), (65, "medium"), (101, "high"))


def risk_level(score):
    return next(name for limit, name in RISK_LEVELS if score < limit)


class HybridSystem:
    def __init__(self, model, fuzzy_system, feature_names, threshold=50.0):
        """model: nn.Model (scaler + selected features + network).
        feature_names: raw column names of the dataset, to locate the fuzzy inputs."""
        self.model = model
        self.fuzzy = fuzzy_system
        self.threshold = threshold
        names = list(feature_names)
        try:
            self._columns = {spec.name: names.index(spec.name) for spec in fuzzy_system.inputs}
        except ValueError as error:
            raise ValueError(f"Fuzzy input not found in dataset columns {names}") from error

    def predict_scores(self, raw_rows):
        """Returns (NN probabilities, fuzzy risk scores), one per row."""
        rows = np.atleast_2d(np.asarray(raw_rows, dtype=float))
        probabilities = self.model.predict(rows).ravel()
        scores = np.array([
            self.fuzzy.score(p, {name: row[col] for name, col in self._columns.items()})
            for p, row in zip(probabilities, rows)])
        return probabilities, scores

    def predict(self, raw_rows):
        """Final class: 1 = bad credit risk, 0 = good."""
        return (self.predict_scores(raw_rows)[1] >= self.threshold).astype(int)

    def tune_threshold(self, raw_rows, targets, candidates=range(20, 81, 2)):
        """Picks the score threshold with the best F1 on VALIDATION data (never on test)."""
        actual = np.asarray(targets).ravel()
        scores = self.predict_scores(raw_rows)[1]
        best = max(candidates, key=lambda t: f1_score(actual, scores >= t, zero_division=0))
        self.threshold = float(best)
        return self.threshold


class _ScoreView:
    """Makes the hybrid look like a network so compute_metrics can be reused unchanged."""
    def __init__(self, hybrid):
        self.hybrid = hybrid

    def predict(self, raw_rows):
        return self.hybrid.predict_scores(raw_rows)[1].reshape(-1, 1) / 100


def hybrid_metrics(hybrid, raw_rows, targets):
    return compute_metrics(_ScoreView(hybrid), raw_rows, targets, threshold=hybrid.threshold / 100)
