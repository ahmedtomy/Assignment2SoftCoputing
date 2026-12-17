"""
Fuzzy stage of the neuro-fuzzy hybrid (second stage of the sequential pipeline).

Inputs : the NN's probability of bad credit (0..1) plus a few interpretable raw
         features, for example loan amount and duration.
Output : a crisp risk score from 0 (very safe) to 100 (very risky).

Membership functions for the raw features are built from the training data
(percentiles), so they adapt to the real scale of each column. The rules are
written in terms of "safe / moderate / risky", so they do not depend on whether
a high or a low raw value is the risky one.
"""
from dataclasses import dataclass
from functools import reduce
from operator import and_, or_

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

RULE_TEXT = [
    "IF nn_prob is high THEN risk is high",
    "IF nn_prob is medium AND any input is risky THEN risk is high",
    "IF nn_prob is medium THEN risk is medium",
    "IF nn_prob is medium AND all inputs are safe THEN risk is low",
    "IF nn_prob is low AND all inputs are risky THEN risk is medium",
    "IF nn_prob is low THEN risk is low",
    "IF nn_prob is high AND all inputs are safe THEN risk is medium",
]


@dataclass(frozen=True)
class FuzzyInput:
    name: str                       # column name in the dataset
    higher_is_riskier: bool = True  # False for features such as age


class FuzzyRiskSystem:
    def __init__(self, inputs):
        self.inputs = list(inputs)
        if not self.inputs:
            raise ValueError("Give at least one fuzzy input.")
        self.ranges = {}            # name -> (low, high) of the universe
        self._vars = {}
        self._simulation = None

    def fit(self, columns):
        """columns: {feature name: 1-D array of raw TRAINING values}."""
        nn_prob = ctrl.Antecedent(np.linspace(0, 1, 101), "nn_prob")
        nn_prob["low"] = fuzz.trapmf(nn_prob.universe, [0, 0, 0.2, 0.45])
        nn_prob["medium"] = fuzz.trimf(nn_prob.universe, [0.25, 0.5, 0.75])
        nn_prob["high"] = fuzz.trapmf(nn_prob.universe, [0.55, 0.8, 1, 1])

        features = []
        for spec in self.inputs:
            values = np.asarray(columns[spec.name], dtype=float)
            low, q1, q2, q3, high = np.percentile(values, [5, 25, 50, 75, 95])
            if not (low < high and q1 < q3):
                raise ValueError(f"'{spec.name}' has too little variation for 3 fuzzy sets.")
            self.ranges[spec.name] = (low, high)
            var = ctrl.Antecedent(np.linspace(low, high, 200), spec.name)
            u = var.universe
            small = fuzz.trapmf(u, [low, low, q1, q2])
            middle = fuzz.trimf(u, [q1, q2, q3])
            large = fuzz.trapmf(u, [q2, q3, high, high])
            var["safe"], var["risky"] = (small, large) if spec.higher_is_riskier else (large, small)
            var["moderate"] = middle
            features.append(var)
            self._vars[spec.name] = var

        risk = ctrl.Consequent(np.linspace(0, 100, 201), "risk", defuzzify_method="centroid")
        risk["low"] = fuzz.trapmf(risk.universe, [0, 0, 20, 45])
        risk["medium"] = fuzz.trimf(risk.universe, [25, 50, 75])
        risk["high"] = fuzz.trapmf(risk.universe, [55, 80, 100, 100])
        self._nn_prob, self._risk = nn_prob, risk

        any_risky = reduce(or_, (f["risky"] for f in features))
        all_risky = reduce(and_, (f["risky"] for f in features))
        all_safe = reduce(and_, (f["safe"] for f in features))
        rules = [
            ctrl.Rule(nn_prob["high"], risk["high"]),
            ctrl.Rule(nn_prob["medium"] & any_risky, risk["high"]),
            ctrl.Rule(nn_prob["medium"], risk["medium"]),
            ctrl.Rule(nn_prob["medium"] & all_safe, risk["low"]),
            ctrl.Rule(nn_prob["low"] & all_risky, risk["medium"]),
            ctrl.Rule(nn_prob["low"], risk["low"]),
            ctrl.Rule(nn_prob["high"] & all_safe, risk["medium"]),
        ]
        self._simulation = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))
        return self

    def score(self, nn_probability, raw_values):
        """raw_values: {feature name: raw value}. Returns a risk score in 0..100."""
        if self._simulation is None:
            raise RuntimeError("Call fit() first.")
        self._simulation.input["nn_prob"] = float(np.clip(nn_probability, 0, 1))
        for name, (low, high) in self.ranges.items():
            self._simulation.input[name] = float(np.clip(raw_values[name], low, high))
        self._simulation.compute()
        return float(self._simulation.output["risk"])

    def save_membership_plots(self, folder):
        """Saves one PNG per variable, for the report."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from pathlib import Path
        Path(folder).mkdir(parents=True, exist_ok=True)
        for var in [self._nn_prob, *self._vars.values(), self._risk]:
            fig, axis = plt.subplots(figsize=(6, 3))
            for term in var.terms.values():
                axis.plot(var.universe, term.mf, label=term.label)
            axis.set_title(var.label)
            axis.set_ylabel("membership")
            axis.legend()
            fig.tight_layout()
            fig.savefig(Path(folder) / f"membership_{var.label}.png", dpi=150)
            plt.close(fig)
