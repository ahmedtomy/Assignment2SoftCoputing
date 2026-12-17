"""
Neuro-fuzzy hybrid, sequential strategy:
    raw row -> trained NN (probability of bad credit) -> fuzzy system (risk score) -> decision.
Compares the NN alone with the NN + fuzzy pipeline on the same validation and test rows.
"""
from pathlib import Path

from german_credit import DATA_PATH, MODEL_PATH, main as train_baseline, show
from fuzzy import FuzzyInput, FuzzyRiskSystem, HybridSystem, hybrid_metrics
from fuzzy.hybrid import risk_level
from nn import compute_metrics, load_csv, load_model, split_dataset

FOLDER = Path(__file__).resolve().parent

# Dataset column names used by the fuzzy stage. CHECK THESE against the CSV header.
# higher_is_riskier=False means a LOW value is the risky one (for example age).
FUZZY_INPUTS = [
    FuzzyInput("credit_amount", higher_is_riskier=True),
    FuzzyInput("duration", higher_is_riskier=True),
    FuzzyInput("age", higher_is_riskier=False),
]


def main():
    if not MODEL_PATH.exists():
        train_baseline()  # trains and saves the NN exactly as the baseline script does
    model = load_model(MODEL_PATH)

    data = load_csv(DATA_PATH, "bad_risk")
    missing = [spec.name for spec in FUZZY_INPUTS if spec.name not in data.feature_names]
    if missing:
        raise SystemExit(f"Fuzzy inputs {missing} are not columns of the dataset.\n"
                         f"Available columns: {data.feature_names}")
    # Same split and seed as german_credit.py, so every model sees the same rows.
    train, validation, test = split_dataset(data, 0.70, 0.15, seed=42)

    columns = {spec.name: train.inputs[:, data.feature_names.index(spec.name)]
               for spec in FUZZY_INPUTS}
    fuzzy = FuzzyRiskSystem(FUZZY_INPUTS).fit(columns)
    hybrid = HybridSystem(model, fuzzy, data.feature_names)
    print(f"Score threshold tuned on validation: {hybrid.tune_threshold(validation.inputs, validation.targets):.0f}")

    print("\n--- NN alone ---")
    show("Validation", compute_metrics(model, validation.inputs, validation.targets))
    show("Test", compute_metrics(model, test.inputs, test.targets))
    print("\n--- NN -> fuzzy hybrid ---")
    show("Validation", hybrid_metrics(hybrid, validation.inputs, validation.targets))
    show("Test", hybrid_metrics(hybrid, test.inputs, test.targets))

    print("\nExamples (test set):")
    probabilities, scores = hybrid.predict_scores(test.inputs[:5])
    for i, (p, s) in enumerate(zip(probabilities, scores)):
        inputs = ", ".join(f"{spec.name}={test.inputs[i, data.feature_names.index(spec.name)]:g}"
                           for spec in FUZZY_INPUTS)
        print(f"  NN prob {p:.2f} | {inputs} | risk score {s:.0f} ({risk_level(s)}) "
              f"| actual {'bad' if test.targets[i, 0] else 'good'}")

    fuzzy.save_membership_plots(FOLDER / "fuzzy_plots")
    print(f"\nMembership function plots saved to {FOLDER / 'fuzzy_plots'}")


if __name__ == "__main__":
    main()
