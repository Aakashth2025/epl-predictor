"""Chronological splits, feature list, metrics and the baseline."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

from features import PROCESSED, STATS

SPLITS = {
    "train": ["1617", "1718", "1819", "1920", "2021", "2122", "2223"],
    "val": ["2324", "2425"],
    "test": ["2526"],
}
LABELS = {"H": 0, "D": 1, "A": 2}

FEATURES = (
    ["HomeElo", "AwayElo", "EloDiff"]
    + [f"{side}_{stat}{window}" for side in ["Home", "Away"]
       for window in ["_L5", "_Venue5"] for stat in STATS]
    + ["H2H_Count", "H2H_GD", "H2H_HomeWinRate"]
    + ["Home_Attack", "Home_Defence", "Away_Attack", "Away_Defence"]
)


def load_splits() -> dict:
    data = pd.read_csv(PROCESSED / "model_data.csv", dtype={"Season": str},
                       parse_dates=["Date"])
    return {name: data[data["Season"].isin(s)] for name, s in SPLITS.items()}


def evaluate(y_true, probs) -> dict:
    """probs has one column each for H, D, A."""
    onehot = np.eye(3)[y_true]
    return {
        "accuracy": accuracy_score(y_true, probs.argmax(axis=1)),
        "log_loss": log_loss(y_true, probs, labels=[0, 1, 2]),
        "brier": float(((probs - onehot) ** 2).sum(axis=1).mean()),
    }


def main() -> None:
    parts = load_splits()
    assert len(FEATURES) == 30 and set(FEATURES) <= set(parts["train"].columns)
    assert parts["train"]["Date"].max() < parts["val"]["Date"].min()
    assert parts["val"]["Date"].max() < parts["test"]["Date"].min()

    for name, df in parts.items():
        print(f"{name:5} {len(df):5} matches  "
              f"{df['Date'].min().date()} to {df['Date'].max().date()}")

    # Baseline: every match gets the training set's H/D/A frequencies
    rates = parts["train"]["FTR"].map(LABELS).value_counts(normalize=True).sort_index()
    y_val = parts["val"]["FTR"].map(LABELS).to_numpy()
    probs = np.tile(rates.to_numpy(), (len(y_val), 1))
    print("\nbaseline probabilities H/D/A:", rates.round(3).tolist())
    print("validation:", {k: round(v, 4) for k, v in evaluate(y_val, probs).items()})


if __name__ == "__main__":
    main()