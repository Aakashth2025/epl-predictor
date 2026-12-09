"""Score every saved model on each validation season separately."""
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from features import PROCESSED
from split import FEATURES, LABELS, SPLITS, evaluate, load_splits

ROOT = PROCESSED.parents[1]


def main() -> None:
    parts = load_splits()
    train_y = parts["train"]["FTR"].map(LABELS)
    base = train_y.value_counts(normalize=True).sort_index().to_numpy()

    xgb = XGBClassifier()
    xgb.load_model(ROOT / "models" / "xgboost.json")
    models = {
        "Baseline": lambda X: np.tile(base, (len(X), 1)),
        "Logistic Regression": joblib.load(ROOT / "models" / "logreg.joblib").predict_proba,
        "Random Forest": joblib.load(ROOT / "models" / "random_forest.joblib").predict_proba,
        "XGBoost": xgb.predict_proba,
    }

    val = parts["val"]
    rows = []
    for name, predict in models.items():
        for season in SPLITS["val"] + ["both"]:
            part = val if season == "both" else val[val["Season"] == season]
            scores = evaluate(part["FTR"].map(LABELS).to_numpy(), predict(part[FEATURES]))
            rows.append({"model": name, "season": season, "matches": len(part), **scores})
    table = pd.DataFrame(rows).round(4)

    # Sanity check: must reproduce the earlier validation table
    earlier = pd.read_csv(ROOT / "reports" / "validation_results.csv", index_col=0)
    both = table[table["season"] == "both"].set_index("model")
    for name in earlier.index:
        assert abs(both.loc[name, "log_loss"] - earlier.loc[name, "log_loss"]) < 1e-3, name
    print("check: matches validation_results.csv\n")

    table.to_csv(ROOT / "reports" / "validation_by_season.csv", index=False)
    print(table.pivot(index="model", columns="season", values="log_loss")
          .rename_axis(columns="log loss").to_string())
    print()
    print(table.pivot(index="model", columns="season", values="accuracy")
          .rename_axis(columns="accuracy").to_string())
    print("\nsaved reports/validation_by_season.csv")


if __name__ == "__main__":
    main()