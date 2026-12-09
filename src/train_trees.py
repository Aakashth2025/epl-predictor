"""Random Forest and XGBoost, tuned on the validation seasons."""
import itertools

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

from features import PROCESSED
from split import FEATURES, LABELS, evaluate, load_splits

ROOT = PROCESSED.parents[1]


def main() -> None:
    parts = load_splits()
    X_train, X_val = parts["train"][FEATURES], parts["val"][FEATURES]
    y_train = parts["train"]["FTR"].map(LABELS)
    y_val = parts["val"]["FTR"].map(LABELS)

    results = {}

    # Random Forest (needs imputation; trees are not affected by scaling)
    best = None
    for depth, leaf in itertools.product([3, 5, 8], [10, 20, 40]):
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=500, max_depth=depth,
                                   min_samples_leaf=leaf, random_state=42, n_jobs=-1),
        )
        model.fit(X_train, y_train)
        scores = evaluate(y_val, model.predict_proba(X_val))
        print(f"RF  depth={depth} leaf={leaf:<3}", {k: round(v, 4) for k, v in scores.items()})
        if best is None or scores["log_loss"] < best[0]["log_loss"]:
            best = (scores, model, f"depth={depth}, leaf={leaf}")
    results["Random Forest"] = best[:2]
    print("best RF:", best[2], "\n")

    # XGBoost (handles missing values itself)
    best = None
    for depth in [2, 3, 4]:
        model = XGBClassifier(
            n_estimators=1000, learning_rate=0.03, max_depth=depth,
            min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
            eval_metric="mlogloss", early_stopping_rounds=30, random_state=42,
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        scores = evaluate(y_val, model.predict_proba(X_val))
        print(f"XGB depth={depth} rounds={model.best_iteration + 1:<4}",
              {k: round(v, 4) for k, v in scores.items()})
        if best is None or scores["log_loss"] < best[0]["log_loss"]:
            best = (scores, model, f"depth={depth}, rounds={model.best_iteration + 1}")
    results["XGBoost"] = best[:2]
    print("best XGB:", best[2], "\n")

    # Compare with the saved Logistic Regression
    logreg = joblib.load(ROOT / "models" / "logreg.joblib")
    results["Logistic Regression"] = (evaluate(y_val, logreg.predict_proba(X_val)), logreg)

    table = pd.DataFrame({name: scores for name, (scores, _) in results.items()}).T
    print("VALIDATION (lower log loss and Brier are better)")
    print(table.round(4).sort_values("log_loss").to_string())
    (ROOT / "reports").mkdir(exist_ok=True)
    table.round(4).to_csv(ROOT / "reports" / "validation_results.csv")

    joblib.dump(results["Random Forest"][1], ROOT / "models" / "random_forest.joblib")
    results["XGBoost"][1].save_model(ROOT / "models" / "xgboost.json")


if __name__ == "__main__":
    main()