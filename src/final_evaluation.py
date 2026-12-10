"""Final evaluation: refit on train + validation, score ONCE on the test season."""
import sys

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from features import PROCESSED
from poisson_model import (binary_scores, derive_markets, goal_model,
                           scoreline_matrices)
from split import FEATURES, LABELS, evaluate, load_splits

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = PROCESSED.parents[1]
REPORTS, MODELS = ROOT / "reports", ROOT / "models"

# Settings chosen on the validation seasons (see reports/validation_*.csv)
LOGREG_C = 0.01
RF_DEPTH, RF_LEAF = 8, 40
XGB_DEPTH, XGB_ROUNDS = 2, 181
POISSON_ALPHA = 0.3


def per_match_loss(y, probs):
    return -np.log(np.clip(probs[np.arange(len(y)), y], 1e-15, 1))


def bootstrap_ci(diff, n=2000, seed=0):
    """95% interval for the mean of per-match loss differences."""
    idx = np.random.default_rng(seed).integers(0, len(diff), (n, len(diff)))
    lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
    return diff.mean(), lo, hi


def main() -> None:
    results_file = REPORTS / "test_results.csv"
    if results_file.exists() and "--force" not in sys.argv:
        sys.exit("The test season was already evaluated. Re-running it to tweak "
                 "models would make it a second validation set (use --force "
                 "only to reproduce the same run).")

    parts = load_splits()
    fit = pd.concat([parts["train"], parts["val"]])
    test = parts["test"]
    X_fit, X_test = fit[FEATURES], test[FEATURES]
    y_fit, y_test = fit["FTR"].map(LABELS), test["FTR"].map(LABELS).to_numpy()
    print(f"fit on {len(fit)} matches, test on {len(test)} "
          f"({test['Date'].min().date()} to {test['Date'].max().date()})\n")

    logreg = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                           LogisticRegression(C=LOGREG_C, max_iter=5000)).fit(X_fit, y_fit)
    forest = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=500, max_depth=RF_DEPTH,
                               min_samples_leaf=RF_LEAF, random_state=42, n_jobs=-1),
    ).fit(X_fit, y_fit)
    xgb = XGBClassifier(n_estimators=XGB_ROUNDS, learning_rate=0.03,
                        max_depth=XGB_DEPTH, min_child_weight=5, subsample=0.8,
                        colsample_bytree=0.8, random_state=42).fit(X_fit, y_fit)
    home = goal_model(POISSON_ALPHA).fit(X_fit, fit["FTHG"])
    away = goal_model(POISSON_ALPHA).fit(X_fit, fit["FTAG"])

    lam_h, lam_a = home.predict(X_test), away.predict(X_test)
    matrices = scoreline_matrices(lam_h, lam_a)
    hda, over25, btts = derive_markets(matrices)

    base = y_fit.value_counts(normalize=True).sort_index().to_numpy()
    probs = {
        "Baseline": np.tile(base, (len(test), 1)),
        "Logistic Regression": logreg.predict_proba(X_test),
        "Random Forest": forest.predict_proba(X_test),
        "XGBoost": xgb.predict_proba(X_test),
        "Poisson": hda,
    }

    rows = []

    def add(task, model, scores):
        rows.extend({"task": task, "model": model, "metric": k, "value": round(float(v), 4)}
                    for k, v in scores.items())

    reports = []
    for name, p in probs.items():
        pred = p.argmax(axis=1)
        add("1X2", name, {**evaluate(y_test, p),
                          "macro_f1": f1_score(y_test, pred, average="macro", zero_division=0)})
        reports.append(f"=== {name} ===\n" + classification_report(
            y_test, pred, labels=[0, 1, 2], target_names=["H", "D", "A"], zero_division=0))

    # Goals, Over 2.5 and BTTS (Poisson only, against training-average baselines)
    y_over = ((test["FTHG"] + test["FTAG"]) >= 3).astype(int).to_numpy()
    y_btts = ((test["FTHG"] > 0) & (test["FTAG"] > 0)).astype(int).to_numpy()
    for side, col, lam in [("home", "FTHG", lam_h), ("away", "FTAG", lam_a)]:
        for name, pred in [("Poisson", lam), ("Baseline", np.full(len(test), fit[col].mean()))]:
            add(f"goals ({side})", name, {
                "MAE": mean_absolute_error(test[col], pred),
                "RMSE": np.sqrt(mean_squared_error(test[col], pred))})
    over_rate = ((fit["FTHG"] + fit["FTAG"]) >= 3).mean()
    btts_rate = ((fit["FTHG"] > 0) & (fit["FTAG"] > 0)).mean()
    add("Over 2.5", "Poisson", binary_scores(y_over, over25))
    add("Over 2.5", "Baseline", binary_scores(y_over, np.full(len(test), over_rate)))
    add("BTTS", "Poisson", binary_scores(y_btts, btts))
    add("BTTS", "Baseline", binary_scores(y_btts, np.full(len(test), btts_rate)))

    table = pd.DataFrame(rows)
    print("TEST SEASON (lower log loss, Brier, MAE, RMSE are better)")
    print(table.pivot_table(index=["task", "metric"], columns="model",
                            values="value", sort=False).to_string())

    print("\nIs the log-loss gap real? Mean per-match difference with 95% bootstrap interval")
    print("(negative = first model better; an interval containing 0 means no clear difference)")
    loss = {n: per_match_loss(y_test, p) for n, p in probs.items()}
    for a, b in [("Logistic Regression", "Baseline"), ("Random Forest", "Baseline"),
                 ("XGBoost", "Baseline"), ("Poisson", "Baseline"),
                 ("Random Forest", "Logistic Regression"),
                 ("XGBoost", "Logistic Regression"), ("Poisson", "Logistic Regression")]:
        mean, lo, hi = bootstrap_ci(loss[a] - loss[b])
        print(f"{a:20} vs {b:20} {mean:+.4f}  [{lo:+.4f}, {hi:+.4f}]")

    print("\nCalibration on test: average predicted probability vs actual frequency")
    for name, (pred, actual) in {
        "Home win": (hda[:, 0], y_test == 0), "Draw": (hda[:, 1], y_test == 1),
        "Away win": (hda[:, 2], y_test == 2), "Over 2.5": (over25, y_over),
        "BTTS": (btts, y_btts)}.items():
        print(f"{name:9} predicted {pred.mean():.3f}   actual {actual.mean():.3f}")

    print("\nConfusion matrices (rows = actual, cols = predicted; H, D, A)")
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, name in zip(axes, ["Logistic Regression", "Random Forest", "XGBoost", "Poisson"]):
        cm = confusion_matrix(y_test, probs[name].argmax(axis=1), labels=[0, 1, 2])
        print(f"\n{name}\n{cm}")
        ax.imshow(cm, cmap="Blues")
        ax.set_title(name)
        ax.set_xticks(range(3), ["H", "D", "A"])
        ax.set_yticks(range(3), ["H", "D", "A"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(REPORTS / "confusion_matrices.png", dpi=150)

    table.to_csv(results_file, index=False)
    (REPORTS / "test_classification_reports.txt").write_text("\n".join(reports))
    joblib.dump(logreg, MODELS / "final_logreg.joblib")
    joblib.dump(forest, MODELS / "final_random_forest.joblib")
    xgb.save_model(MODELS / "final_xgboost.json")
    joblib.dump({"home": home, "away": away}, MODELS / "final_poisson.joblib")
    print("\nsaved reports/test_results.csv, confusion_matrices.png, "
          "test_classification_reports.txt and models/final_*")


if __name__ == "__main__":
    main()