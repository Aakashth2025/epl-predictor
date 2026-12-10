"""Poisson regression: expected goals, scorelines and derived markets."""
import joblib
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import (log_loss, mean_absolute_error,
                             mean_poisson_deviance, mean_squared_error)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import PROCESSED
from split import FEATURES, LABELS, evaluate, load_splits

ROOT = PROCESSED.parents[1]
MAX_GOALS = 10  # scorelines from 0-0 up to 10-10


def goal_model(alpha: float):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         PoissonRegressor(alpha=alpha, max_iter=1000))


def scoreline_matrices(lam_home, lam_away) -> np.ndarray:
    """(n, 11, 11) array: [match, home goals, away goals] -> probability."""
    k = np.arange(MAX_GOALS + 1)
    p_home = poisson.pmf(k, np.asarray(lam_home)[:, None])
    p_away = poisson.pmf(k, np.asarray(lam_away)[:, None])
    m = p_home[:, :, None] * p_away[:, None, :]  # independence assumption
    return m / m.sum(axis=(1, 2), keepdims=True)


def derive_markets(m: np.ndarray):
    """Win/draw/loss, Over 2.5 and BTTS probabilities from scoreline matrices."""
    i, j = np.indices((MAX_GOALS + 1, MAX_GOALS + 1))  # i = home, j = away goals
    hda = np.column_stack([m[:, i > j].sum(1), m[:, i == j].sum(1), m[:, i < j].sum(1)])
    over25 = m[:, (i + j) >= 3].sum(1)
    btts = m[:, 1:, 1:].sum(axis=(1, 2))
    return hda, over25, btts


def top_scorelines(matrix: np.ndarray, k: int = 3):
    """The k most likely (home goals, away goals, probability) for one match."""
    order = np.argsort(matrix.ravel())[::-1][:k]
    return [(*divmod(int(o), MAX_GOALS + 1), float(matrix.ravel()[o])) for o in order]


def binary_scores(y, p) -> dict:
    return {"log_loss": log_loss(y, p, labels=[0, 1]),
            "brier": float(np.mean((p - y) ** 2))}


def main() -> None:
    parts = load_splits()
    train, val = parts["train"], parts["val"]
    X_train, X_val = train[FEATURES], val[FEATURES]

    # Tune the regularisation strength on validation Poisson deviance
    best = None
    for alpha in [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
        home = goal_model(alpha).fit(X_train, train["FTHG"])
        away = goal_model(alpha).fit(X_train, train["FTAG"])
        dev_h = mean_poisson_deviance(val["FTHG"], home.predict(X_val))
        dev_a = mean_poisson_deviance(val["FTAG"], away.predict(X_val))
        print(f"alpha={alpha:<7} deviance home={dev_h:.4f} away={dev_a:.4f}")
        if best is None or dev_h + dev_a < best[0]:
            best = (dev_h + dev_a, alpha, home, away)
    _, alpha, home, away = best
    print("best alpha:", alpha)

    lam_h, lam_a = home.predict(X_val), away.predict(X_val)
    matrices = scoreline_matrices(lam_h, lam_a)
    hda, over25, btts = derive_markets(matrices)

    y_res = val["FTR"].map(LABELS).to_numpy()
    y_over = ((val["FTHG"] + val["FTAG"]) >= 3).astype(int).to_numpy()
    y_btts = ((val["FTHG"] > 0) & (val["FTAG"] > 0)).astype(int).to_numpy()

    # Baselines use training-set averages only
    base_goals = (train["FTHG"].mean(), train["FTAG"].mean())
    base_hda = train["FTR"].map(LABELS).value_counts(normalize=True).sort_index().to_numpy()
    base_over = float(((train["FTHG"] + train["FTAG"]) >= 3).mean())
    base_btts = float(((train["FTHG"] > 0) & (train["FTAG"] > 0)).mean())
    logreg = joblib.load(ROOT / "models" / "logreg.joblib")

    rows = []

    def add(task, model, scores):
        rows.extend({"task": task, "model": model, "metric": k, "value": round(v, 4)}
                    for k, v in scores.items())

    add("1X2", "Poisson", evaluate(y_res, hda))
    add("1X2", "Logistic Regression", evaluate(y_res, logreg.predict_proba(X_val)))
    add("1X2", "Baseline", evaluate(y_res, np.tile(base_hda, (len(val), 1))))
    for side, col, lam, base in [("home", "FTHG", lam_h, base_goals[0]),
                                 ("away", "FTAG", lam_a, base_goals[1])]:
        for model, pred in [("Poisson", lam), ("Baseline", np.full(len(val), base))]:
            add(f"goals ({side})", model,
                {"MAE": mean_absolute_error(val[col], pred),
                 "RMSE": float(np.sqrt(mean_squared_error(val[col], pred)))})
    add("Over 2.5", "Poisson", binary_scores(y_over, over25))
    add("Over 2.5", "Baseline", binary_scores(y_over, np.full(len(val), base_over)))
    add("BTTS", "Poisson", binary_scores(y_btts, btts))
    add("BTTS", "Baseline", binary_scores(y_btts, np.full(len(val), base_btts)))

    results = pd.DataFrame(rows)
    print("\nVALIDATION")
    print(results.pivot_table(index=["task", "metric"], columns="model",
                              values="value", sort=False).to_string())

    print("\nCalibration: average predicted probability vs actual frequency")
    pairs = {"Home win": (hda[:, 0], (y_res == 0)), "Draw": (hda[:, 1], (y_res == 1)),
             "Away win": (hda[:, 2], (y_res == 2)), "Over 2.5": (over25, y_over),
             "BTTS": (btts, y_btts)}
    for name, (pred, actual) in pairs.items():
        print(f"{name:9} predicted {pred.mean():.3f}   actual {actual.mean():.3f}")

    print("\nSample predictions (first 5 validation matches)")
    for n in range(5):
        r = val.iloc[n]
        (h, a, p), = top_scorelines(matrices[n], k=1)
        print(f"{r['HomeTeam']} v {r['AwayTeam']}: xG {lam_h[n]:.2f}-{lam_a[n]:.2f}, "
              f"likeliest {h}-{a} ({p:.1%}), actual {r['FTHG']}-{r['FTAG']}")

    results.to_csv(ROOT / "reports" / "poisson_validation.csv", index=False)
    joblib.dump({"home": home, "away": away}, ROOT / "models" / "poisson.joblib")


if __name__ == "__main__":
    main()