"""Feature-group ablation on the validation seasons (the test season is not used)."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_poisson_deviance

from features import PROCESSED
from final_evaluation import bootstrap_ci, per_match_loss
from poisson_model import derive_markets, goal_model, scoreline_matrices
from split import FEATURES, LABELS, evaluate, load_splits

ROOT = PROCESSED.parents[1]
ALPHAS = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]

ELO = [f for f in FEATURES if "Elo" in f]
FORM = [f for f in FEATURES if f.endswith(("_L5", "_Venue5"))]
STRENGTH = [f for f in FEATURES if "Attack" in f or "Defence" in f]
H2H = [f for f in FEATURES if f.startswith("H2H")]
assert sorted(ELO + FORM + STRENGTH + H2H) == sorted(FEATURES)

SETS = {
    "Elo only": ELO,
    "Form only (no Elo)": FORM,
    "Elo + form": ELO + FORM,
    "All 30 features": FEATURES,
    "All except Elo": FORM + STRENGTH + H2H,
    "Elo + form + strength (= all except H2H)": ELO + FORM + STRENGTH,
}


def fit_poisson(cols, train, val):
    """Tune alpha on validation goal deviance; return win/draw/loss probabilities."""
    best = None
    for alpha in ALPHAS:
        home = goal_model(alpha).fit(train[cols], train["FTHG"])
        away = goal_model(alpha).fit(train[cols], train["FTAG"])
        lam_h, lam_a = home.predict(val[cols]), away.predict(val[cols])
        dev = (mean_poisson_deviance(val["FTHG"], lam_h)
               + mean_poisson_deviance(val["FTAG"], lam_a))
        if best is None or dev < best[0]:
            best = (dev, alpha, lam_h, lam_a)
    dev, alpha, lam_h, lam_a = best
    hda = derive_markets(scoreline_matrices(lam_h, lam_a))[0]
    return hda, alpha, dev


def main() -> None:
    parts = load_splits()
    train, val = parts["train"], parts["val"]
    y = val["FTR"].map(LABELS).to_numpy()

    base = train["FTR"].map(LABELS).value_counts(normalize=True).sort_index().to_numpy()
    probs = {"Baseline (class frequencies)": np.tile(base, (len(val), 1))}
    meta = {"Baseline (class frequencies)": (0, np.nan, np.nan)}
    for name, cols in SETS.items():
        hda, alpha, dev = fit_poisson(cols, train, val)
        probs[name], meta[name] = hda, (len(cols), alpha, dev)

    loss = {n: per_match_loss(y, p) for n, p in probs.items()}
    rows = []
    for name, p in probs.items():
        scores = evaluate(y, p)
        diff = loss[name] - loss["All 30 features"]
        mean, lo, hi = bootstrap_ci(diff)
        rows.append({"feature set": name, "n features": meta[name][0],
                     "alpha": meta[name][1], "goal deviance": meta[name][2],
                     "accuracy": scores["accuracy"], "log_loss": scores["log_loss"],
                     "brier": scores["brier"], "vs all 30": mean, "ci_low": lo, "ci_high": hi})
    table = pd.DataFrame(rows).round(4).sort_values("log_loss")
    table.to_csv(ROOT / "reports" / "ablation_validation.csv", index=False)

    print("VALIDATION ablation, Poisson model (lower is better)")
    print("'vs all 30' = mean log-loss difference with 95% bootstrap interval "
          "(positive = worse than all 30)\n")
    for r in table.itertuples(index=False):
        print(f"{r[0]:30} n={r[1]:2}  log_loss {r[5]:.4f}  brier {r[6]:.4f}  "
              f"acc {r[4]:.3f}  vs all 30 {r[7]:+.4f} [{r[8]:+.4f}, {r[9]:+.4f}]")


if __name__ == "__main__":
    main()