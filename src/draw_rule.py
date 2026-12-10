"""Optional draw label (display only): threshold tuned on validation, applied once to test."""
import json

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from features import PROCESSED
from poisson_model import derive_markets, scoreline_matrices
from split import FEATURES, LABELS, load_splits

ROOT = PROCESSED.parents[1]


def poisson_hda(models, X) -> np.ndarray:
    lam_h, lam_a = models["home"].predict(X), models["away"].predict(X)
    return derive_markets(scoreline_matrices(lam_h, lam_a))[0]


def label_with_draws(hda: np.ndarray, t: float) -> np.ndarray:
    """Top pick, except 'draw' when Home and Away are within t of each other."""
    pred = hda.argmax(axis=1)
    pred[np.abs(hda[:, 0] - hda[:, 2]) < t] = 1
    return pred


def main() -> None:
    parts = load_splits()
    lines = []

    def out(text=""):
        print(text)
        lines.append(text)

    # 1. Choose t on the validation seasons (models fitted on train only)
    val = parts["val"]
    y_val = val["FTR"].map(LABELS).to_numpy()
    hda_val = poisson_hda(joblib.load(ROOT / "models" / "poisson.joblib"), val[FEATURES])

    out("VALIDATION: choosing t by macro F1 (equal weight to H, D and A)")
    out(f"{'t':>5} {'draws':>6} {'accuracy':>9} {'macro F1':>9} {'draw prec':>10} {'draw rec':>9}")
    best = None
    for t in np.arange(0.0, 0.301, 0.01):
        pred = label_with_draws(hda_val, t)
        n = int((pred == 1).sum())
        hit = int(((pred == 1) & (y_val == 1)).sum())
        macro = f1_score(y_val, pred, average="macro", zero_division=0)
        out(f"{t:5.2f} {n:6d} {accuracy_score(y_val, pred):9.3f} {macro:9.3f} "
            f"{hit / n if n else float('nan'):10.3f} {hit / (y_val == 1).sum():9.3f}")
        if best is None or macro > best[0] + 1e-9:
            best = (macro, round(float(t), 2))
    t_best = best[1]
    out(f"\nchosen t = {t_best} (validation macro F1 {best[0]:.3f})")

    # 2. Apply the chosen rule ONCE to the test season, using the final models
    test = parts["test"]
    y_test = test["FTR"].map(LABELS).to_numpy()
    hda_test = poisson_hda(joblib.load(ROOT / "models" / "final_poisson.joblib"), test[FEATURES])
    plain, ruled = hda_test.argmax(axis=1), label_with_draws(hda_test, t_best)

    out("\nTEST SEASON, same probabilities, two labelling rules")
    for name, pred in [("plain top pick", plain), (f"draw rule t={t_best}", ruled)]:
        out(f"{name:18} accuracy {accuracy_score(y_test, pred):.3f}  "
            f"macro F1 {f1_score(y_test, pred, average='macro', zero_division=0):.3f}  "
            f"draws predicted {int((pred == 1).sum())}")
    out("\n" + classification_report(y_test, ruled, labels=[0, 1, 2],
                                     target_names=["H", "D", "A"], zero_division=0))
    out("confusion matrix with draw rule (rows = actual, cols = predicted; H, D, A)")
    out(str(confusion_matrix(y_test, ruled, labels=[0, 1, 2])))

    (ROOT / "reports" / "draw_rule.txt").write_text("\n".join(lines))
    (ROOT / "models" / "draw_rule.json").write_text(json.dumps({"t": t_best}))


if __name__ == "__main__":
    main()