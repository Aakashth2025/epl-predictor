"""Logistic Regression, tuned on the validation seasons."""
import joblib
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import PROCESSED
from split import FEATURES, LABELS, evaluate, load_splits

MODELS = PROCESSED.parents[1] / "models"


def main() -> None:
    parts = load_splits()
    X_train, X_val = parts["train"][FEATURES], parts["val"][FEATURES]
    y_train = parts["train"]["FTR"].map(LABELS)
    y_val = parts["val"]["FTR"].map(LABELS)

    best = None
    for C in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=C, max_iter=5000),
        )
        model.fit(X_train, y_train)
        scores = evaluate(y_val, model.predict_proba(X_val))
        print(f"C={C:<6}", {k: round(v, 4) for k, v in scores.items()})
        if best is None or scores["log_loss"] < best[0]:
            best = (scores["log_loss"], C, model)

    _, C, model = best
    preds = model.predict(X_val)
    print(f"\nbest C: {C}\n")
    print(classification_report(y_val, preds, labels=[0, 1, 2],
                                target_names=["H", "D", "A"], zero_division=0))
    print("confusion matrix (rows = actual, cols = predicted; H, D, A)")
    print(confusion_matrix(y_val, preds, labels=[0, 1, 2]))

    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, MODELS / "logreg.joblib")


if __name__ == "__main__":
    main()