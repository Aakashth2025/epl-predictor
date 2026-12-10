"""SHAP explanations for the final Poisson and XGBoost models."""
import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from features import PROCESSED
from split import FEATURES, load_splits

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = PROCESSED.parents[1]
REPORTS, MODELS = ROOT / "reports", ROOT / "models"


def save_bar(importance: pd.Series, title: str, path) -> None:
    top = importance.sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top.index, top.values)
    ax.set_title(title)
    ax.set_xlabel("mean |SHAP value|")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def explain_poisson(pipe, X_fit, X_test, label):
    """Linear SHAP on the standardised features; units are log expected goals."""
    prep, reg = pipe[:-1], pipe[-1]
    z_fit = pd.DataFrame(prep.transform(X_fit), columns=FEATURES)
    z_test = pd.DataFrame(prep.transform(X_test), columns=FEATURES)
    masker = shap.maskers.Independent(z_fit, max_samples=len(z_fit))  # use every row
    explainer = shap.LinearExplainer(reg, masker)
    values = explainer.shap_values(z_test)

    # Check: base value + SHAP values must rebuild the model's own prediction
    rebuilt = np.exp(values.sum(axis=1) + explainer.expected_value)
    assert np.allclose(rebuilt, reg.predict(z_test.to_numpy()), rtol=1e-5), "SHAP does not add up"

    plt.figure()
    shap.summary_plot(values, z_test, max_display=15, show=False)
    plt.title(f"Poisson model, {label} goals")
    plt.tight_layout()
    plt.savefig(REPORTS / f"shap_poisson_{label}_beeswarm.png", dpi=150)
    plt.close()
    return values, explainer.expected_value


def main() -> None:
    parts = load_splits()
    X_fit = pd.concat([parts["train"], parts["val"]])[FEATURES]
    test = parts["test"]
    X_test = test[FEATURES]

    importance = {}

    poisson = joblib.load(MODELS / "final_poisson.joblib")
    for side in ["home", "away"]:
        values, base = explain_poisson(poisson[side], X_fit, X_test, side)
        importance[f"Poisson {side}"] = pd.Series(np.abs(values).mean(axis=0), index=FEATURES)
        if side == "home":
            print("Example: first test match, Poisson home goals")
            print(f"{test.iloc[0]['HomeTeam']} v {test.iloc[0]['AwayTeam']}: "
                  f"average expected home goals {np.exp(base):.2f}")
            top = pd.Series(values[0], index=FEATURES).sort_values(key=abs, ascending=False)[:5]
            for name, v in top.items():
                print(f"  {name:18} x{np.exp(v):.2f}")
            print()

    xgb = XGBClassifier()
    xgb.load_model(MODELS / "final_xgboost.json")
    sv = np.abs(shap.TreeExplainer(xgb)(X_test).values)  # (matches, features, classes)
    importance["XGBoost"] = pd.Series(sv.mean(axis=(0, 2)), index=FEATURES)

    table = pd.DataFrame(importance).round(4)
    table.sort_values("Poisson home", ascending=False).to_csv(REPORTS / "shap_importance.csv")
    for name, series in importance.items():
        save_bar(series, f"{name}: mean |SHAP|", REPORTS / f"shap_{name.lower().replace(' ', '_')}_bar.png")
        print(f"Top 10 features, {name}:")
        print(series.sort_values(ascending=False).head(10).round(3).to_string(), "\n")


if __name__ == "__main__":
    main()