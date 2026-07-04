"""
calibration.py
===============
A model can be very good at RANKING customers from most to least risky
while still being badly wrong about the actual PROBABILITY it reports. For
example, a model might assign a predicted default probability of 90 percent
to a group of customers, but if only 60 percent of that group actually
defaults in reality, that model is poorly calibrated even though it might
still rank customers correctly relative to one another. This matters
enormously in credit risk because the predicted probability itself is often
used directly in downstream financial calculations, for example to compute
expected loss (probability of default multiplied by the loan amount and the
expected loss given default), to set risk-based pricing, or to determine
how much capital a bank must hold in reserve. A model that ranks well but
reports the wrong probabilities will produce wrong dollar figures even
though its risk ordering looks fine on paper.

This module fits two standard calibration techniques on top of the trained
gradient boosting model:

  Platt scaling (method="sigmoid"): fits a simple logistic curve that maps
  the model's raw scores onto calibrated probabilities. Works well when the
  miscalibration follows a smooth, roughly S-shaped pattern and the dataset
  is not huge.

  Isotonic regression (method="isotonic"): fits a more flexible,
  non-parametric step function. Can correct more complex miscalibration
  patterns but needs more data to do so reliably and can overfit on small
  datasets.

Both are evaluated with reliability diagrams (does a predicted probability
of X percent actually correspond to X percent of that group defaulting) and
the Brier score (the mean squared error between predicted probabilities and
actual outcomes, where lower is better), then the better of the two is
saved as the final production model.

Run:
    python src/calibration.py
"""
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score, average_precision_score
from xgboost import XGBClassifier

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "docs", "figures")
RANDOM_STATE = 42


def build_base_estimator(y_train):
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    return XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr", random_state=RANDOM_STATE, n_jobs=-1,
    )


def calibrate_and_compare():
    X_train = pd.read_csv(os.path.join(PROCESSED_DIR, "X_train.csv"))
    X_test = pd.read_csv(os.path.join(PROCESSED_DIR, "X_test.csv"))
    y_train = pd.read_csv(os.path.join(PROCESSED_DIR, "y_train.csv")).squeeze()
    y_test = pd.read_csv(os.path.join(PROCESSED_DIR, "y_test.csv")).squeeze()

    uncalibrated = joblib.load(os.path.join(MODELS_DIR, "gradient_boosting.joblib"))
    proba_uncal = uncalibrated.predict_proba(X_test)[:, 1]
    brier_uncal = brier_score_loss(y_test, proba_uncal)

    results = [dict(method="Uncalibrated", brier_score=brier_uncal,
                     roc_auc=roc_auc_score(y_test, proba_uncal),
                     pr_auc=average_precision_score(y_test, proba_uncal))]

    calibrated_models = {}
    for method in ["sigmoid", "isotonic"]:
        base = build_base_estimator(y_train)
        calibrated = CalibratedClassifierCV(base, method=method, cv=5)
        calibrated.fit(X_train, y_train)
        proba_cal = calibrated.predict_proba(X_test)[:, 1]
        results.append(dict(
            method=method, brier_score=brier_score_loss(y_test, proba_cal),
            roc_auc=roc_auc_score(y_test, proba_cal),
            pr_auc=average_precision_score(y_test, proba_cal),
        ))
        calibrated_models[method] = calibrated

    results_df = pd.DataFrame(results)
    print("Calibration comparison (lower Brier score = better calibrated probabilities):")
    print(results_df.to_string(index=False))

    best_method = results_df.loc[results_df["method"] != "Uncalibrated", "brier_score"].idxmin()
    best_method_name = results_df.loc[best_method, "method"]
    best_model = calibrated_models[best_method_name]
    print(f"\nSelected calibration method: {best_method_name} (lowest Brier score among calibrated options)")

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(best_model, os.path.join(MODELS_DIR, "calibrated_gbm.joblib"))
    print(f"Saved calibrated model to {MODELS_DIR}/calibrated_gbm.joblib")

    _plot_reliability_diagram(y_test, proba_uncal, calibrated_models, best_method_name)
    return best_model, results_df


def _plot_reliability_diagram(y_test, proba_uncal, calibrated_models, best_method_name):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")

    frac_pos, mean_pred = calibration_curve(y_test, proba_uncal, n_bins=10)
    ax.plot(mean_pred, frac_pos, marker="o", label="Uncalibrated gradient boosting")

    X_test = pd.read_csv(os.path.join(PROCESSED_DIR, "X_test.csv"))
    for method, model in calibrated_models.items():
        proba = model.predict_proba(X_test)[:, 1]
        frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=10)
        style = "s-" if method == best_method_name else "^:"
        ax.plot(mean_pred, frac_pos, style, label=f"Calibrated ({method})")

    ax.set_xlabel("Mean predicted probability within bin")
    ax.set_ylabel("Actual fraction of defaults within bin")
    ax.set_title("Reliability Diagram: Predicted vs. Actual Default Rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "reliability_diagram.png"), dpi=120)
    plt.close(fig)
    print(f"Saved reliability diagram to {FIGURES_DIR}/reliability_diagram.png")


if __name__ == "__main__":
    calibrate_and_compare()
