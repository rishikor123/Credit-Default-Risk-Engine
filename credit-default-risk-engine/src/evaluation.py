"""
evaluation.py
=============
Produces the precision-recall analysis, ROC curve, and confusion matrix that
justify a specific operating threshold, i.e., the specific predicted
probability above which the bank actually treats an applicant as high risk
and takes some action (decline, require a co-signer, charge a higher rate).

Why precision-recall instead of just accuracy: with only 22 percent of
customers defaulting, a model that predicts "no default" for every single
customer scores 78 percent accuracy while catching zero actual defaulters,
which is useless. Precision and recall describe the two ways a model can go
wrong in a much more informative way:

  Recall (also called sensitivity): of all the customers who actually
  defaulted, what fraction did the model correctly flag as high risk. A
  bank cares about this because every default the model misses is a real
  financial loss that could have been avoided.

  Precision: of all the customers the model flagged as high risk, what
  fraction actually went on to default. A bank cares about this because
  every good customer wrongly flagged as high risk is a customer who might
  be declined, charged a worse rate, or subjected to unnecessary friction,
  which costs the bank real revenue and damages the customer relationship.

These two goals are in direct tension. Flagging more people as high risk
catches more real defaulters (higher recall) but also wrongly flags more
good customers (lower precision). Where a bank sets its threshold is a
business decision about which of those two costs it is more worried about,
not a purely statistical one, which is why this module presents the full
tradeoff curve rather than picking a single "correct" threshold on its own.

Run:
    python src/evaluation.py
"""
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (precision_recall_curve, roc_curve, roc_auc_score,
                              average_precision_score, confusion_matrix, classification_report)

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "docs", "figures")


def load_test_data():
    X_test = pd.read_csv(os.path.join(PROCESSED_DIR, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(PROCESSED_DIR, "y_test.csv")).squeeze()
    return X_test, y_test


def evaluate_model(model, X_test, y_test, model_name):
    proba = model.predict_proba(X_test)[:, 1]
    roc_auc = roc_auc_score(y_test, proba)
    pr_auc = average_precision_score(y_test, proba)
    print(f"\n{model_name}")
    print(f"  ROC-AUC: {roc_auc:.4f}   PR-AUC: {pr_auc:.4f}   "
          f"(a naive 'always predict majority class' model scores 0.500 ROC-AUC and "
          f"{y_test.mean():.3f} PR-AUC as reference points)")
    return proba, roc_auc, pr_auc


def find_threshold_for_target_recall(y_test, proba, target_recall=0.70):
    """A common business framing: 'we want to catch at least 70 percent of
    actual defaulters, what threshold does that require, and what precision
    do we give up to get there.'"""
    precision, recall, thresholds = precision_recall_curve(y_test, proba)
    # precision_recall_curve returns arrays one longer than thresholds; align them
    idx = np.argmin(np.abs(recall[:-1] - target_recall))
    return thresholds[idx], precision[idx], recall[idx]


def confusion_at_threshold(y_test, proba, threshold):
    pred = (proba >= threshold).astype(int)
    cm = confusion_matrix(y_test, pred)
    tn, fp, fn, tp = cm.ravel()
    return dict(threshold=threshold, true_negative=tn, false_positive=fp,
                false_negative=fn, true_positive=tp,
                precision=tp / (tp + fp) if (tp + fp) > 0 else 0,
                recall=tp / (tp + fn) if (tp + fn) > 0 else 0)


def plot_curves(y_test, proba_dict):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for name, proba in proba_dict.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, proba):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", label="Random guessing")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].set_title("ROC Curve")
    axes[0].legend()

    for name, proba in proba_dict.items():
        precision, recall, _ = precision_recall_curve(y_test, proba)
        axes[1].plot(recall, precision, label=f"{name} (AP={average_precision_score(y_test, proba):.3f})")
    axes[1].axhline(y_test.mean(), color="k", linestyle="--", label="Random guessing (base rate)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "roc_and_pr_curves.png"), dpi=120)
    plt.close(fig)
    print(f"\nSaved ROC and precision-recall curves to {FIGURES_DIR}/roc_and_pr_curves.png")


if __name__ == "__main__":
    X_test, y_test = load_test_data()

    logreg = joblib.load(os.path.join(MODELS_DIR, "logistic_regression.joblib"))
    gbm = joblib.load(os.path.join(MODELS_DIR, "gradient_boosting.joblib"))
    calibrated = joblib.load(os.path.join(MODELS_DIR, "calibrated_gbm.joblib"))

    proba_logreg, _, _ = evaluate_model(logreg, X_test, y_test, "Logistic Regression (baseline)")
    proba_gbm, _, _ = evaluate_model(gbm, X_test, y_test, "Gradient Boosting (uncalibrated)")
    proba_cal, _, _ = evaluate_model(calibrated, X_test, y_test, "Gradient Boosting (calibrated, final model)")

    plot_curves(y_test, {
        "Logistic Regression": proba_logreg,
        "Gradient Boosting": proba_gbm,
        "Calibrated Gradient Boosting": proba_cal,
    })

    print("\n--- Threshold analysis on the final calibrated model ---")
    threshold, precision, recall = find_threshold_for_target_recall(y_test, proba_cal, target_recall=0.70)
    print(f"To catch approximately 70% of actual defaulters, use threshold {threshold:.3f} "
          f"(achieves recall={recall:.3f}, precision={precision:.3f})")

    for target in [0.5, 0.6, 0.7, 0.8]:
        t, p, r = find_threshold_for_target_recall(y_test, proba_cal, target_recall=target)
        cm = confusion_at_threshold(y_test, proba_cal, t)
        print(f"\nTarget recall {target:.0%}: threshold={t:.3f}, actual recall={r:.3f}, precision={p:.3f}")
        print(f"  Of {len(y_test)} test customers: {cm['true_positive']} correctly flagged defaulters, "
              f"{cm['false_negative']} missed defaulters, {cm['false_positive']} good customers wrongly flagged, "
              f"{cm['true_negative']} correctly cleared")
