"""
train_baseline.py
==================
Trains the final logistic regression baseline model. Logistic regression is
the traditional starting point in credit risk modeling for a specific
reason beyond simplicity: its coefficients are directly interpretable. Each
coefficient tells you, holding every other feature fixed, how much a one
standard deviation change in that feature shifts the log odds of default.
Regulators are historically far more comfortable approving a credit model
they can read like an equation than a black box, which is exactly why this
project builds both a transparent baseline and a more powerful but harder
to interpret gradient boosting model, then uses SHAP (see src/explain.py)
to make the gradient boosting model interpretable too.

Imbalance treatment: class weighting (see src/imbalance.py for the
comparison across four techniques that justifies this choice).

Run:
    python src/train_baseline.py
"""
import os
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
RANDOM_STATE = 42


def train():
    X_train = pd.read_csv(os.path.join(PROCESSED_DIR, "X_train.csv"))
    X_test = pd.read_csv(os.path.join(PROCESSED_DIR, "X_test.csv"))
    y_train = pd.read_csv(os.path.join(PROCESSED_DIR, "y_train.csv")).squeeze()
    y_test = pd.read_csv(os.path.join(PROCESSED_DIR, "y_test.csv")).squeeze()

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000, class_weight="balanced", random_state=RANDOM_STATE),
    )
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    print(f"Logistic Regression baseline (class-weighted):")
    print(f"  ROC-AUC: {roc_auc_score(y_test, proba):.4f}")
    print(f"  PR-AUC (average precision): {average_precision_score(y_test, proba):.4f}")

    coefs = pd.Series(
        model.named_steps["logisticregression"].coef_[0], index=X_train.columns
    ).sort_values(key=abs, ascending=False)
    print("\nTop 10 features by absolute standardized coefficient (log-odds impact):")
    print(coefs.head(10).to_string())

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(MODELS_DIR, "logistic_regression.joblib"))
    print(f"\nSaved model to {MODELS_DIR}/logistic_regression.joblib")
    return model


if __name__ == "__main__":
    train()
