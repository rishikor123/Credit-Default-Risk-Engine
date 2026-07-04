"""
train_gbm.py
============
Trains the gradient boosting model (XGBoost), the more powerful of the two
models in this project. Where logistic regression can only draw a single
straight-line-style decision boundary through the data (in the mathematical
sense of a linear combination of features), gradient boosting builds
hundreds of small decision trees in sequence, where each new tree is trained
specifically to correct the mistakes of the trees built before it. This lets
it capture non-linear patterns and interactions between features, for
example "high utilization is only risky in combination with a recent late
payment, not on its own," which a linear model cannot represent without
someone manually engineering that interaction as a feature first.

The tradeoff is transparency: you cannot read off a gradient boosting
model's logic the way you can read a logistic regression coefficient table.
This is why src/explain.py adds SHAP explanations on top of this model, to
recover that transparency after the fact rather than giving it up entirely.

Imbalance treatment: XGBoost's native scale_pos_weight parameter, which is
mathematically equivalent to the class weighting approach used for the
logistic regression baseline, applied natively during tree construction.

Run:
    python src/train_gbm.py
"""
import os
import joblib
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
RANDOM_STATE = 42


def train():
    X_train = pd.read_csv(os.path.join(PROCESSED_DIR, "X_train.csv"))
    X_test = pd.read_csv(os.path.join(PROCESSED_DIR, "X_test.csv"))
    y_train = pd.read_csv(os.path.join(PROCESSED_DIR, "y_train.csv")).squeeze()
    y_test = pd.read_csv(os.path.join(PROCESSED_DIR, "y_test.csv")).squeeze()

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    print(f"Gradient Boosting (XGBoost, scale_pos_weight={scale_pos_weight:.2f}):")
    print(f"  ROC-AUC: {roc_auc_score(y_test, proba):.4f}")
    print(f"  PR-AUC (average precision): {average_precision_score(y_test, proba):.4f}")

    importances = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    print("\nTop 10 features by gradient boosting importance:")
    print(importances.head(10).to_string())

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(MODELS_DIR, "gradient_boosting.joblib"))
    print(f"\nSaved model to {MODELS_DIR}/gradient_boosting.joblib")
    return model


if __name__ == "__main__":
    train()
