"""
explain.py
==========
The gradient boosting model is more accurate than the logistic regression
baseline (see src/train_gbm.py) but far harder to read. It is built from
hundreds of small decision trees combined together, and there is no single
coefficient table that summarizes what it learned. SHAP (SHapley Additive
exPlanations) solves this by borrowing an idea from cooperative game theory:
treat each input feature as a "player" contributing to the final prediction,
and fairly split credit or blame for that prediction among all the
features, in a way that is mathematically guaranteed to add up exactly to
the difference between this specific prediction and the model's average
prediction across all customers.

This module produces two kinds of explanation:

  Global explanation: across the entire test set, which features matter
  most to the model overall, and in which direction. This answers "what
  does this model generally pay attention to."

  Local explanation: for one specific customer, exactly which of their
  individual feature values pushed their predicted risk up, and which
  pushed it down, and by how much. This answers "why did THIS person get
  THIS score," which is the question a customer service representative, a
  regulator, or the customer themselves is actually asking when a credit
  decision gets challenged. In the United States, the Fair Credit Reporting
  Act and Regulation B both require lenders to be able to give applicants
  specific, individual reasons for an adverse credit decision, not just
  "the algorithm said so." Local SHAP explanations are exactly the kind of
  artifact a bank would generate to satisfy that requirement.

Run:
    python src/explain.py
"""
import os
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "docs", "figures")

FEATURE_PLAIN_LANGUAGE = {
    "LIMIT_BAL": "overall credit limit",
    "PAY_1": "how late the most recent payment was",
    "PAY_2": "how late the payment was 2 months ago",
    "PAY_3": "how late the payment was 3 months ago",
    "PAY_4": "how late the payment was 4 months ago",
    "PAY_5": "how late the payment was 5 months ago",
    "PAY_6": "how late the payment was 6 months ago",
    "MONTHS_DELINQUENT": "number of months late out of the last 6",
    "MAX_DELINQUENCY": "worst single late-payment severity in the last 6 months",
    "RECENT_DELINQUENCY": "how late the most recent payment was",
    "DELINQUENCY_TREND": "whether late payments have been getting worse recently",
    "UTIL_AVG": "average credit utilization over the last 6 months",
    "UTIL_TREND": "whether credit utilization has been rising recently",
    "PAY_RATIO_AVG": "average fraction of each bill actually paid off",
    "BILL_TREND": "whether the customer's balance has been growing",
}


def get_shap_explainer_and_values(model, X):
    """Uses SHAP's TreeExplainer, an exact and fast algorithm specifically
    designed for tree-based models like XGBoost (as opposed to the slower,
    model-agnostic KernelExplainer needed for arbitrary model types)."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)
    return explainer, shap_values


def plot_global_summary(shap_values, X, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig = plt.figure(figsize=(9, 7))
    shap.summary_plot(shap_values, X, show=False, max_display=15)
    plt.title("Global Feature Importance (SHAP values, gradient boosting model)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close(fig)


def explain_one_customer(explainer, X_row: pd.DataFrame, top_n=5) -> pd.DataFrame:
    """Returns the top contributing factors for a single customer's
    prediction, in plain language, sorted by magnitude of impact on their
    predicted risk (positive = pushed risk up, negative = pushed risk down)."""
    sv = explainer(X_row)
    contributions = pd.DataFrame({
        "feature": X_row.columns,
        "value": X_row.iloc[0].values,
        "shap_contribution": sv.values[0],
    })
    contributions["plain_language"] = contributions["feature"].map(
        lambda f: FEATURE_PLAIN_LANGUAGE.get(f, f))
    contributions["direction"] = np.where(
        contributions["shap_contribution"] > 0, "increased risk", "decreased risk")
    contributions = contributions.reindex(
        contributions["shap_contribution"].abs().sort_values(ascending=False).index
    )
    return contributions.head(top_n)


def describe_customer_in_plain_language(contributions: pd.DataFrame, base_rate: float, final_proba: float) -> str:
    lines = [f"Starting from the average customer's default risk of about {base_rate:.1%}, "
             f"this customer's individual factors moved their predicted risk to {final_proba:.1%}. "
             f"The most influential factors were:"]
    for _, row in contributions.iterrows():
        lines.append(f"  - {row['plain_language']} (value: {row['value']:.1f}), "
                      f"which {row['direction']} by about {abs(row['shap_contribution']):.3f} "
                      f"(in log-odds terms)")
    return "\n".join(lines)


if __name__ == "__main__":
    X_test = pd.read_csv(os.path.join(PROCESSED_DIR, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(PROCESSED_DIR, "y_test.csv")).squeeze()
    gbm = joblib.load(os.path.join(MODELS_DIR, "gradient_boosting.joblib"))

    print("Computing SHAP values for the test set (this uses the uncalibrated "
          "gradient boosting model directly, since SHAP's TreeExplainer requires "
          "direct access to the tree structure, which the calibration wrapper "
          "does not expose; the calibrated model's PROBABILITY is still used for "
          "all actual risk decisions elsewhere in this project)...")
    explainer, shap_values = get_shap_explainer_and_values(gbm, X_test)

    out_path = os.path.join(FIGURES_DIR, "shap_global_summary.png")
    plot_global_summary(shap_values, X_test, out_path)
    print(f"Saved global SHAP summary plot to {out_path}")

    mean_abs_shap = pd.Series(
        np.abs(shap_values.values).mean(axis=0), index=X_test.columns
    ).sort_values(ascending=False)
    print("\nTop 10 features by mean absolute SHAP value (global importance):")
    print(mean_abs_shap.head(10).to_string())

    print("\n--- Example local explanation for one specific test-set customer ---")
    base_rate = y_test.mean()
    example_idx = shap_values.values.sum(axis=1).argmax()  # pick the highest-risk example for a clear illustration
    X_example = X_test.iloc[[example_idx]]
    proba_example = gbm.predict_proba(X_example)[0, 1]
    contributions = explain_one_customer(explainer, X_example, top_n=5)
    print(describe_customer_in_plain_language(contributions, base_rate, proba_example))
