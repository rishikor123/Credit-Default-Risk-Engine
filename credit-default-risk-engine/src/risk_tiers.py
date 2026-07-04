"""
risk_tiers.py
=============
A raw predicted probability like 0.14 or 0.31 is precise but not how most
lending decisions actually get made day to day. In practice, banks group
customers into a small number of named risk tiers (commonly something like
Prime, Near Prime, Subprime, and High Risk) and attach a specific business
policy to each tier: Prime customers get the best interest rate and
automatic approval, High Risk customers get declined or require manual
underwriter review, and so on. This module converts the calibrated model's
continuous probability output into five such tiers.

The tiers are built using quantile cutoffs on the PREDICTED probability
(each tier contains roughly the same number of customers), then validated
against the ACTUAL observed default rate within each tier on the held out
test set. This validation step matters enormously: if a model is any good,
the actual default rate should increase steadily and monotonically from the
lowest tier to the highest tier, with no reversals. A reversal (for
example, the "High Risk" tier having a lower real default rate than the
"Subprime" tier next to it) would be a serious red flag that the model's
probability ordering is not trustworthy enough to base a tiering policy on,
and this module explicitly checks for and reports that condition rather
than assuming it away.

Run:
    python src/risk_tiers.py
"""
import os
import joblib
import numpy as np
import pandas as pd

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

TIER_LABELS = ["Prime", "Near Prime", "Subprime", "High Risk", "Very High Risk"]

TIER_POLICY = {
    "Prime": "Automatic approval, best available interest rate.",
    "Near Prime": "Automatic approval, standard interest rate.",
    "Subprime": "Approval with a risk-adjusted (higher) interest rate.",
    "High Risk": "Manual underwriter review required before approval.",
    "Very High Risk": "Decline, or require collateral / a co-signer.",
}


def assign_tiers(proba: np.ndarray, n_tiers: int = 5) -> pd.Series:
    """Quantile-based tiers: cutoffs are drawn from the distribution of
    predicted probabilities themselves, so each tier holds roughly an equal
    number of customers regardless of the overall base default rate."""
    labels = TIER_LABELS[:n_tiers]
    return pd.qcut(proba, q=n_tiers, labels=labels)


def validate_tiers(y_test: pd.Series, tiers: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"y": y_test.values, "tier": tiers})
    summary = df.groupby("tier", observed=True).agg(
        count=("y", "size"),
        actual_default_rate=("y", "mean"),
    ).reindex(TIER_LABELS).dropna()
    summary["policy"] = [TIER_POLICY[t] for t in summary.index]

    rates = summary["actual_default_rate"].values
    is_monotonic = all(rates[i] <= rates[i + 1] for i in range(len(rates) - 1))
    summary.attrs["is_monotonic"] = is_monotonic
    return summary


if __name__ == "__main__":
    X_test = pd.read_csv(os.path.join(PROCESSED_DIR, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(PROCESSED_DIR, "y_test.csv")).squeeze()
    model = joblib.load(os.path.join(MODELS_DIR, "calibrated_gbm.joblib"))

    proba = model.predict_proba(X_test)[:, 1]
    tiers = assign_tiers(proba)
    summary = validate_tiers(y_test, tiers)

    pd.set_option("display.width", 120)
    print("Risk tier validation (actual default rate should rise monotonically top to bottom):\n")
    print(summary.to_string())
    print(f"\nMonotonic ordering confirmed: {summary.attrs['is_monotonic']}")
    print(f"\nOverall test-set default rate for reference: {y_test.mean():.2%}")
