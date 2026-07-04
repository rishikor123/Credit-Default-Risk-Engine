"""
fairness.py
===========
This is the audit step referenced throughout this project: the model in
src/train_gbm.py and src/calibration.py was never shown SEX, EDUCATION,
MARRIAGE, or AGE (see src/data_prep.py, PROTECTED_COLS). That does not
automatically guarantee its outcomes are fair across those groups, because
other variables the model WAS trained on can be statistically correlated
with group membership. For example, if one demographic group has, on
average, lower credit limits in this dataset for reasons unrelated to their
actual creditworthiness, a model trained on credit limit could end up
reproducing that pattern in its predictions even though it never saw the
demographic label directly. The only way to catch this is to check the
model's actual outputs against the demographic data afterward, which is
exactly what this module does, using data/processed/protected_test.csv,
which was held aside during data_prep.py specifically for this purpose.

Three standard fairness metrics are computed for each demographic group,
all defined relative to a chosen "flagged" outcome (in this project,
being placed in the High Risk or Very High Risk tier, i.e., the outcome
that leads to a worse business result for the customer: manual review,
decline, or a request for collateral):

  Selection rate: what fraction of this group gets flagged. Compared across
  groups using the "four-fifths rule," a widely used regulatory screening
  heuristic (originally from U.S. employment discrimination law, and
  commonly borrowed as a first-pass check in lending fairness analysis
  too) which flags a potential problem if any group's selection rate is
  less than 80 percent of the group with the highest selection rate.

  Equal opportunity difference: among people who ACTUALLY defaulted, is the
  model equally likely to have correctly flagged them regardless of group.
  This is the true positive rate (recall) computed separately per group. A
  large gap means the model is worse at catching real risk for one group
  than another.

  False positive rate: among people who did NOT default, is the model
  equally likely to have wrongly flagged them regardless of group. A large
  gap here means one group's good customers are disproportionately bearing
  the cost of the model's mistakes.

None of these metrics is "the" definition of fairness; they can trade off
against each other, and this module reports all three rather than
collapsing the analysis into a single pass or fail number, because that
tradeoff is a business and legal judgment call, not a purely statistical
one, echoed in a formal impossibility result in the fairness literature
(Kleinberg, Mullainathan, and Raghavan, 2016) showing that, except in
special cases, no single classifier can satisfy all of these fairness
definitions simultaneously unless it predicts perfectly.

Run:
    python src/fairness.py
"""
import os
import joblib
import numpy as np
import pandas as pd

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

FOUR_FIFTHS_THRESHOLD = 0.80


def flagged_outcome(proba: np.ndarray, tier_cutoff_proba: float) -> np.ndarray:
    """Defines the adverse outcome being audited: flagged as High Risk or
    worse, i.e., predicted probability at or above the boundary between
    Subprime and High Risk tiers."""
    return (proba >= tier_cutoff_proba).astype(int)


def group_metrics(y_true: pd.Series, flagged: np.ndarray, group: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"y": y_true.values, "flagged": flagged, "group": group.values})
    rows = []
    for g, sub in df.groupby("group", observed=True):
        n = len(sub)
        selection_rate = sub["flagged"].mean()
        actual_defaulters = sub[sub["y"] == 1]
        actual_non_defaulters = sub[sub["y"] == 0]
        tpr = actual_defaulters["flagged"].mean() if len(actual_defaulters) > 0 else np.nan
        fpr = actual_non_defaulters["flagged"].mean() if len(actual_non_defaulters) > 0 else np.nan
        rows.append(dict(group=g, n=n, selection_rate=selection_rate,
                          true_positive_rate=tpr, false_positive_rate=fpr))
    result = pd.DataFrame(rows).set_index("group")

    max_selection = result["selection_rate"].max()
    result["disparate_impact_ratio"] = result["selection_rate"] / max_selection
    result["four_fifths_flag"] = result["disparate_impact_ratio"] < FOUR_FIFTHS_THRESHOLD
    return result


def run_fairness_audit(tier_cutoff_proba: float) -> dict:
    X_test = pd.read_csv(os.path.join(PROCESSED_DIR, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(PROCESSED_DIR, "y_test.csv")).squeeze()
    protected_test = pd.read_csv(os.path.join(PROCESSED_DIR, "protected_test.csv"))
    model = joblib.load(os.path.join(MODELS_DIR, "calibrated_gbm.joblib"))

    proba = model.predict_proba(X_test)[:, 1]
    flagged = flagged_outcome(proba, tier_cutoff_proba)

    sex_labels = protected_test["SEX"].map({1: "Male", 2: "Female"})
    education_labels = protected_test["EDUCATION"].map(
        {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"})
    marriage_labels = protected_test["MARRIAGE"].map({1: "Married", 2: "Single", 3: "Other"})
    age_group = protected_test["AGE_GROUP"]

    reports = {
        "Sex": group_metrics(y_test, flagged, sex_labels),
        "Education": group_metrics(y_test, flagged, education_labels),
        "Marital status": group_metrics(y_test, flagged, marriage_labels),
        "Age group": group_metrics(y_test, flagged, age_group),
    }
    return reports


def print_report(reports: dict):
    pd.set_option("display.width", 120)
    pd.set_option("display.float_format", lambda x: f"{x:.3f}")
    any_flags = False
    for dimension, table in reports.items():
        print(f"\n=== Fairness audit by {dimension} ===")
        print(table.to_string())
        flagged_groups = table[table["four_fifths_flag"]]
        if len(flagged_groups) > 0:
            any_flags = True
            print(f"  FOUR-FIFTHS RULE FLAG: {list(flagged_groups.index)} have a selection rate below "
                  f"{FOUR_FIFTHS_THRESHOLD:.0%} of the highest-selection-rate group in this dimension. "
                  f"This does not automatically mean the model is unlawfully discriminatory, but it is "
                  f"exactly the kind of pattern that would need a documented, defensible business "
                  f"justification (see docs/MODEL_CARD.md) before this model went into production.")
    if not any_flags:
        print("\nNo four-fifths rule flags across any demographic dimension tested.")


if __name__ == "__main__":
    # Use the Subprime / High Risk tier boundary (roughly the 60th percentile
    # of predicted probability) as the "flagged" cutoff for this audit --
    # see src/risk_tiers.py for how that boundary is derived.
    X_test = pd.read_csv(os.path.join(PROCESSED_DIR, "X_test.csv"))
    model = joblib.load(os.path.join(MODELS_DIR, "calibrated_gbm.joblib"))
    proba = model.predict_proba(X_test)[:, 1]
    tier_cutoff = np.quantile(proba, 0.60)
    print(f"Using probability >= {tier_cutoff:.3f} (High Risk / Very High Risk tier boundary) as the "
          f"'flagged' outcome for this audit.\n")

    reports = run_fairness_audit(tier_cutoff)
    print_report(reports)
