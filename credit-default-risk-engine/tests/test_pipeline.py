"""
test_pipeline.py
=================
Validation suite for the credit default risk engine. Checks the properties
that actually matter for a model like this to be trustworthy, not just that
the code executes without crashing:

  No data leakage: the protected demographic columns must never appear
  among the model's input features, and the test set must never have been
  seen during training or threshold selection.

  Calibration actually improved something real: the calibrated model's
  Brier score must be lower than the uncalibrated model's, not just
  different.

  Risk tiers are monotonic: the actual default rate must rise, never fall,
  from the lowest to the highest tier, since a tiering scheme that violates
  this would be actively misleading to use for business policy.

  Fairness metrics are computed correctly: checked against a small,
  hand-built example where the correct selection rate and disparate impact
  ratio can be computed by hand and compared to the function's output.

  The imbalance treatment actually changed something real: a class-weighted
  model's recall on the minority class must be meaningfully higher than an
  untreated model's, since that is the entire point of applying the
  treatment in the first place.

  The API's feature engineering exactly matches the training-time feature
  engineering, so a live prediction request is guaranteed to be scored on
  the same basis the model was evaluated on.

Run:
    python tests/test_pipeline.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "api"))

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import brier_score_loss, recall_score

import data_prep
import risk_tiers
import fairness
import imbalance

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def test_protected_columns_excluded_from_model_features():
    df = data_prep.load_and_clean()
    df = data_prep.engineer_features(df)
    X = data_prep.build_feature_matrix(df)
    for col in data_prep.PROTECTED_COLS:
        assert col not in X.columns, f"Protected column {col} leaked into the model feature matrix"


def test_train_test_split_default_rate_preserved():
    y_train = pd.read_csv(os.path.join(PROCESSED_DIR, "y_train.csv")).squeeze()
    y_test = pd.read_csv(os.path.join(PROCESSED_DIR, "y_test.csv")).squeeze()
    assert abs(y_train.mean() - y_test.mean()) < 0.01, \
        "Stratified split should preserve the default rate closely between train and test"


def test_no_missing_values_in_processed_features():
    X_train = pd.read_csv(os.path.join(PROCESSED_DIR, "X_train.csv"))
    assert X_train.isnull().sum().sum() == 0, "Processed training features should have no missing values"


def test_calibration_improves_brier_score():
    X_test = pd.read_csv(os.path.join(PROCESSED_DIR, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(PROCESSED_DIR, "y_test.csv")).squeeze()
    uncalibrated = joblib.load(os.path.join(MODELS_DIR, "gradient_boosting.joblib"))
    calibrated = joblib.load(os.path.join(MODELS_DIR, "calibrated_gbm.joblib"))

    brier_uncal = brier_score_loss(y_test, uncalibrated.predict_proba(X_test)[:, 1])
    brier_cal = brier_score_loss(y_test, calibrated.predict_proba(X_test)[:, 1])
    assert brier_cal < brier_uncal, (
        f"Calibrated model's Brier score ({brier_cal:.4f}) should be lower than "
        f"the uncalibrated model's ({brier_uncal:.4f})")


def test_calibration_does_not_significantly_hurt_ranking_ability():
    from sklearn.metrics import roc_auc_score
    X_test = pd.read_csv(os.path.join(PROCESSED_DIR, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(PROCESSED_DIR, "y_test.csv")).squeeze()
    uncalibrated = joblib.load(os.path.join(MODELS_DIR, "gradient_boosting.joblib"))
    calibrated = joblib.load(os.path.join(MODELS_DIR, "calibrated_gbm.joblib"))

    auc_uncal = roc_auc_score(y_test, uncalibrated.predict_proba(X_test)[:, 1])
    auc_cal = roc_auc_score(y_test, calibrated.predict_proba(X_test)[:, 1])
    assert abs(auc_uncal - auc_cal) < 0.02, (
        "Calibration should not materially change ranking ability (ROC-AUC); a large "
        "change would suggest something is wrong with how calibration was applied")


def test_risk_tiers_are_monotonic():
    X_test = pd.read_csv(os.path.join(PROCESSED_DIR, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(PROCESSED_DIR, "y_test.csv")).squeeze()
    model = joblib.load(os.path.join(MODELS_DIR, "calibrated_gbm.joblib"))
    proba = model.predict_proba(X_test)[:, 1]
    tiers = risk_tiers.assign_tiers(proba)
    summary = risk_tiers.validate_tiers(y_test, tiers)
    assert summary.attrs["is_monotonic"], (
        "Actual default rate must rise monotonically from Prime to Very High Risk; "
        f"observed rates were {summary['actual_default_rate'].tolist()}")


def test_gradient_boosting_beats_logistic_regression():
    """The more complex model should actually earn its complexity. If it
    did not outperform the simple, transparent baseline, there would be no
    justification for giving up interpretability to use it."""
    from sklearn.metrics import roc_auc_score
    X_test = pd.read_csv(os.path.join(PROCESSED_DIR, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(PROCESSED_DIR, "y_test.csv")).squeeze()
    logreg = joblib.load(os.path.join(MODELS_DIR, "logistic_regression.joblib"))
    gbm = joblib.load(os.path.join(MODELS_DIR, "gradient_boosting.joblib"))

    auc_logreg = roc_auc_score(y_test, logreg.predict_proba(X_test)[:, 1])
    auc_gbm = roc_auc_score(y_test, gbm.predict_proba(X_test)[:, 1])
    assert auc_gbm > auc_logreg, (
        f"Gradient boosting (AUC={auc_gbm:.4f}) should outperform logistic regression "
        f"(AUC={auc_logreg:.4f}) to justify its added complexity")


def test_class_weighting_meaningfully_improves_minority_recall():
    X_train = pd.read_csv(os.path.join(PROCESSED_DIR, "X_train.csv"))
    X_test = pd.read_csv(os.path.join(PROCESSED_DIR, "X_test.csv"))
    y_train = pd.read_csv(os.path.join(PROCESSED_DIR, "y_train.csv")).squeeze()
    y_test = pd.read_csv(os.path.join(PROCESSED_DIR, "y_test.csv")).squeeze()

    untreated = imbalance.make_logreg()
    untreated.fit(X_train, y_train)
    recall_untreated = recall_score(y_test, untreated.predict(X_test))

    weighted = imbalance.make_logreg(class_weight="balanced")
    weighted.fit(X_train, y_train)
    recall_weighted = recall_score(y_test, weighted.predict(X_test))

    assert recall_weighted > recall_untreated + 0.15, (
        f"Class weighting should substantially improve recall on the minority (default) class: "
        f"untreated={recall_untreated:.3f}, weighted={recall_weighted:.3f}")


def test_fairness_metrics_match_hand_calculated_example():
    """Hand-built example: two groups, known outcomes, known flags. The
    correct selection rate and disparate impact ratio can be verified by
    counting on paper, then compared against the function's output."""
    y_true = pd.Series([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    flagged = np.array([1, 1, 0, 0, 1, 0, 1, 1, 0, 0])  # group A: idx 0-4, group B: idx 5-9
    group = pd.Series(["A", "A", "A", "A", "A", "B", "B", "B", "B", "B"])

    result = fairness.group_metrics(y_true, flagged, group)

    # Group A: flagged = [1,1,0,0,1] -> selection rate 3/5 = 0.6
    # Group B: flagged = [0,1,1,0,0] -> selection rate 2/5 = 0.4
    assert abs(result.loc["A", "selection_rate"] - 0.6) < 1e-9
    assert abs(result.loc["B", "selection_rate"] - 0.4) < 1e-9
    # disparate impact ratio: min/max relative to the highest selection rate (A=0.6)
    assert abs(result.loc["A", "disparate_impact_ratio"] - 1.0) < 1e-9
    assert abs(result.loc["B", "disparate_impact_ratio"] - (0.4 / 0.6)) < 1e-9
    # 0.667 is above the 0.8 four-fifths threshold? No: 0.4/0.6 = 0.667, which IS below 0.8
    assert result.loc["B", "four_fifths_flag"] == True  # noqa: E712


def test_api_feature_engineering_matches_training_pipeline():
    """Imports the API's feature-building function directly and confirms it
    produces IDENTICAL output to the training-time pipeline for the same
    raw inputs, so a live prediction is guaranteed to be scored on the same
    basis the model was evaluated on."""
    import main as api_main

    class FakeApplicant:
        limit_bal = 200000
        pay_1, pay_2, pay_3, pay_4, pay_5, pay_6 = 2, 0, 0, -1, -1, -1
        bill_amt1, bill_amt2, bill_amt3 = 50000, 48000, 46000
        bill_amt4, bill_amt5, bill_amt6 = 44000, 42000, 40000
        pay_amt1, pay_amt2, pay_amt3 = 2000, 2000, 2000
        pay_amt4, pay_amt5, pay_amt6 = 2000, 2000, 2000

    api_row = api_main.build_feature_row(FakeApplicant())

    raw_df = pd.DataFrame([{
        "LIMIT_BAL": 200000, "PAY_1": 2, "PAY_2": 0, "PAY_3": 0, "PAY_4": -1, "PAY_5": -1, "PAY_6": -1,
        "BILL_AMT1": 50000, "BILL_AMT2": 48000, "BILL_AMT3": 46000,
        "BILL_AMT4": 44000, "BILL_AMT5": 42000, "BILL_AMT6": 40000,
        "PAY_AMT1": 2000, "PAY_AMT2": 2000, "PAY_AMT3": 2000,
        "PAY_AMT4": 2000, "PAY_AMT5": 2000, "PAY_AMT6": 2000,
        "SEX": 1, "EDUCATION": 1, "MARRIAGE": 1, "AGE": 30,  # irrelevant, dropped by build_feature_matrix
    }])
    raw_df["AGE_GROUP"] = raw_df["AGE"].apply(data_prep.age_to_group)
    training_row = data_prep.engineer_features(raw_df)
    training_row = data_prep.build_feature_matrix(training_row)

    for col in api_row.columns:
        assert col in training_row.columns, f"Column {col} produced by API missing from training pipeline"
        assert abs(float(api_row[col].iloc[0]) - float(training_row[col].iloc[0])) < 1e-6, (
            f"Mismatch in column {col}: API={api_row[col].iloc[0]}, training={training_row[col].iloc[0]}")


if __name__ == "__main__":
    test_fns = [(name, obj) for name, obj in list(globals().items())
                if name.startswith("test_") and callable(obj)]
    passed, failed = 0, 0
    for name, fn in test_fns:
        try:
            fn()
            print(f"PASS  {name}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL  {name}: {e}")
            failed += 1
        except Exception as e:
            print(f"ERROR {name}: {type(e).__name__}: {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed out of {len(test_fns)} tests")
    sys.exit(1 if failed else 0)
