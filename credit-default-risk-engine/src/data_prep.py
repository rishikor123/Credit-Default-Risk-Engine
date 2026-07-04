"""
data_prep.py
============
Cleans the raw UCI credit card dataset, engineers behavioral features from
the six months of repayment history, and performs the single most important
design decision in this project: separating the columns the MODEL is allowed
to see from the demographic columns that are held aside for fairness testing
only.

Run directly to regenerate all processed files:
    python src/data_prep.py

Produces, under data/processed/:
    X_train.csv, X_test.csv          - model features only (no demographics)
    y_train.csv, y_test.csv          - the default label
    protected_train.csv, protected_test.csv
                                      - SEX, EDUCATION, MARRIAGE, AGE_GROUP,
                                        aligned by row index to the train/test
                                        split, used ONLY by fairness.py

Read data/DATA_DICTIONARY.md for a plain-language explanation of every raw
column before reading this file.
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "UCI_Credit_Card.csv")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")

RANDOM_STATE = 42
TEST_SIZE = 0.25

PAY_COLS_RAW = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
PAY_COLS = ["PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]

# Columns the model is allowed to see. Deliberately excludes SEX, EDUCATION,
# MARRIAGE, and AGE -- see data/DATA_DICTIONARY.md and README for why.
PROTECTED_COLS = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]


def age_to_group(age: int) -> str:
    if age < 30:
        return "Under 30"
    elif age < 45:
        return "30 to 44"
    elif age < 60:
        return "45 to 59"
    else:
        return "60 and over"


def load_and_clean(path=RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns={"PAY_0": "PAY_1", "default.payment.next.month": "DEFAULT"})

    # Recode undocumented / clearly-erroneous category codes into "Other"
    # rather than dropping rows, so no real customer records are discarded.
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

    df["AGE_GROUP"] = df["AGE"].apply(age_to_group)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Builds behavioral features from the six months of raw history. These
    are the kind of trend features a real bank underwriting system relies on
    (see README): not just a single month's snapshot, but how the customer's
    behavior has been moving over time."""
    out = df.copy()

    # Utilization: how much of the available credit line is being used each
    # month. A ratio above 1.0 means the statement balance exceeds the credit
    # limit (over-limit), which happens in real data and is itself a risk signal.
    for i in range(1, 7):
        out[f"UTIL_{i}"] = out[f"BILL_AMT{i}"] / out["LIMIT_BAL"].replace(0, np.nan)
    util_cols = [f"UTIL_{i}" for i in range(1, 7)]
    out["UTIL_AVG"] = out[util_cols].mean(axis=1)
    out["UTIL_TREND"] = out["UTIL_1"] - out["UTIL_6"]  # positive = utilization has been rising recently

    # Payment ratio: what fraction of the PRIOR month's bill did the customer
    # actually pay off. Values near 1 indicate the customer pays their
    # balance in full; values near 0 indicate minimum-payment behavior.
    for i in range(1, 6):
        prior_bill = out[f"BILL_AMT{i+1}"].replace(0, np.nan)
        ratio = out[f"PAY_AMT{i}"] / prior_bill
        out[f"PAY_RATIO_{i}"] = ratio.clip(lower=0, upper=3)  # cap extreme outliers, keep sign meaningful
    pay_ratio_cols = [f"PAY_RATIO_{i}" for i in range(1, 6)]
    out["PAY_RATIO_AVG"] = out[pay_ratio_cols].mean(axis=1)

    # Delinquency summary features from the raw PAY_1..PAY_6 status codes.
    out["MONTHS_DELINQUENT"] = (out[PAY_COLS] > 0).sum(axis=1)
    out["MAX_DELINQUENCY"] = out[PAY_COLS].max(axis=1)
    out["RECENT_DELINQUENCY"] = out["PAY_1"]  # most recent month, often the single strongest predictor
    out["DELINQUENCY_TREND"] = out["PAY_1"] - out["PAY_6"]  # positive = getting worse recently

    # Bill trend: is the customer's balance growing or shrinking over the window
    out["BILL_TREND"] = out["BILL_AMT1"] - out["BILL_AMT6"]

    # Fill any NaNs produced by division (e.g., zero credit limit, zero prior
    # bill) with 0, a neutral value for a ratio feature.
    engineered_cols = util_cols + ["UTIL_AVG", "UTIL_TREND"] + pay_ratio_cols + \
        ["PAY_RATIO_AVG", "MONTHS_DELINQUENT", "MAX_DELINQUENCY", "RECENT_DELINQUENCY",
         "DELINQUENCY_TREND", "BILL_TREND"]
    out[engineered_cols] = out[engineered_cols].fillna(0)

    return out


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Returns ONLY the columns the model is allowed to train on. This
    function is the enforcement point for the model/fairness separation:
    if a new feature is added upstream, it must be explicitly added to this
    list to ever reach the model, so protected columns can never leak in by
    accident."""
    feature_cols = (
        ["LIMIT_BAL"] + PAY_COLS + BILL_COLS + PAYAMT_COLS +
        [f"UTIL_{i}" for i in range(1, 7)] + ["UTIL_AVG", "UTIL_TREND"] +
        [f"PAY_RATIO_{i}" for i in range(1, 6)] + ["PAY_RATIO_AVG"] +
        ["MONTHS_DELINQUENT", "MAX_DELINQUENCY", "RECENT_DELINQUENCY",
         "DELINQUENCY_TREND", "BILL_TREND"]
    )
    return df[feature_cols].copy()


def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    df = load_and_clean()
    df = engineer_features(df)

    X = build_feature_matrix(df)
    y = df["DEFAULT"]
    protected = df[PROTECTED_COLS + ["AGE_GROUP"]]

    X_train, X_test, y_train, y_test, prot_train, prot_test = train_test_split(
        X, y, protected, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    X_train.to_csv(os.path.join(PROCESSED_DIR, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(PROCESSED_DIR, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(PROCESSED_DIR, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(PROCESSED_DIR, "y_test.csv"), index=False)
    prot_train.to_csv(os.path.join(PROCESSED_DIR, "protected_train.csv"), index=False)
    prot_test.to_csv(os.path.join(PROCESSED_DIR, "protected_test.csv"), index=False)

    print(f"Rows: {len(df):,} total, {len(X_train):,} train, {len(X_test):,} test")
    print(f"Model feature count: {X.shape[1]} (demographics excluded, see PROTECTED_COLS)")
    print(f"Overall default rate: {y.mean():.2%}")
    print(f"Train default rate: {y_train.mean():.2%}  |  Test default rate: {y_test.mean():.2%}")
    print(f"Feature columns: {list(X.columns)}")


if __name__ == "__main__":
    main()
