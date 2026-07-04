"""
main.py
=======
A FastAPI web service that exposes the trained, calibrated credit default
model over HTTP, the way a real risk model would be made available to other
systems inside a bank (a loan origination system, a mobile app's instant
decision flow, and so on), rather than only ever being run from a script.

FastAPI validates every incoming request against the schema defined below
(ApplicantFeatures) automatically, meaning a request with a missing field, a
value of the wrong type, or a value clearly out of range is rejected with a
clear error message before it ever reaches the model, which is exactly the
kind of input safety a production credit system needs.

Run:
    uvicorn api.main:app --reload --port 8000

Then visit http://localhost:8000/docs for an interactive, auto-generated
API explorer, or send a request directly, for example:

    curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
      "limit_bal": 200000, "pay_1": 2, "pay_2": 2, "pay_3": 0, "pay_4": 0, "pay_5": 0, "pay_6": 0,
      "bill_amt1": 50000, "bill_amt2": 48000, "bill_amt3": 46000, "bill_amt4": 44000,
      "bill_amt5": 42000, "bill_amt6": 40000,
      "pay_amt1": 2000, "pay_amt2": 2000, "pay_amt3": 2000, "pay_amt4": 2000, "pay_amt5": 2000, "pay_amt6": 2000
    }'
"""
import os
import sys
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data_prep import PAY_COLS, BILL_COLS, PAYAMT_COLS  # noqa: E402
from risk_tiers import assign_tiers, TIER_LABELS, TIER_POLICY  # noqa: E402
import explain as explain_module  # noqa: E402
import shap  # noqa: E402

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")

app = FastAPI(
    title="Explainable Credit Default Risk Engine",
    description="Predicts probability of credit card payment default, with a risk tier, "
                "confidence context, and a plain-language explanation of the top contributing "
                "factors for each individual prediction. Portfolio / educational project, not a "
                "real lending decision system.",
    version="1.0.0",
)

_calibrated_model = None
_gbm_model = None
_shap_explainer = None
_tier_cutoffs = None
_base_rate = None


class ApplicantFeatures(BaseModel):
    limit_bal: float = Field(..., gt=0, description="Total credit limit in NT dollars")
    pay_1: int = Field(..., ge=-2, le=8, description="Repayment status, most recent month "
                        "(-2/-1 = paid ahead or in full, 0 = paid on time, N = N months late)")
    pay_2: int = Field(..., ge=-2, le=8)
    pay_3: int = Field(..., ge=-2, le=8)
    pay_4: int = Field(..., ge=-2, le=8)
    pay_5: int = Field(..., ge=-2, le=8)
    pay_6: int = Field(..., ge=-2, le=8, description="Repayment status, 6 months ago")
    bill_amt1: float = Field(..., description="Statement balance, most recent month")
    bill_amt2: float
    bill_amt3: float
    bill_amt4: float
    bill_amt5: float
    bill_amt6: float = Field(..., description="Statement balance, 6 months ago")
    pay_amt1: float = Field(..., ge=0, description="Amount actually paid, most recent month")
    pay_amt2: float = Field(..., ge=0)
    pay_amt3: float = Field(..., ge=0)
    pay_amt4: float = Field(..., ge=0)
    pay_amt5: float = Field(..., ge=0)
    pay_amt6: float = Field(..., ge=0, description="Amount actually paid, 6 months ago")


class ContributingFactor(BaseModel):
    feature: str
    plain_language: str
    value: float
    direction: str
    magnitude: float


class PredictionResponse(BaseModel):
    probability_of_default: float
    risk_tier: str
    tier_policy: str
    base_rate_for_reference: float
    top_contributing_factors: list[ContributingFactor]


@app.on_event("startup")
def load_models():
    global _calibrated_model, _gbm_model, _shap_explainer, _tier_cutoffs, _base_rate
    _calibrated_model = joblib.load(os.path.join(MODELS_DIR, "calibrated_gbm.joblib"))
    _gbm_model = joblib.load(os.path.join(MODELS_DIR, "gradient_boosting.joblib"))
    _shap_explainer = shap.TreeExplainer(_gbm_model)

    X_test = pd.read_csv(os.path.join(PROCESSED_DIR, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(PROCESSED_DIR, "y_test.csv")).squeeze()
    _base_rate = float(y_test.mean())

    proba_test = _calibrated_model.predict_proba(X_test)[:, 1]
    # Recompute the same quantile cutoffs used to build the 5 tiers at training
    # time, so a single new applicant can be assigned into the right tier.
    _tier_cutoffs = np.quantile(proba_test, [0.2, 0.4, 0.6, 0.8])


def build_feature_row(applicant: ApplicantFeatures) -> pd.DataFrame:
    """Reconstructs exactly the same engineered feature set used in training
    (see src/data_prep.py) from the raw fields a caller provides."""
    raw = {
        "LIMIT_BAL": applicant.limit_bal,
        "PAY_1": applicant.pay_1, "PAY_2": applicant.pay_2, "PAY_3": applicant.pay_3,
        "PAY_4": applicant.pay_4, "PAY_5": applicant.pay_5, "PAY_6": applicant.pay_6,
        "BILL_AMT1": applicant.bill_amt1, "BILL_AMT2": applicant.bill_amt2,
        "BILL_AMT3": applicant.bill_amt3, "BILL_AMT4": applicant.bill_amt4,
        "BILL_AMT5": applicant.bill_amt5, "BILL_AMT6": applicant.bill_amt6,
        "PAY_AMT1": applicant.pay_amt1, "PAY_AMT2": applicant.pay_amt2,
        "PAY_AMT3": applicant.pay_amt3, "PAY_AMT4": applicant.pay_amt4,
        "PAY_AMT5": applicant.pay_amt5, "PAY_AMT6": applicant.pay_amt6,
    }
    df = pd.DataFrame([raw])

    for i in range(1, 7):
        df[f"UTIL_{i}"] = df[f"BILL_AMT{i}"] / df["LIMIT_BAL"].replace(0, np.nan)
    util_cols = [f"UTIL_{i}" for i in range(1, 7)]
    df["UTIL_AVG"] = df[util_cols].mean(axis=1)
    df["UTIL_TREND"] = df["UTIL_1"] - df["UTIL_6"]

    for i in range(1, 6):
        prior_bill = df[f"BILL_AMT{i+1}"].replace(0, np.nan)
        ratio = df[f"PAY_AMT{i}"] / prior_bill
        df[f"PAY_RATIO_{i}"] = ratio.clip(lower=0, upper=3)
    pay_ratio_cols = [f"PAY_RATIO_{i}" for i in range(1, 6)]
    df["PAY_RATIO_AVG"] = df[pay_ratio_cols].mean(axis=1)

    df["MONTHS_DELINQUENT"] = (df[PAY_COLS] > 0).sum(axis=1)
    df["MAX_DELINQUENCY"] = df[PAY_COLS].max(axis=1)
    df["RECENT_DELINQUENCY"] = df["PAY_1"]
    df["DELINQUENCY_TREND"] = df["PAY_1"] - df["PAY_6"]
    df["BILL_TREND"] = df["BILL_AMT1"] - df["BILL_AMT6"]

    engineered_cols = util_cols + ["UTIL_AVG", "UTIL_TREND"] + pay_ratio_cols + \
        ["PAY_RATIO_AVG", "MONTHS_DELINQUENT", "MAX_DELINQUENCY", "RECENT_DELINQUENCY",
         "DELINQUENCY_TREND", "BILL_TREND"]
    df[engineered_cols] = df[engineered_cols].fillna(0)

    feature_cols = (
        ["LIMIT_BAL"] + PAY_COLS + BILL_COLS + PAYAMT_COLS +
        util_cols + ["UTIL_AVG", "UTIL_TREND"] + pay_ratio_cols + ["PAY_RATIO_AVG"] +
        ["MONTHS_DELINQUENT", "MAX_DELINQUENCY", "RECENT_DELINQUENCY", "DELINQUENCY_TREND", "BILL_TREND"]
    )
    return df[feature_cols]


def assign_single_tier(proba: float) -> str:
    idx = int(np.searchsorted(_tier_cutoffs, proba))
    return TIER_LABELS[idx]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _calibrated_model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(applicant: ApplicantFeatures):
    if _calibrated_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    X_row = build_feature_row(applicant)
    proba = float(_calibrated_model.predict_proba(X_row)[0, 1])
    tier = assign_single_tier(proba)

    contributions = explain_module.explain_one_customer(_shap_explainer, X_row, top_n=5)
    factors = [
        ContributingFactor(
            feature=row["feature"],
            plain_language=row["plain_language"],
            value=float(row["value"]),
            direction=row["direction"],
            magnitude=float(abs(row["shap_contribution"])),
        )
        for _, row in contributions.iterrows()
    ]

    return PredictionResponse(
        probability_of_default=round(proba, 4),
        risk_tier=tier,
        tier_policy=TIER_POLICY[tier],
        base_rate_for_reference=round(_base_rate, 4),
        top_contributing_factors=factors,
    )


@app.get("/")
def root():
    return {
        "message": "Explainable Credit Default Risk Engine API. See /docs for interactive documentation.",
        "endpoints": ["/health", "/predict (POST)"],
    }
