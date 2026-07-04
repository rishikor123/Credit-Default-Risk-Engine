"""
app.py
======
Interactive Streamlit dashboard for the Explainable Credit Default Risk
Engine. Four tabs: overall model performance, risk tier validation, the
fairness audit, and a live scoring tool where you can enter a hypothetical
applicant's information and see the model's prediction and explanation in
real time.

Run:
    streamlit run dashboard/app.py
"""
import os
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from risk_tiers import assign_tiers, validate_tiers, TIER_LABELS, TIER_POLICY
from fairness import run_fairness_audit, FOUR_FIFTHS_THRESHOLD
import explain as explain_module
import shap

st.set_page_config(page_title="Explainable Credit Default Risk Engine", layout="wide")

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


@st.cache_resource
def load_everything():
    calibrated = joblib.load(os.path.join(MODELS_DIR, "calibrated_gbm.joblib"))
    gbm = joblib.load(os.path.join(MODELS_DIR, "gradient_boosting.joblib"))
    logreg = joblib.load(os.path.join(MODELS_DIR, "logistic_regression.joblib"))
    X_test = pd.read_csv(os.path.join(PROCESSED_DIR, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(PROCESSED_DIR, "y_test.csv")).squeeze()
    explainer = shap.TreeExplainer(gbm)
    return calibrated, gbm, logreg, X_test, y_test, explainer


calibrated, gbm, logreg, X_test, y_test, explainer = load_everything()
proba_calibrated = calibrated.predict_proba(X_test)[:, 1]
proba_gbm = gbm.predict_proba(X_test)[:, 1]
proba_logreg = logreg.predict_proba(X_test)[:, 1]

st.title("Explainable Credit Default Risk Engine")
st.caption("Trained on the UCI Default of Credit Card Clients dataset (30,000 real, anonymized "
           "Taiwanese credit card customers). Portfolio / educational project, not a real lending "
           "decision system. See docs/MODEL_CARD.md for full documentation.")

tab_perf, tab_tiers, tab_fair, tab_score = st.tabs(
    ["Model Performance", "Risk Tiers", "Fairness Audit", "Score an Applicant"])

# ---- Model Performance tab ----
with tab_perf:
    c1, c2, c3 = st.columns(3)
    c1.metric("Gradient Boosting ROC-AUC", f"{roc_auc_score(y_test, proba_calibrated):.3f}")
    c2.metric("Gradient Boosting PR-AUC", f"{average_precision_score(y_test, proba_calibrated):.3f}")
    c3.metric("Test-set default rate (base rate)", f"{y_test.mean():.1%}")

    col1, col2 = st.columns(2)
    with col1:
        fig_roc = go.Figure()
        for name, proba in [("Logistic Regression", proba_logreg), ("Gradient Boosting", proba_gbm),
                             ("Calibrated GBM (final)", proba_calibrated)]:
            fpr, tpr, _ = roc_curve(y_test, proba)
            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{name} (AUC={roc_auc_score(y_test, proba):.3f})"))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="gray"), name="Random"))
        fig_roc.update_layout(title="ROC Curve", xaxis_title="False Positive Rate",
                               yaxis_title="True Positive Rate (Recall)", height=450)
        st.plotly_chart(fig_roc, use_container_width=True)

    with col2:
        fig_pr = go.Figure()
        for name, proba in [("Logistic Regression", proba_logreg), ("Gradient Boosting", proba_gbm),
                             ("Calibrated GBM (final)", proba_calibrated)]:
            precision, recall, _ = precision_recall_curve(y_test, proba)
            fig_pr.add_trace(go.Scatter(x=recall, y=precision,
                                         name=f"{name} (AP={average_precision_score(y_test, proba):.3f})"))
        fig_pr.add_hline(y=y_test.mean(), line_dash="dash", line_color="gray",
                          annotation_text="Random guessing (base rate)")
        fig_pr.update_layout(title="Precision-Recall Curve", xaxis_title="Recall",
                              yaxis_title="Precision", height=450)
        st.plotly_chart(fig_pr, use_container_width=True)

    st.subheader("Threshold tradeoff")
    st.caption("Move the slider to see how the choice of decision threshold trades off catching more "
               "actual defaulters (recall) against wrongly flagging more good customers (precision).")
    threshold = st.slider("Decision threshold (flag as high risk if probability is at or above this value)",
                           0.05, 0.95, 0.25, 0.01)
    pred = (proba_calibrated >= threshold).astype(int)
    tp = int(((pred == 1) & (y_test == 1)).sum())
    fp = int(((pred == 1) & (y_test == 0)).sum())
    fn = int(((pred == 0) & (y_test == 1)).sum())
    tn = int(((pred == 0) & (y_test == 0)).sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Correctly flagged defaulters", tp)
    c2.metric("Missed defaulters", fn)
    c3.metric("Good customers wrongly flagged", fp)
    c4.metric("Correctly cleared", tn)
    precision_val = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall_val = tp / (tp + fn) if (tp + fn) > 0 else 0
    st.write(f"At this threshold: **recall = {recall_val:.1%}** (fraction of real defaulters caught), "
             f"**precision = {precision_val:.1%}** (fraction of flagged customers who actually default)")

    st.subheader("Global feature importance (SHAP)")
    st.caption("Which factors the model relies on most, across the entire test set.")
    st.image(os.path.join(os.path.dirname(__file__), "..", "docs", "figures", "shap_global_summary.png"))

# ---- Risk Tiers tab ----
with tab_tiers:
    st.subheader("Risk tier validation")
    st.write("Every applicant is placed into one of five tiers based on their predicted probability of "
             "default. For this to be a usable business tool, the ACTUAL default rate observed in each "
             "tier must rise steadily from Prime to Very High Risk, with no reversals.")
    tiers = assign_tiers(proba_calibrated)
    summary = validate_tiers(y_test, tiers)
    st.write(f"**Monotonic ordering confirmed: {summary.attrs['is_monotonic']}**")

    fig_tiers = px.bar(summary.reset_index(), x="tier", y="actual_default_rate",
                        text=summary["actual_default_rate"].apply(lambda x: f"{x:.1%}"),
                        category_orders={"tier": TIER_LABELS},
                        title="Actual Default Rate by Risk Tier (held-out test set)")
    fig_tiers.update_layout(yaxis_tickformat=".0%", height=450)
    st.plotly_chart(fig_tiers, use_container_width=True)
    st.dataframe(summary[["count", "actual_default_rate", "policy"]])

# ---- Fairness Audit tab ----
with tab_fair:
    st.subheader("Fairness audit")
    st.write("The model was never trained on sex, education, marital status, or age (see "
             "docs/MODEL_CARD.md for why). This tab checks its OUTCOMES against those fields anyway, "
             "since a model can still end up treating groups differently through variables that happen "
             "to correlate with group membership.")
    tier_cutoff = np.quantile(proba_calibrated, 0.60)
    st.caption(f"'Flagged' is defined here as landing in the High Risk or Very High Risk tier "
               f"(probability >= {tier_cutoff:.3f}).")

    reports = run_fairness_audit(tier_cutoff)
    for dimension, table in reports.items():
        st.write(f"**By {dimension}**")
        display_table = table.copy()
        display_table["four_fifths_flag"] = display_table["four_fifths_flag"].map(
            {True: "FLAG", False: ""})
        st.dataframe(display_table.style.format({
            "selection_rate": "{:.1%}", "true_positive_rate": "{:.1%}",
            "false_positive_rate": "{:.1%}", "disparate_impact_ratio": "{:.3f}",
        }))
        flagged = table[table["four_fifths_flag"]]
        if len(flagged) > 0:
            st.warning(f"Four-fifths rule flag in {dimension}: {list(flagged.index)} have a selection "
                       f"rate below {FOUR_FIFTHS_THRESHOLD:.0%} of the highest group. See "
                       f"docs/MODEL_CARD.md, Fairness Testing section, for full discussion.")

# ---- Score an Applicant tab ----
with tab_score:
    st.subheader("Score a hypothetical applicant")
    st.write("Enter a credit limit and six months of repayment history to see the model's live "
             "prediction and explanation. This uses the same feature engineering as the production API.")

    col1, col2 = st.columns(2)
    with col1:
        limit_bal = st.number_input("Credit limit (NT dollars)", value=150000, step=10000)
        st.write("Repayment status each month (-2/-1 = paid ahead or in full, 0 = paid on time, "
                 "N = N months late):")
        pay_vals = []
        for i, label in enumerate(["Most recent month", "2 months ago", "3 months ago",
                                    "4 months ago", "5 months ago", "6 months ago"]):
            pay_vals.append(st.slider(label, -2, 8, 0, key=f"pay_{i}"))

    with col2:
        st.write("Bill statement balance each month:")
        bill_vals = []
        for i, label in enumerate(["Most recent", "2 mo ago", "3 mo ago", "4 mo ago", "5 mo ago", "6 mo ago"]):
            bill_vals.append(st.number_input(f"Bill: {label}", value=30000, step=1000, key=f"bill_{i}"))
        st.write("Amount actually paid each month:")
        payamt_vals = []
        for i, label in enumerate(["Most recent", "2 mo ago", "3 mo ago", "4 mo ago", "5 mo ago", "6 mo ago"]):
            payamt_vals.append(st.number_input(f"Paid: {label}", value=2000, step=500, key=f"payamt_{i}"))

    if st.button("Score this applicant", type="primary"):
        raw = {"LIMIT_BAL": limit_bal}
        for i in range(6):
            raw[f"PAY_{i+1}"] = pay_vals[i]
            raw[f"BILL_AMT{i+1}"] = bill_vals[i]
            raw[f"PAY_AMT{i+1}"] = payamt_vals[i]
        df = pd.DataFrame([raw])

        for i in range(1, 7):
            df[f"UTIL_{i}"] = df[f"BILL_AMT{i}"] / max(limit_bal, 1)
        util_cols = [f"UTIL_{i}" for i in range(1, 7)]
        df["UTIL_AVG"] = df[util_cols].mean(axis=1)
        df["UTIL_TREND"] = df["UTIL_1"] - df["UTIL_6"]
        for i in range(1, 6):
            prior_bill = df[f"BILL_AMT{i+1}"].replace(0, np.nan)
            df[f"PAY_RATIO_{i}"] = (df[f"PAY_AMT{i}"] / prior_bill).clip(lower=0, upper=3).fillna(0)
        pay_ratio_cols = [f"PAY_RATIO_{i}" for i in range(1, 6)]
        df["PAY_RATIO_AVG"] = df[pay_ratio_cols].mean(axis=1)
        pay_cols_here = [f"PAY_{i+1}" for i in range(6)]
        df["MONTHS_DELINQUENT"] = (df[pay_cols_here] > 0).sum(axis=1)
        df["MAX_DELINQUENCY"] = df[pay_cols_here].max(axis=1)
        df["RECENT_DELINQUENCY"] = df["PAY_1"]
        df["DELINQUENCY_TREND"] = df["PAY_1"] - df["PAY_6"]
        df["BILL_TREND"] = df["BILL_AMT1"] - df["BILL_AMT6"]

        feature_cols = list(X_test.columns)
        X_row = df[feature_cols]

        proba = calibrated.predict_proba(X_row)[0, 1]
        tiers_full = assign_tiers(proba_calibrated)
        cutoffs = np.quantile(proba_calibrated, [0.2, 0.4, 0.6, 0.8])
        tier = TIER_LABELS[int(np.searchsorted(cutoffs, proba))]

        st.metric("Predicted probability of default", f"{proba:.1%}")
        st.metric("Risk tier", tier)
        st.info(TIER_POLICY[tier])

        contributions = explain_module.explain_one_customer(explainer, X_row, top_n=6)
        st.write("**Top factors driving this prediction:**")
        for _, row in contributions.iterrows():
            arrow = "increased" if row["shap_contribution"] > 0 else "decreased"
            st.write(f"- {row['plain_language']} (value: {row['value']:.1f}) {arrow} the predicted risk")

st.divider()
st.caption("Explainable Credit Default Risk Engine, portfolio / educational project, not investment "
           "or lending advice.")
