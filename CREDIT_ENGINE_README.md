# Explainable Credit Default Risk Engine

A complete, working credit risk model built end to end: data cleaning, two competing models, imbalance
handling, probability calibration, a five tier risk classification, model explainability, a formal
fairness audit, a full model card, a live API, and an interactive dashboard. Built as a portfolio project
demonstrating the kind of work a credit risk analyst, a machine learning engineer in financial services,
or a model risk and governance analyst actually does.

If you have no background in credit risk or machine learning, start with the section below before
looking at anything else in this repository. Everything after that assumes you understand this part.

## What this project actually does, explained from zero

Imagine a bank issuing a credit card to a new customer. The bank wants to know, before that customer's
first bill ever comes due, roughly how likely that customer is to fail to pay it. This project builds a
tool that answers exactly that question. Given a customer's credit limit and their repayment behavior
over the previous six months (how much they owed each month, how much they paid, and whether they paid
on time or were late), the tool outputs a single number between 0 and 1 representing the estimated
probability that this specific customer will default on their payment the following month.

That single number then gets translated into something more directly usable: a risk tier. Rather than
handing a loan officer a number like 0.31 and expecting them to know what to do with it, the model sorts
every customer into one of five named categories, from Prime (very low risk, automatic approval at the
best rate) down to Very High Risk (likely default, decline or require additional security). This mirrors
how real banks actually operationalize a risk score into a day to day lending policy.

Everything else in this project exists to answer questions a responsible organization has to be able to
answer before trusting a tool like this with real financial decisions: How accurate is it, really, and
compared to what? What happens when the vast majority of customers do NOT default, which is normal, and
how does the model avoid just learning to predict "everyone is fine" and being right most of the time
while missing every actual problem? Can the specific reason behind any one prediction be explained to a
regulator or to the customer themselves, not just to a data scientist? And does the model end up treating
some groups of people differently than others, even though it was never told which group anyone belongs
to?

## The dataset

This project uses the UCI Default of Credit Card Clients dataset: 30,000 real, anonymized credit card
customers of a bank in Taiwan, with account activity from April through September 2005 and a record of
whether each customer defaulted on their payment in October 2005. This is a genuine, unmodified,
publicly available dataset, not a simulation, obtained from a mirror of the UCI Machine Learning
Repository (the dataset's presence in this repository was independently verified against the
statistics published about it: 30,000 rows, no missing values, and a 22.12 percent default rate, all of
which match). A complete, plain language explanation of every single column is in
`data/DATA_DICTIONARY.md`, and is worth reading in full before touching any code.

## The most important design decision in this project

Four columns in the raw dataset, sex, education level, marital status, and age, were deliberately
excluded from the information the model is allowed to learn from. This is not an oversight or a
simplification; it directly mirrors how real credit underwriting is legally required to work in the
United States under the Equal Credit Opportunity Act, which prohibits using these characteristics as a
factor in a credit decision. The model is trained only on financial and behavioral information: credit
limit, six months of repayment status, bill amounts, payment amounts, and a set of engineered features
describing trends in that behavior over time.

Critically, these four columns are not deleted from the project. They are kept aside, specifically so
that after the model is built, its predictions can be checked against them, to see whether the model
ended up treating different groups differently anyway, which can happen even without the model ever
being shown the group label directly, if some other variable it does use happens to be correlated with
group membership. That check is the fairness audit described below, and it is the same two stage
structure real bank fair lending compliance programs use: build the model on legitimate financial
factors only, then separately and honestly audit its outcomes.

## What was actually built, and what was found

**Two models, compared honestly.** A logistic regression, whose coefficients can be read directly like
an equation, was built as an interpretable baseline. A gradient boosting model (XGBoost), which combines
hundreds of small decision trees to capture more complex patterns in the data, was built as the more
powerful candidate. The gradient boosting model won on every metric tested (ROC-AUC of 0.777 versus
0.749, PR-AUC of 0.556 versus 0.500) and was selected as the production model, with the logistic
regression kept as a transparency benchmark. Full detail in `docs/MODEL_CARD.md`.

**Class imbalance, handled and proven to matter.** Only 22.12 percent of customers in this dataset
actually defaulted. Four different techniques for handling that imbalance (no treatment, class
weighting, random undersampling, and SMOTE synthetic oversampling) were built and compared directly. With
no treatment at all, the model catches only 29 percent of actual defaulters. Every real treatment tested
roughly doubles that to about 61 percent. Class weighting was selected as the final approach for
achieving the best overall ranking performance without discarding real data or generating synthetic
data.

**Calibration, measured with a real metric.** Isotonic regression calibration was applied on top of the
gradient boosting model, reducing the Brier score (a measure of how trustworthy the predicted
probabilities are in an absolute sense, not just how well they rank customers) from 0.179 to 0.135,
while barely changing the model's ranking ability at all, which is exactly the intended, targeted effect
of calibration.

**Five risk tiers, validated against reality.** The final probabilities were split into five tiers of
roughly equal size. The actual, real world default rate observed in each tier on data the model never
saw during training rises perfectly monotonically: 6.4 percent in the Prime tier, up to 56.3 percent in
the Very High Risk tier, with no reversals anywhere in between.

**Explainability, at both the model level and the individual level.** SHAP (SHapley Additive
exPlanations) was used to identify which features the gradient boosting model relies on most overall
(a customer's worst and most frequent late payments dominate), and to generate a specific, plain
language explanation for any individual customer's prediction, the same kind of specific reason a lender
in the United States is legally required to be able to provide when taking an adverse action against an
applicant.

**A fairness audit that found something real, and reported it honestly.** Checking the model's outcomes
against the demographic fields it was never trained on, no meaningful disparity was found by sex, marital
status, or age. A real, moderate disparity was found by education level: customers with a graduate school
education were flagged as high risk noticeably less often than customers with only a high school
education, a gap that fell just below the common "four-fifths rule" screening threshold used as a first
pass check for potential disparate impact. This project does not conclude that the model is
discriminatory, and does not have the standing to make that legal determination, but it reports the
finding in full rather than omitting it, along with a candid discussion of the most likely explanation
(education correlating with the genuinely relevant underwriting variables the model does use) and what
further investigation would actually be needed to resolve it. Full discussion in `docs/MODEL_CARD.md`,
Fairness Testing section.

## Repository structure

```
credit-default-risk-engine/
├── README.md
├── requirements.txt
├── data/
│   ├── UCI_Credit_Card.csv       - the raw, real dataset
│   ├── DATA_DICTIONARY.md        - plain-language explanation of every column
│   └── processed/                - cleaned, engineered, train/test-split data (bundled, ready to use)
├── src/
│   ├── data_prep.py              - cleaning, feature engineering, model/fairness column separation
│   ├── imbalance.py               - comparison of 4 imbalance-handling techniques
│   ├── train_baseline.py         - logistic regression, class-weighted
│   ├── train_gbm.py              - gradient boosting (XGBoost)
│   ├── calibration.py            - Platt scaling vs. isotonic regression comparison
│   ├── evaluation.py             - ROC/precision-recall curves, threshold tradeoff analysis
│   ├── risk_tiers.py             - 5-tier classification and monotonicity validation
│   ├── fairness.py               - demographic fairness audit
│   └── explain.py                - SHAP global and individual explanations
├── models/                       - trained model files (bundled, ready to use)
├── api/
│   └── main.py                   - FastAPI live scoring endpoint
├── dashboard/
│   └── app.py                    - Streamlit interactive dashboard
├── docs/
│   ├── MODEL_CARD.md             - full model documentation (read this in full)
│   └── figures/                  - generated charts (reliability diagram, ROC/PR curves, SHAP summary)
└── tests/
    └── test_pipeline.py          - 10-test validation suite
```

## Quick start

Everything needed to explore this project immediately is already included: the raw data, the processed
train/test split, and the trained model files. No setup beyond installing dependencies is required.

```bash
pip install -r requirements.txt

python tests/test_pipeline.py          # confirm everything works: 10/10 tests should pass

streamlit run dashboard/app.py         # interactive dashboard: performance, tiers, fairness, live scoring

uvicorn api.main:app --reload --port 8000   # live API, then visit http://localhost:8000/docs
```

To regenerate everything from scratch (for example, after changing a modeling decision):

```bash
python src/data_prep.py
python src/imbalance.py
python src/train_baseline.py
python src/train_gbm.py
python src/calibration.py
python src/evaluation.py
python src/risk_tiers.py
python src/fairness.py
python src/explain.py
```

## Using the API

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "limit_bal": 200000, "pay_1": 2, "pay_2": 2, "pay_3": 0, "pay_4": 0, "pay_5": 0, "pay_6": 0,
  "bill_amt1": 50000, "bill_amt2": 48000, "bill_amt3": 46000, "bill_amt4": 44000,
  "bill_amt5": 42000, "bill_amt6": 40000,
  "pay_amt1": 2000, "pay_amt2": 2000, "pay_amt3": 2000, "pay_amt4": 2000, "pay_amt5": 2000, "pay_amt6": 2000
}'
```

Returns the predicted probability of default, the risk tier, the tier's associated policy, and the top
individual factors driving that specific prediction, each explained in plain language.

## Reading order for a full understanding

For anyone reviewing this project who wants to actually understand it rather than just run it, read in
this order: `data/DATA_DICTIONARY.md`, then `docs/MODEL_CARD.md` in full, then `src/data_prep.py` to see
exactly how the model/fairness column separation is enforced in code, then `src/fairness.py` for the
audit methodology, and finally `dashboard/app.py` to see how all of it comes together into one
interactive tool.

## Known limitations

The training data is from a single bank in Taiwan in 2005, nearly two decades old, and should not be
assumed to generalize to other lenders, other countries, or the current credit environment. The fairness
audit is a first pass statistical screen, not a legal determination, and the education-related finding
described above warrants dedicated follow up before a model like this went anywhere near a real
decision. No live model monitoring, data drift detection, or time based out of sample validation
(training on an earlier period and testing on a strictly later one, which is standard practice before a
real deployment) has been performed; this project uses a single random train and test split.

## This is not a real lending decision system

This is a portfolio and educational project. It is not fit for use in any actual credit decision, and
nothing in this repository should be interpreted as financial, legal, or lending advice.
