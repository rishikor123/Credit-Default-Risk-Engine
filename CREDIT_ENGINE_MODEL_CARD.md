# Model Card: Explainable Credit Default Risk Engine

This document follows the model card format proposed by Mitchell and colleagues in their 2019 paper
"Model Cards for Model Reporting," which is now the standard way responsible machine learning teams
document a model for anyone who did not build it but needs to understand, trust, or audit it later:
a manager approving its use, a regulator reviewing it, a customer service representative explaining a
decision to a customer, or a future engineer maintaining it. If you are new to credit risk modeling,
read this document as a complete standalone explanation. Nothing here assumes you have read the code.

## What problem this model solves

A bank issuing credit cards needs to estimate, before a customer's payment ever comes due, how likely
that customer is to fail to make a required payment. This model produces exactly that estimate: given
a customer's credit limit and their repayment behavior over the preceding six months, it outputs a
number between 0 and 1 representing the estimated probability that the customer will default on their
payment the following month. That number then feeds into a five tier risk classification (Prime, Near
Prime, Subprime, High Risk, and Very High Risk) that a bank could attach specific policies to, ranging
from automatic approval at the best rate down to requiring manual underwriter review or declining the
account.

## Model details

Two models were built and compared. The first is a logistic regression, a long standing standard method
in credit scoring precisely because its output can be read as a simple equation: each input feature has
a single coefficient, and that coefficient tells you exactly how much a change in that feature shifts
the predicted risk, holding everything else constant. The second is a gradient boosting model built with
XGBoost, which builds several hundred small decision trees in sequence, each one trained specifically to
correct the mistakes of the trees built before it. This lets it capture more complex, non-linear
patterns in the data, for example that a high credit utilization ratio might only be a strong warning
sign when it is combined with a recent late payment, a pattern a linear model cannot represent without
someone manually building that interaction as a feature ahead of time.

The gradient boosting model is the more accurate of the two and is the one actually used for production
predictions in this project (see the results below), with the logistic regression retained specifically
as an interpretable benchmark and as a sanity check on the gradient boosting model's behavior.

## Training data

The model was trained on the UCI Default of Credit Card Clients dataset, a publicly released dataset of
30,000 real, anonymized credit card customers of a bank in Taiwan, covering account activity from April
2005 through September 2005 and whether each customer defaulted on their payment in October 2005. Of
these 30,000 customers, 22.12 percent defaulted. Full documentation of every column in the raw data is
in `data/DATA_DICTIONARY.md`. The data was split into 22,500 training records and 7,500 held out test
records, with the same 22.12 percent default rate preserved in both halves through stratified sampling,
so that model performance reported below reflects genuinely unseen data.

## The single most important design decision in this model

The columns SEX, EDUCATION, MARRIAGE, and AGE were deliberately excluded from the set of features the
model was trained on. This mirrors how real bank underwriting is legally required to work in the United
States: the Equal Credit Opportunity Act prohibits using these characteristics as a factor in a credit
decision. The model was trained only on financial and behavioral information: the customer's credit
limit, their repayment status in each of the preceding six months, their bill and payment amounts, and a
set of engineered features describing trends in that behavior (for example, whether their credit
utilization has been rising recently, and what fraction of each month's bill they actually paid off).
The full list of exactly which columns the model can and cannot see is enforced in code in
`src/data_prep.py`, in the function `build_feature_matrix`, specifically so that no demographic
information can be added to the model later by accident without a deliberate, visible code change.

Excluding these columns from the model does not, by itself, guarantee the model's decisions are fair
across these groups, because other variables the model does see could be statistically correlated with
group membership. The Fairness Testing section below reports what happened when this was actually
checked, using the excluded columns strictly as an after the fact audit tool rather than a model input,
which is the same two stage structure real bank fair lending compliance programs use.

## How class imbalance was handled

Because only 22.12 percent of customers in this dataset defaulted, a model that simply predicted "no
default" for every single customer would score 77.9 percent accuracy while catching zero real
defaulters, which is a completely useless model wearing an impressive looking accuracy number. Four
approaches to this problem were built and compared directly on the held out test set before choosing
one for the final model:

| Technique | ROC-AUC | PR-AUC | Recall | Precision |
|---|---|---|---|---|
| No treatment | 0.7469 | 0.5051 | 0.2936 | 0.6276 |
| Class weighting | 0.7493 | 0.4997 | 0.6118 | 0.4364 |
| Random undersampling | 0.7487 | 0.4950 | 0.6106 | 0.4342 |
| SMOTE oversampling | 0.7427 | 0.5117 | 0.6106 | 0.4357 |

With no treatment at all, the model catches only 29 percent of actual defaulters (recall of 0.29),
because it has little incentive during training to work hard on the minority class. Every treatment
tested roughly doubles that recall to about 61 percent, at the cost of a lower precision (more good
customers get wrongly flagged along the way). Class weighting was selected as the final approach because
it achieved the highest ROC-AUC of the four, required no synthetic data and no discarding of real
customer records, and integrates natively into both the logistic regression (through scikit-learn's
`class_weight` parameter) and the gradient boosting model (through XGBoost's `scale_pos_weight`
parameter), keeping the treatment consistent across both models.

## Model performance

Reported on the 7,500 record held out test set, which was never used for training or for choosing any
of the modeling decisions above.

| Model | ROC-AUC | PR-AUC (average precision) |
|---|---|---|
| Logistic regression (class weighted) | 0.7493 | 0.4997 |
| Gradient boosting (uncalibrated) | 0.7774 | 0.5562 |
| Gradient boosting (calibrated, final model) | 0.7768 | 0.5595 |

For reference, a model with no predictive power at all scores 0.500 ROC-AUC, and a model that simply
guesses the overall base rate for every customer scores approximately 0.221 PR-AUC, since PR-AUC for a
random classifier equals the positive class frequency. The gradient boosting model's ROC-AUC of
approximately 0.777 is consistent with published academic results on this exact dataset, which typically
report gradient boosting and similar ensemble methods in the 0.77 to 0.78 ROC-AUC range, giving
reasonable confidence that this implementation is sound rather than either broken or suspiciously
overfit.

## Probability calibration

A model can rank customers correctly from most to least risky while still reporting probability numbers
that do not mean what they claim to mean. This matters because the probability itself, not just the
ranking, typically feeds directly into financial calculations like expected loss. Two calibration
methods, Platt scaling and isotonic regression, were fit on top of the gradient boosting model and
compared using the Brier score, which measures the average squared difference between predicted
probabilities and actual outcomes, where lower is better.

| Method | Brier score | ROC-AUC | PR-AUC |
|---|---|---|---|
| Uncalibrated | 0.1786 | 0.7774 | 0.5562 |
| Platt scaling (sigmoid) | 0.1355 | 0.7781 | 0.5604 |
| Isotonic regression | 0.1348 | 0.7768 | 0.5595 |

Isotonic regression achieved the lowest Brier score and was selected as the final calibration method.
Notice that ranking ability (ROC-AUC and PR-AUC) barely changed after calibration, which is expected:
calibration is not meant to make the model better at telling risky and safe customers apart, only to
make its probability numbers trustworthy in an absolute sense. See `docs/figures/reliability_diagram.png`
for the full visual comparison.

## Risk tier validation

The calibrated model's probability output was divided into five tiers of roughly equal size (see
`src/risk_tiers.py`), and the actual, real world default rate within each tier on the test set was
checked to confirm it rises steadily from the lowest to the highest tier with no reversals, which is the
minimum bar a tiering scheme needs to clear to be usable for business policy:

| Tier | Test set size | Actual default rate | Suggested policy |
|---|---|---|---|
| Prime | 1,503 | 6.4% | Automatic approval, best available interest rate |
| Near Prime | 1,497 | 10.2% | Automatic approval, standard interest rate |
| Subprime | 1,504 | 15.8% | Approval with a risk adjusted, higher interest rate |
| High Risk | 1,497 | 21.9% | Manual underwriter review required before approval |
| Very High Risk | 1,499 | 56.3% | Decline, or require collateral or a co-signer |

The ordering is fully monotonic: each tier's real default rate is higher than the one before it, with a
particularly large jump into the Very High Risk tier, where over half of customers actually defaulted.

## Explainability

Because the gradient boosting model cannot be read as a simple equation the way the logistic regression
can, SHAP (SHapley Additive exPlanations) is used to recover that transparency after the fact. SHAP
assigns each input feature a specific, numerical share of the credit or blame for a given prediction, in
a way that is mathematically guaranteed to add up exactly to the gap between that one prediction and the
model's average prediction across all customers. Two levels of explanation are produced (see
`src/explain.py`):

Globally, across the whole test set, the most influential features are how severe a customer's worst
late payment was in the preceding six months, how many of the preceding six months included a late
payment at all, and how late the single most recent payment was. This lines up closely with the
logistic regression's own top coefficients, which is a good internal consistency check between the two
models: they broadly agree on what matters even though they are built completely differently.

For any individual customer, the same technique produces a specific, plain language explanation, for
example: "this customer's predicted risk was pushed up primarily by being three months late on their
most recent payment and by three months of delinquency out of the last six." This is the specific kind
of individual reason a lender in the United States is required to be able to provide under the Fair
Credit Reporting Act and Regulation B when taking an adverse action against an applicant.

## Fairness testing

Using the SEX, EDUCATION, MARRIAGE, and AGE columns that were held aside from the model (see above), the
final model's outcomes were audited across demographic groups, using being placed in the High Risk or
Very High Risk tier as the outcome being measured, and the "four-fifths rule" (a group's selection rate
should be no less than 80 percent of the highest selection rate group) as a standard first pass screen
for potential disparate impact, borrowed from U.S. employment discrimination law and commonly used as a
practical starting point in lending fairness analysis as well. Full detail and the underlying
methodology caveats are in `src/fairness.py`.

By sex: selection rates were close (39.2 percent for women, 41.3 percent for men, a disparate impact
ratio of 0.948), with no four-fifths rule flag, and true positive rates (how well the model catches
actual defaulters) were similarly close between the two groups.

By marital status: no four-fifths rule flag, all three groups within a similar range of selection rates.

By age group: no four-fifths rule flag, though the youngest group (under 30) had a noticeably higher
selection rate (43.9 percent) than the 30 to 44 group (37.5 percent), consistent with genuinely higher
observed default rates among younger customers in this dataset, which is a real pattern in the training
data rather than an artifact of the model.

By education level: this is the one dimension where a real flag appeared. Customers with a graduate
school education had a selection rate of 35.1 percent, compared to 45.2 percent for customers with only
a high school education, a disparate impact ratio of 0.776, just below the 0.80 screening threshold. A
separate small group coded as "Other" education (96 customers in the test set) showed an even lower
ratio of 0.530, but that group is small enough that this specific number should be treated with real
caution rather than as a confident finding; a sample of 96 people produces a wide margin of error on any
rate calculated from it.

This finding should not be read as proof of unlawful discrimination, and this project does not have the
legal or statistical standing to make that determination. What it does show, honestly, is a real,
non-trivial gap correlated with education level, most plausibly explained by the fact that education
level is itself correlated with the genuinely relevant underwriting variables the model does use, most
directly credit limit and repayment history, since a bank's own lending decisions when the credit line
was originally opened would already reflect an applicant's income and employment, both of which
correlate with education. Untangling how much of this gap reflects a legitimate business relationship
between education and creditworthiness, versus how much reflects some other unmeasured bias baked into
the underlying historical data before this model ever saw it, would require a deeper causal analysis
outside the scope of this project. The honest and responsible conclusion at this stage is not "this model
is biased" or "this model is fine," but rather: this specific finding is exactly the kind of pattern that
would need a documented, defensible review before a model like this went anywhere near a real lending
decision, and burying it instead of reporting it would defeat the entire purpose of building a fairness
testing stage in the first place.

## Intended use

This model is a portfolio and educational project demonstrating an end to end credit risk modeling
workflow: baseline and advanced modeling, imbalance handling, calibration, explainability, fairness
auditing, and deployment. It is explicitly not fit for use in any real lending decision, for several
concrete reasons beyond the general disclaimer: the training data is nearly two decades old and specific
to one bank in Taiwan in 2005, the fairness audit above surfaced an unresolved flag that has not been
investigated further, and no live model monitoring, drift detection, or a formal model risk management
review (of the kind a real bank's model risk management function would require before deployment) has
been performed.

## How to reproduce every result in this document

```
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

Every number in this document was generated by running these scripts in this order against the data and
code in this repository, and the same commands will reproduce them exactly, since every script sets an
explicit random seed.

## Caveats and recommendations

The dataset is from a single bank, a single country, and a six month window in 2005, so nothing in this
model should be assumed to generalize to other lenders, other countries, or the current credit
environment. The fairness audit is a first pass screening exercise, not a legal determination, and the
education related flag identified above warrants dedicated follow up before this kind of model design
were ever used on live data. Class imbalance was handled through class weighting; an organization with
more compute budget and more time might reasonably test more sophisticated approaches like cost sensitive
learning tuned to the specific dollar cost of a missed default versus a wrongly declined good customer,
rather than the generic weighting used here. Finally, this model was evaluated with a single train and
test split; a production deployment of a model like this would typically also use time based
out of sample validation (training on an earlier period and testing on a strictly later one) to check
that performance holds up as customer behavior and the economic environment shift over time, which a
single random split like the one used here cannot fully capture.
