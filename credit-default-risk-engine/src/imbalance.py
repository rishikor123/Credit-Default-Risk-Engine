"""
imbalance.py
============
Credit default data is always imbalanced: most people pay their bills. In
this dataset, 77.9 percent of customers did not default and 22.1 percent
did. A model can score 78 percent accuracy just by predicting "no default"
for every single customer, which is a useless model despite the impressive
sounding accuracy number. This module implements and compares three
standard techniques for handling that imbalance:

1. Class weighting: tell the model to treat each minority-class (default)
   example as if it were several examples, so mistakes on defaulters are
   penalized more heavily during training. No new data is created.
2. Random undersampling: randomly discard majority-class (non-default)
   examples until the two classes are balanced. Simple, but throws away
   real information.
3. SMOTE (Synthetic Minority Oversampling Technique): creates new,
   synthetic minority-class examples by interpolating between real
   minority-class examples that are near each other in feature space,
   rather than just duplicating existing ones.

None of these techniques touches the TEST set. Resampling or reweighting is
only ever applied to the training data; evaluating on a resampled test set
would give a falsely optimistic picture of real-world performance, since
the real world does not arrive pre-balanced.
"""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score, recall_score, precision_score
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

RANDOM_STATE = 42


def make_logreg(class_weight=None):
    """Logistic regression needs its input features on comparable scales to
    converge properly and to make its coefficients comparable to each other.
    Bill amounts run into the tens of thousands of NT dollars while the
    PAY_1..PAY_6 status codes run from -2 to 8, so features are standardized
    (mean 0, standard deviation 1) inside the pipeline before fitting."""
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000, class_weight=class_weight, random_state=RANDOM_STATE),
    )


def get_class_weight_ratio(y_train: pd.Series) -> dict:
    """Weight each class inversely proportional to its frequency, so the
    rarer class (defaults) counts more per example during training."""
    n = len(y_train)
    n_pos = y_train.sum()
    n_neg = n - n_pos
    return {0: n / (2 * n_neg), 1: n / (2 * n_pos)}


def apply_undersampling(X_train, y_train, random_state=RANDOM_STATE):
    rus = RandomUnderSampler(random_state=random_state)
    return rus.fit_resample(X_train, y_train)


def apply_smote(X_train, y_train, random_state=RANDOM_STATE):
    smote = SMOTE(random_state=random_state)
    return smote.fit_resample(X_train, y_train)


def compare_techniques(X_train, y_train, X_test, y_test) -> pd.DataFrame:
    """Trains a plain logistic regression under each of four conditions
    (no treatment, class weighting, undersampling, SMOTE) and reports test-
    set performance, so the choice of technique is made on evidence rather
    than by default habit."""
    results = []

    clf = make_logreg()
    clf.fit(X_train, y_train)
    results.append(_score("No treatment", clf, X_test, y_test))

    clf = make_logreg(class_weight="balanced")
    clf.fit(X_train, y_train)
    results.append(_score("Class weighting", clf, X_test, y_test))

    X_us, y_us = apply_undersampling(X_train, y_train)
    clf = make_logreg()
    clf.fit(X_us, y_us)
    results.append(_score("Random undersampling", clf, X_test, y_test, n_train=len(y_us)))

    X_sm, y_sm = apply_smote(X_train, y_train)
    clf = make_logreg()
    clf.fit(X_sm, y_sm)
    results.append(_score("SMOTE oversampling", clf, X_test, y_test, n_train=len(y_sm)))

    return pd.DataFrame(results)


def _score(name, clf, X_test, y_test, n_train=None) -> dict:
    proba = clf.predict_proba(X_test)[:, 1]
    pred = clf.predict(X_test)
    return {
        "Technique": name,
        "Training rows used": n_train if n_train is not None else "original",
        "ROC-AUC": roc_auc_score(y_test, proba),
        "PR-AUC (average precision)": average_precision_score(y_test, proba),
        "Recall (catches actual defaulters)": recall_score(y_test, pred),
        "Precision (of flagged, how many actually default)": precision_score(y_test, pred),
    }


if __name__ == "__main__":
    import os
    PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
    X_train = pd.read_csv(os.path.join(PROCESSED_DIR, "X_train.csv"))
    X_test = pd.read_csv(os.path.join(PROCESSED_DIR, "X_test.csv"))
    y_train = pd.read_csv(os.path.join(PROCESSED_DIR, "y_train.csv")).squeeze()
    y_test = pd.read_csv(os.path.join(PROCESSED_DIR, "y_test.csv")).squeeze()

    results = compare_techniques(X_train, y_train, X_test, y_test)
    pd.set_option("display.width", 120)
    print(results.to_string(index=False))
