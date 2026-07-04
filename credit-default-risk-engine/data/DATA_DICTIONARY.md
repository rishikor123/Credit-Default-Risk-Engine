# Data Dictionary: UCI Default of Credit Card Clients Dataset

This document explains, in plain language, every column in the raw dataset. If you have never worked
with credit data before, read this before looking at any code, because nothing in the model will make
sense without understanding what these numbers represent.

## Where this data comes from

This is a real dataset released by the UCI Machine Learning Repository, a long standing public archive
of datasets used for research and teaching, maintained since the 1980s. It contains records for 30,000
actual credit card customers of a bank in Taiwan, covering their account activity from April 2005
through September 2005, and whether each customer defaulted on their payment in October 2005. A
customer counts as a default if they failed to make the minimum required payment on their credit card
bill. This is not a simulated or invented dataset. It is 30,000 real people's real account histories,
anonymized (no names, no account numbers beyond a meaningless row identifier).

## The columns

**ID**: A row number with no meaning beyond identifying the record. It is dropped before any modeling
because it carries no real information about the customer, it is just an index.

**LIMIT_BAL**: The customer's total credit limit, in New Taiwan dollars, including both their own credit
line and any supplementary family credit line attached to the same account. This tells you how much the
bank was willing to lend this person, which is itself a signal of how creditworthy the bank judged them
to be when the account was opened.

**SEX**: The customer's sex, coded as 1 for male and 2 for female. This field is a protected
characteristic under fair lending law and is deliberately excluded from the model itself. It is kept
aside and used only in the fairness testing stage, to check whether the model's predictions end up
treating one group differently than another, even though the model never sees this field directly.

**EDUCATION**: The customer's education level, coded as 1 for graduate school, 2 for university, 3 for
high school, and 4 for others, with some records containing undocumented codes of 0, 5, or 6 that appear
to be data entry artifacts from the original bank system. These undocumented codes are recoded into the
"others" category during cleaning rather than dropped, so no real customer records are lost. Like SEX,
this field is excluded from the model and reserved for fairness testing only.

**MARRIAGE**: Marital status, coded as 1 for married, 2 for single, and 3 for other, with a small number
of records containing an undocumented code of 0 that is recoded into "other" during cleaning. Also
excluded from the model and reserved for fairness testing.

**AGE**: The customer's age in years at the time the data was collected. Age receives special treatment
in this project. Some credit scoring systems do use age as a predictive input, and doing so is not
automatically illegal in every jurisdiction, but because age is explicitly named as a protected
characteristic under the U.S. Equal Credit Opportunity Act, this project treats it the same way as SEX,
EDUCATION, and MARRIAGE: excluded from the features the model is trained on, and used only afterward to
test whether the model's outcomes differ by age group.

**PAY_1 through PAY_6** (labeled PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6 in the raw file; renamed to
PAY_1 through PAY_6 during cleaning for consistency): The customer's repayment status in each of the six
months covered by the data, from the most recent month back to six months prior. This is the single most
important category of information in the entire dataset. Each value tells you how late the customer was
that month: a value of -2 or -1 means the account was paid in full or ahead of schedule, 0 means the
minimum payment was made on time, and a positive number tells you how many months late the payment was,
so a value of 2 means the payment was two months overdue. Reading across these six columns for one
customer shows you their actual repayment behavior trend over half a year, not just a single snapshot,
which is exactly the kind of trend data a real bank underwriting system relies on most heavily.

**BILL_AMT1 through BILL_AMT6**: The customer's bill statement balance in each of the same six months,
in New Taiwan dollars. This is how much the customer owed on their statement that month, before that
month's payment was applied.

**PAY_AMT1 through PAY_AMT6**: The amount the customer actually paid toward their bill in each of the
same six months. Comparing PAY_AMT to the prior month's BILL_AMT tells you what fraction of the bill the
customer actually paid off each month, which is one of the engineered features built from this data (see
`src/data_prep.py`).

**default.payment.next.month** (renamed to DEFAULT during cleaning): The target variable. A value of 1
means this customer failed to make their required payment the following month (October 2005) and is
therefore counted as a default. A value of 0 means they paid as required. Out of 30,000 customers, 22.12
percent defaulted, which is the real, unmodified default rate in this dataset, not an assumption or
estimate.

## Why the demographic fields are set aside instead of deleted

A natural first instinct might be to simply delete SEX, EDUCATION, MARRIAGE, and AGE from the dataset
entirely, on the theory that if the model never sees them, there is nothing to worry about. This project
deliberately does not do that, for an important reason explained fully in the README and the model card:
a model can end up producing different outcomes for different demographic groups even when it was never
shown those group labels directly, if other variables it was trained on happen to be correlated with
group membership. The only way to catch that is to keep the demographic fields available, separately
from the model's inputs, specifically so they can be used afterward to audit the model's predictions.
That audit is the fairness testing stage of this project, and it would be impossible to do honestly if
the demographic data had simply been thrown away.
