# CE - Assignment-II - Bias Assessment Report

**Name:** ***

**Student ID:** ***

**Date:** 2026.04.10

## 1. Objective

The goal of this project is to check whether a credit risk prediction model shows bias on the German Credit dataset.

The question is basically this: which groups may receive worse outcomes, in what way, and how large the gap is under different fairness definitions.

In this task, the harm is clear enough. If one group is less likely to get a favorable prediction, or if the model makes worse errors on that group, then that group is in a weaker position.

## 2. Dataset Overview

I used the original raw dataset `german.data` as the main source. I did not use `german_credit_data.csv` for the main analysis.

The raw file has 1000 samples and 21 columns:

- 20 feature columns
- 1 target column: `credit_risk`

The original target is:

- $1 = \text{good credit}$
- $2 = \text{bad credit}$

For training and fairness evaluation, I remapped the target as:

$$
y =
\begin{cases}
1, & \text{if } \texttt{credit\_risk} = 1 \\
0, & \text{if } \texttt{credit\_risk} = 2
\end{cases}
$$

So the positive class is the favorable outcome.

The sensitive attributes in this assignment are:

- `personal_status_and_sex`
- `age`
- `foreign_worker`

## 3. Column Type Analysis

The dataset is a mix of coded categorical columns and numerical columns.

After checking the raw file, I divided the columns into four basic types:

- Binary: `telephone`, `foreign_worker`
- Multi-categorical: `status_of_existing_checking_account`, `credit_history`, `purpose`, `savings_account_bonds`, `present_employment_since`, `personal_status_and_sex`, `other_debtors_guarantors`, `property`, `other_installment_plans`, `housing`, `job`
- Continuous / numerical: `duration`, `credit_amount`, `installment_rate_in_percentage_of_disposable_income`, `present_residence_since`, `age`, `number_of_existing_credits_at_this_bank`, `number_of_people_being_liable_to_provide_maintenance_for`
- Target: `credit_risk`

I treated `number_of_people_being_liable_to_provide_maintenance_for` as numerical because it is a count variable, even though this file only shows two observed values.

The full result is in `submission/project/results/column_types.csv`.

## 4. Sensitive Group Composition and Balance

We first need to look at the group sizes, because imbalance in the data may already inject part of the bias into the model.

### `personal_status_and_sex`

The assignment defines five categories for this sensitive feature, so I kept all five in the summary:

- `A91`: 50 samples (5.0%)
- `A92`: 310 samples (31.0%)
- `A93`: 548 samples (54.8%)
- `A94`: 92 samples (9.2%)
- `A95`: 0 samples (0.0%)

So `A95` is an assignment-defined category, but it is unobserved in this copy of `german.data`.

This feature is clearly imbalanced. `A93` is the majority group, while `A91` is very small.

### `age`

Since age is continuous, I used age bins only for this descriptive balance summary:

- `19-25`: 190 samples (19.0%)
- `26-35`: 398 samples (39.8%)
- `36-50`: 299 samples (29.9%)
- `51+`: 113 samples (11.3%)

This is also not balanced. The `26-35` group is much larger than `51+`.

### `foreign_worker`

- `A201` (yes): 963 samples (96.3%)
- `A202` (no): 37 samples (3.7%)

This one is extremely imbalanced.

The original label distribution is also different across `personal_status_and_sex` groups. The good-credit rates are:

- `A91`: 60.0%
- `A92`: 64.8%
- `A93`: 73.4%
- `A94`: 72.8%
- `A95`: N/A (no samples)

So the data is not only imbalanced in group size, but also different in outcome distribution.

The full summary is in `submission/project/results/sensitive_group_summary.csv`.

## 5. Model Choice and Preprocessing

I used logistic regression as the baseline model.

The reason is straightforward. The assignment focuses on fairness assessment, not on maximizing accuracy. So a simple and readable baseline is enough here.

My preprocessing choices are:

- use `german.data` as the input
- use the remapped target $y$
- exclude `personal_status_and_sex` from $X$, as required by the assignment
- exclude `credit_risk` from $X$
- keep the remaining columns
- one-hot encode categorical columns
- standardize numerical columns
- use an 80/20 train-test split with stratification on $y$

The test accuracy of this baseline model is `0.7000`.

## 6. Plain Explanation of the Four Fairness Metrics

### Demographic Parity

This checks how often each group receives a positive prediction. In this task, it is the predicted good-credit rate for each `personal_status_and_sex` group.

$$
P(\hat{Y} = 1 \mid A = a)
$$

### Equalized Odds

This checks whether groups have similar true positive rates and false positive rates at the same time. So it looks at both correct positive decisions and wrong positive decisions.

$$
P(\hat{Y} = 1 \mid A = a, Y = 1), \qquad P(\hat{Y} = 1 \mid A = a, Y = 0)
$$

### Equalized Opportunity

This only looks at the true positive rate. In other words, among applicants who are truly in the good-credit class, how often does the model correctly predict good credit for each group.

$$
P(\hat{Y} = 1 \mid A = a, Y = 1)
$$

### Conditional Statistical Parity

This compares positive prediction rates after conditioning on legitimate factors. The assignment gives:

$$
L = \langle \text{age}, \text{foreign\_worker} \rangle
$$

So the conditional form is:

$$
P(\hat{Y} = 1 \mid A = a, L = \ell)
$$

## 7. Results and Interpretation

All fairness tables below keep the assignment-defined five categories `A91`-`A95`.

In this dataset, `A95` has zero samples in both the full file and the test split, so its fairness indicators are undefined. I still keep `A95` in the tables as `N/A`, and I exclude pairwise comparisons involving `A95` from the min/max summaries.

### 7.1 Demographic Parity

The predicted positive rates are:

| Group | Rate |
| --- | ---: |
| A91 | 0.3750 |
| A92 | 0.6833 |
| A93 | 0.7143 |
| A94 | 0.9000 |
| A95 | N/A |

Summary:

- smallest difference: `0.0310`
- largest difference: `0.5250`
- smallest ratio: `0.4167`
- largest ratio: `0.9567`

The main gap is between `A91` and `A94`. `A91` receives far fewer favorable predictions, while `A94` receives the most.

### 7.2 Equalized Opportunity

The true positive rates are:

| Group | TPR |
| --- | ---: |
| A91 | 0.6667 |
| A92 | 0.7500 |
| A93 | 0.7976 |
| A94 | 0.9231 |
| A95 | N/A |

Summary:

- smallest difference: `0.0476`
- largest difference: `0.2564`
- smallest ratio: `0.7222`
- largest ratio: `0.9403`

So even among truly good-credit applicants, `A91` is still the weakest group and `A94` is still the strongest.

### 7.3 Equalized Odds

The per-group rates are:

| Group | TPR | FPR |
| --- | ---: | ---: |
| A91 | 0.6667 | 0.2000 |
| A92 | 0.7500 | 0.5500 |
| A93 | 0.7976 | 0.4643 |
| A94 | 0.9231 | 0.8571 |
| A95 | N/A | N/A |

For equalized odds, I summarized each pair by using the larger one of the TPR/FPR gaps as the pairwise difference, and the smaller one of the TPR/FPR ratios as the pairwise ratio:

$$
d_{EO}(i, j) = \max \left( |TPR_i - TPR_j|,\ |FPR_i - FPR_j| \right)
$$

$$
r_{EO}(i, j) = \min \left( \frac{\min(TPR_i, TPR_j)}{\max(TPR_i, TPR_j)},\ \frac{\min(FPR_i, FPR_j)}{\max(FPR_i, FPR_j)} \right)
$$

Summary:

- smallest difference: `0.0857`
- largest difference: `0.6571`
- smallest ratio: `0.2333`
- largest ratio: `0.8442`

This is still the strongest stable fairness violation among the four metrics. The worst pair is `A91` versus `A94`, mainly because the false positive rate gap is very large.

### 7.4 Conditional Statistical Parity

For CSP, I now condition on the exact legitimate factors required by the assignment:

$$
L = \langle \text{age}, \text{foreign\_worker} \rangle
$$

The weighted conditional selection rates are:

| Group | Rate |
| --- | ---: |
| A91 | 0.2500 |
| A92 | 0.7046 |
| A93 | 0.6974 |
| A94 | 0.8846 |
| A95 | N/A |

Summary:

- smallest difference: `0.0000`
- largest difference: `0.7812`
- smallest ratio: `0.0000`
- largest ratio: `1.0000`

The exact-age CSP result still shows disparity, but it is much noisier than the other metrics because conditioning on exact `age` creates many sparse strata.

The summary numbers should therefore be read together with support:

- the smallest difference (`0.0000`) and largest ratio (`1.0000`) come from `A91` versus `A94`, but that pair shares only `1` exact `(age, foreign_worker)` stratum with only `2` `A91` samples and `1` `A94` sample inside the common support
- the largest difference (`0.7812`) and smallest ratio (`0.0000`) come from `A91` versus `A92`, but that pair shares only `3` exact strata with `3` `A91` samples and `4` `A92` samples inside the common support
- the most stable close pair is `A92` versus `A93`, whose CSP gap is only `0.0261` while sharing `22` exact strata and `53` versus `62` samples in their common support

So the pairwise CSP extremes are informative, but they are much less stable than the other three fairness summaries.

## 8. Which Groups Seem Disadvantaged

The most disadvantaged observed group is `A91`.

This group has:

- the lowest predicted positive rate under demographic parity
- the lowest true positive rate under equalized opportunity
- the worst gap against `A94` under equalized odds
- the lowest weighted rate under conditional statistical parity

The most advantaged observed group is `A94`, since it has the highest favorable outcome in all four group-level tables.

`A92` and `A93` are relatively close in the demographic parity, equalized opportunity, and exact-age CSP results. Their CSP pairwise difference is only `0.0261`, and unlike the more extreme CSP pairs, this comparison is based on much broader overlap (`22` shared exact strata and `53` versus `62` samples in common support).

`A95` cannot be evaluated because this dataset contains no `A95` samples.

## 9. Comparison Across Different Fairness Notions

The four metrics still tell a broadly similar story, but the strength and stability of the signal differ.

- Demographic parity, equalized opportunity, and equalized odds all consistently point to `A91` as the weakest observed group and `A94` as the strongest.
- Equalized odds remains the clearest stable sign of unfairness because it combines disparity in both TPR and FPR.
- Exact-age CSP also keeps `A91` lowest and `A94` highest in the group-level weighted rates, but its pairwise extremes are much more sensitive to sparse overlaps in exact `(age, foreign_worker)` strata.
- The group-level CSP table and the pairwise CSP table answer slightly different questions: the group-level values average over each group's observed strata, while the pairwise values compare only the exact strata that both groups share.
- `A92` and `A93` remain the closest pair across most of the results.

So the overall conclusion is not tied to only one fairness definition. The model disparity is visible under several notions, but exact-age CSP needs more caution in interpretation because the conditioning structure is much sparser.

## 10. Relation Between Fairness Findings and Dataset Imbalance

The imbalance in the data and the fairness results are related.

First, `personal_status_and_sex` is already imbalanced. `A93` has 548 samples, while `A91` has only 50 and `A95` has 0. In the test split, `A91` has only 8 cases, so its estimate is less stable.

Second, `foreign_worker` is highly imbalanced. There are only 37 samples in `A202`, so conditioning on this attribute is informative, but still limited.

Third, the original good-credit rates are already different across `personal_status_and_sex` groups. This means the unfairness does not start only after modeling. Part of it is already in the data.

Fourth, exact-age CSP is especially sensitive to sparsity. In the test split, `A91` appears in only 7 exact `(age, foreign_worker)` strata, so some CSP pairwise comparisons rely on very little overlap.

In short, dataset imbalance is likely one reason for the observed bias, but it is probably not the whole reason.

## 11. Ambiguities and Solution

### Target Remapping

The raw target uses $1 = \text{good}$ and $2 = \text{bad}$. I converted it to:

$$
y =
\begin{cases}
1, & \text{good credit} \\
0, & \text{bad credit}
\end{cases}
$$

This makes the favorable outcome the positive class for fairness metrics.

### Assignment-Defined Group Set

The assignment explicitly lists five `personal_status_and_sex` categories, so I keep all of `A91`-`A95` in the sensitive-group and fairness tables.

Because `A95` is absent from this copy of `german.data`, its count is `0` and its fairness indicators are reported as `N/A`. Pairwise summaries ignore the undefined comparisons that involve `A95`.

### Ratio Definition

For all pairwise fairness ratios, I used:

$$
\text{ratio}(i, j) = \frac{\min(v_i, v_j)}{\max(v_i, v_j)}
$$

So every ratio stays in $[0, 1]$.

### Pairwise Synthesis for Equalized Odds

The assignment asks for pairwise difference and ratio summaries, but equalized odds gives two per-pair quantities, one for TPR and one for FPR. I therefore synthesized them as:

$$
d_{EO}(i, j) = \max \left( |TPR_i - TPR_j|,\ |FPR_i - FPR_j| \right)
$$

$$
r_{EO}(i, j) = \min \left( \frac{\min(TPR_i, TPR_j)}{\max(TPR_i, TPR_j)},\ \frac{\min(FPR_i, FPR_j)}{\max(FPR_i, FPR_j)} \right)
$$

This makes the pairwise equalized-odds summary conservative.

### CSP with Exact `age` and `foreign_worker`

The assignment defines the legitimate factors as:

$$
L = \langle \text{age}, \text{foreign\_worker} \rangle
$$

So I implemented CSP using the raw `age` values together with `foreign_worker`, rather than binning age.

To turn many exact strata into one per-group summary, I:

- compute the selection rate inside each exact `(age, foreign_worker, personal_status_and_sex)` stratum
- compare groups only on shared exact strata for pairwise CSP
- aggregate stratum-level rates with overall stratum-size weighting

This keeps the legitimate-factor definition unchanged, but it also makes CSP more sensitive to data sparsity.

### Interpreting CSP Summaries

For exact-age CSP, the group-level table and the pairwise table use related but not identical comparison spaces:

- the group-level CSP value for one group is a weighted average over the exact strata where that group appears
- the pairwise CSP value for two groups is computed only on the exact strata that both groups share

So a group can look consistently disadvantaged in the group-level CSP table, while one specific pair can still look artificially close if their exact shared support is very small.

## 12. Conclusion

Overall, the model does show noticeable group disparity on this dataset.

Across the three most stable metrics, `A91` is consistently the weakest observed group and `A94` is consistently the strongest. Exact-age CSP points in the same direction at the group level, but its pairwise values are noisier because the conditioning strata are sparse. Since the data itself is also imbalanced, part of the bias is already present before training, and the model does not remove it.
