# CE - Assignment-II - Submission

**Name:** ***

**Student ID:** ***

**Date:** 2026.04.10

---

This project is based on the original raw dataset `statlog+german+credit+data/german.data`.

## Files

- `assignment2_bias_assessment.py`: main script
- `results/`: generated CSV outputs

Main result files in `results/`:

- `column_types.csv`
- `sensitive_group_summary.csv`
- `demographic_parity.csv`
- `demographic_parity_pairwise.csv`
- `equalized_odds.csv`
- `equalized_odds_pairwise.csv`
- `equalized_opportunity.csv`
- `equalized_opportunity_pairwise.csv`
- `conditional_statistical_parity.csv`
- `conditional_statistical_parity_pairwise.csv`
- `conditional_statistical_parity_strata.csv`
- `fairness_metric_summary.csv`
- `test_predictions.csv`

## Run

```powershell
python assignment2_bias_assessment.py
```

## Environment

This script uses only the following third-party Python packages:

- `numpy==2.3.5`
- `pandas==2.3.3`
- `scikit-learn==1.7.2`

It was checked in the following local environment:

- `Python 3.13.9`
- `Anaconda` distribution

The script also uses Python standard-library modules:

- `itertools`
- `pathlib`

## Main Assumptions

- The raw `german.data` file is the primary dataset.
- $\texttt{credit\_risk} = 1$ is treated as the favorable outcome, so $y = 1$ means good credit.
- `personal_status_and_sex` and `credit_risk` are excluded from model input `X`.
- The assignment-defined `personal_status_and_sex` groups `A91`-`A95` are kept in the fairness tables. `A95` is unobserved in this dataset, so its metrics are reported as undefined.
- Pairwise fairness ratios use $\frac{\min(v_i, v_j)}{\max(v_i, v_j)}$.
- For conditional statistical parity, the legitimate factors are the exact assignment-defined pair $L = \langle \text{age}, \text{foreign\_worker} \rangle$, and the script aggregates exact-stratum rates with stratum-size weighting.
- For exact-age CSP, the pairwise table should be interpreted together with `common_strata_count` and `common_support_sample_count`, because sparse shared strata can make some pairwise extremes unstable.

## Requirements Check

The current implementation is consistent with the assignment requirements summarized from the local assignment notes:

- it uses the original raw dataset `german.data` as the main source
- it remaps the target so that $\texttt{credit\_risk} = 1$ becomes the favorable outcome and $y = 1$ means good credit
- it evaluates fairness with respect to `personal_status_and_sex`
- it excludes `personal_status_and_sex` from the model input `X`
- it uses the assignment-defined legitimate factors $L = \langle \text{age}, \text{foreign\_worker} \rangle$ for conditional statistical parity
- it keeps the implementation simple and student-style, using a standard `OneHotEncoder + StandardScaler + LogisticRegression` pipeline
