# Assignment II Strict Evaluation

Date: `2026-04-10`

Scoring mode: `Rubric + risk`

- Content score is reported separately as `/20`.
- Submission-format risk is listed separately and is not folded into the `/20`.
- Evidence priority used here is `code and generated outputs > report text > folder structure`.

## Current-Workspace Clarification

As of `2026-04-10`, the current workspace contains `report.pdf` for all three folders:

- `submission/report.pdf`
- `check_user1/report.pdf`
- `check_user2/report.pdf`

So any earlier note that one of the three currently "lacks report.pdf" does not match the artifacts that exist in this workspace now.

## Overall Result

| Rank | Folder | Content score | Risk | Short conclusion |
| --- | --- | ---: | --- | --- |
| 1 | `submission` | `19.5 / 20` | Low | Strongest overall package in the current workspace. |
| 2 | `check_user1` | `19.5 / 20` | Low | Content is almost tied for first; slightly less polished in explanation packaging. |
| 3 | `check_user2` | `16.5 / 20` | High | First three metrics are solid, but CSP is materially weaker and the package structure is non-standard. |

## 1. `submission`

### Score breakdown

| Part | Max | Score | Reason |
| --- | ---: | ---: | --- |
| Identify potential bias | 2 | 2.0 | Column typing is correct and the report clearly analyzes `personal_status_and_sex`, `age`, and `foreign_worker`, including imbalance and harms. |
| Train model | 2 | 2.0 | Uses `Y = credit_risk`, excludes `personal_status_and_sex` and `credit_risk` from `X`, trains a model, and saves test predictions with analysis fields. |
| Demographic parity | 4 | 4.0 | Has group-level rates, pairwise difference/ratio summary, correct implementation, and clear interpretation. |
| Equalized odds | 4 | 4.0 | Covers both `TPR` and `FPR`, gives pairwise synthesis, and explains why the main gap matters. |
| Equalized opportunity | 4 | 4.0 | Complete and correct. |
| Conditional statistical parity | 4 | 3.5 | Correctly conditions on exact `L = <age, foreign_worker>`, but the final CSP summary still depends on weighted aggregation across strata, so under the strict rule this is a justified approximation rather than a fully aligned implementation. |
| **Total** | **20** | **19.5** |  |

### Main deductions

1. `CSP` loses `0.5` because the script aggregates exact-stratum rates into one summary with stratum-size weighting, so it is not a literal one-row-per-`(A, L)` presentation.

### Main strengths

1. Keeps `A95` in sensitive-group and fairness outputs as zero-support / `NaN` instead of silently dropping it.
2. Saves a strong testing-dataset-style prediction file, including `credit_risk_pred`.
3. The report explicitly explains sparse-support instability in exact-age `CSP`, which is good methodological reporting.

### Risk

`Low`. Current workspace includes both `report.pdf` and a standard `project` directory.

## 2. `check_user1`

### Score breakdown

| Part | Max | Score | Reason |
| --- | ---: | ---: | --- |
| Identify potential bias | 2 | 2.0 | Column types, group sizes, imbalance, and possible harms are all present. |
| Train model | 2 | 2.0 | Uses the correct label, excludes `personal_status_and_sex` from `X`, trains and saves test predictions, and explains preprocessing/model choice. |
| Demographic parity | 4 | 4.0 | Complete group-level and pairwise treatment, including `A95`. |
| Equalized odds | 4 | 4.0 | Correctly computes both `TPR` and `FPR`; pairwise summaries are present and interpretable. |
| Equalized opportunity | 4 | 4.0 | Complete and correct. |
| Conditional statistical parity | 4 | 3.5 | Conditions on exact `age` and `foreign_worker` and provides a unified comparative result, but still relies on weighted aggregation over observed strata, so under the strict rule it remains an approximation. |
| **Total** | **20** | **19.5** |  |

### Main deductions

1. `CSP` loses `0.5` for the same reason as `submission`: exact `L` is used, but the final comparable summary is built through weighted aggregation across many strata.

### Main strengths

1. `A95` is retained consistently as a zero-support group.
2. `CSP` is much stronger than a simple per-condition table because it produces one overall group-level summary and one overall pairwise synthesis.
3. The report does real analysis instead of just listing numbers, especially for `A91`, `A94`, and the imbalance link.

### Risk

`Low`. Current workspace includes both `report.pdf` and a standard `project` directory.

## 3. `check_user2`

### Score breakdown

| Part | Max | Score | Reason |
| --- | ---: | ---: | --- |
| Identify potential bias | 2 | 1.5 | Basic column typing and harms are present, but the age analysis is simplified into `<25` / `>=25`, which is materially coarser than the original `age` feature. |
| Train model | 2 | 1.5 | Uses the correct target and excludes `personal_status_and_sex`, but the saved prediction output is not written back in the stronger testing-dataset style and omits `credit_risk_pred`. |
| Demographic parity | 4 | 4.0 | Correct and complete. |
| Equalized odds | 4 | 4.0 | Correctly covers both `TPR` and `FPR` and explains the `A94` false-positive issue. |
| Equalized opportunity | 4 | 4.0 | Correct and complete. |
| Conditional statistical parity | 4 | 1.5 | Uses `age_group` instead of exact `age`, and the output/report stay at condition-by-condition tables rather than one integrated overall CSP comparison. |
| **Total** | **20** | **16.5** |  |

### Main deductions

1. `CSP` is the main weakness: it conditions on `age_group` instead of exact `age`.
2. `CSP` remains fragmented into separate conditions instead of one unified group-level synthesis plus one unified pairwise synthesis.
3. The prediction output is usable, but weaker than the better two submissions because it only stores `actual_label` / `predicted_label` with sensitive fields and not a fuller test-dataset-style result table.

### Main strengths

1. The first three fairness metrics are implemented cleanly.
2. `A95` is explicitly retained as zero-support / undefined rather than being omitted.
3. The report contains real discussion of harms, data imbalance, and metric disagreement.

### Risk

`High`. The folder does not follow the standard `project` submission structure; it keeps `main.py`, `report.pdf`, and `outputs/` directly at the top level.

## Cross-submission comparison

### Best content

`submission` and `check_user1` are essentially tied on content under this strict rubric. I still place `submission` first because it is the clearest current package overall: the narrative around `CSP` support limits is more explicit, and the saved prediction/result packaging is slightly easier to audit.

### Biggest differentiator

The real separation is `CSP` quality:

- `submission`: exact `age` + `foreign_worker`, unified summary, but weighted approximation.
- `check_user1`: exact `age` + `foreign_worker`, unified summary, but weighted approximation.
- `check_user2`: binned `age_group` + `foreign_worker`, and still fragmented by condition.

### Recommended ranking

1. `submission`
2. `check_user1`
3. `check_user2`

If you want the strictest possible interpretation of your latest `CSP` note, the first two are a near-tie at `19.5 / 20`, and the third remains clearly behind.
