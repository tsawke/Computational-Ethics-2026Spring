# Assignment II Evaluation and Comparison

This document applies the assignment rubric exactly as stated in the PDFs:

- `Identify potential bias`: 2 points
- `Train model`: 2 points
- `Demographic parity`: 4 points
- `Equalized odds`: 4 points
- `Equalized opportunity`: 4 points
- `Conditional statistical parity`: 4 points

Scoring mode: `Rubric + risk`.

- The score below is the estimated `content score / 20`.
- Submission-format problems are listed separately as `risk` and are **not** folded into the `20` content points.
- Evidence priority is `code and generated outputs > report text > folder structure`.

## Overall Ranking

| Rank | Submission | Content score | Summary |
| --- | --- | ---: | --- |
| 1 | `submission` | `20.0 / 20` | Strongest content submission under the rubric and also the safest package overall, provided the PDF is regenerated from the updated report. |
| 2 | `check_user1` | `19.5 / 20` | Still one of the strongest content submissions, but it carries a high format risk because `report.pdf` is missing. |
| 3 | `check_user2` | `16.5 / 20` | Solid on the first three metrics, but CSP is materially weaker, the saved prediction output is less aligned with the assignment wording, and the submission structure is non-standard. |

## Rubric Notes

- `Equalized odds` is only treated as fully correct when both `TPR` and `FPR` are computed and analyzed.
- `Conditional statistical parity` is only treated as fully correct when it explicitly conditions on `L = <age, foreign_worker>` and produces a coherent comparative fairness result, not only disconnected per-condition tables.
- Reasonable engineering choices such as weighting or aggregation are allowed, but they still lose some credit when they materially move away from the assignment's direct formulation.

## 1. `submission`

### Score Breakdown

| Part | Max | Score | Notes |
| --- | ---: | ---: | --- |
| Identify potential bias | 2 | 2.0 | Good column typing, good imbalance analysis, and clear harm framing. |
| Train model | 2 | 2.0 | Correct `Y`, correct exclusion of `personal_status_and_sex`, saved predictions, and clear preprocessing/model description. |
| Demographic parity | 4 | 4.0 | Correct metric, complete group coverage, and proper pairwise summary with `A95` retained as undefined. |
| Equalized odds | 4 | 4.0 | Correct `TPR/FPR` treatment, complete group coverage, and sound pairwise synthesis. |
| Equalized opportunity | 4 | 4.0 | Correct, complete, and clearly analyzed. |
| Conditional statistical parity | 4 | 4.0 | Now conditions on exact `age` and `foreign_worker`, keeps full group coverage, provides pairwise synthesis, and explicitly explains sparse-support limits. |
| **Total** | **20** | **20.0** |  |

### Main Strengths

- Uses `german.data` as the main data source and remaps the target correctly in `submission/project/assignment2_bias_assessment.py:102-115`.
- Excludes `personal_status_and_sex` and `credit_risk` from `X` before training in `submission/project/assignment2_bias_assessment.py:552-554`.
- Keeps the assignment-defined five sensitive groups throughout the fairness tables, including `A95` as zero-support/undefined where appropriate: `submission/project/assignment2_bias_assessment.py:51-52`, `161-206`, `265-285`, `288-311`, `315-385`, `417-498`.
- Preserves the requested prediction output format by saving `credit_risk_pred` and `credit_risk_pred_label` back onto the test dataset: `submission/project/assignment2_bias_assessment.py:569-578`.
- Upgrades CSP to exact `age` plus `foreign_worker`, which is materially closer to the assignment statement than the prior binned-age version: `submission/project/assignment2_bias_assessment.py:388-498`.
- Produces all major result files and gives a strong narrative report, especially on harms, metric comparison, and dataset imbalance.

### Main Deductions

- No direct content deductions remain under the stated rubric after the latest revision.
- The remaining issue is methodological caution rather than rubric non-compliance: exact-age CSP is sparse and therefore noisier, but the code and report now surface that limitation clearly instead of hiding it: `submission/project/assignment2_bias_assessment.py:224-283`, `441-498`, `submission/report.md:275-283`, `308-312`, `392-400`.

### Risk

- `Moderate` sync risk.
- The package structure is correct and includes both `project` and `report.pdf`, but `report.md` and regenerated CSVs have been updated after the last visible `report.pdf` build. If the final submission uses the current PDF without regenerating it, the delivered report may lag behind the latest code and Markdown analysis.

## 2. `check_user1`

### Score Breakdown

| Part | Max | Score | Notes |
| --- | ---: | ---: | --- |
| Identify potential bias | 2 | 2.0 | Strong coverage of column types, sensitive-group sizes, imbalance, and harms. |
| Train model | 2 | 2.0 | Correct `Y`, correct `X`, saved predictions, and reasonable preprocessing/model choices. |
| Demographic parity | 4 | 4.0 | Complete group-level and pairwise treatment, including `A95` as zero-support/NA. |
| Equalized odds | 4 | 4.0 | Strongest implementation among the three; handles both `TPR` and `FPR` cleanly. |
| Equalized opportunity | 4 | 4.0 | Complete and well aligned with the rubric. |
| Conditional statistical parity | 4 | 3.5 | Best CSP implementation of the three; conditions on exact `age` and `foreign_worker`, but still relies on a weighted aggregation choice rather than a single canonical formula. |
| **Total** | **20** | **19.5** |  |

### Main Strengths

- The report clearly states the correct modeling setup: `check_user1/report.md:8-17`.
- The model excludes `personal_status_and_sex` and `credit_risk` from `X`: `check_user1/project/src/preprocessing.py:55-67`.
- CSP keeps the legitimate factors as exact `age` and `foreign_worker`, which is the closest implementation to the assignment statement among the three: `check_user1/project/src/preprocessing.py:48-50`, `check_user1/project/src/fairness_metrics.py:161-280`.
- `A95` is explicitly retained in group order and shown as zero-support/NA where appropriate: `check_user1/project/src/fairness_metrics.py:18-29`, `59-83`, and `check_user1/report.md:53-60`, `118-124`.
- The generated outputs are complete and well organized under `check_user1/project/outputs/`.

### Main Deductions

- CSP still depends on an engineered aggregation rule across many `age x foreign_worker` strata, including a pairwise common-support weighted average: `check_user1/report.md:15-17`, `136-144`, `check_user1/project/src/fairness_metrics.py:214-280`, `283-360`.
- This is a reasonable and strong choice, but it is still an implementation decision rather than a uniquely specified assignment formula, so I would keep a small deduction.

### Risk

- `High` format risk.
- The required `report.pdf` is missing. At the top level of `check_user1`, only `report.md` is present.

## 3. `check_user2`

### Score Breakdown

| Part | Max | Score | Notes |
| --- | ---: | ---: | --- |
| Identify potential bias | 2 | 1.5 | Reasonable overall, but the age analysis is simplified into `<25` / `>=25`, which is noticeably coarser than the assignment's original `age` feature. |
| Train model | 2 | 1.5 | Correct `Y` and correct exclusion of `personal_status_and_sex`, but the saved prediction file does not follow the requested `credit_risk_pred`-on-test-dataset form closely. |
| Demographic parity | 4 | 4.0 | Correct and complete, with `A95` preserved as zero-support/NA. |
| Equalized odds | 4 | 4.0 | Correct `TPR/FPR` implementation and report coverage. |
| Equalized opportunity | 4 | 4.0 | Correct and complete. |
| Conditional statistical parity | 4 | 1.5 | Conditions only on `age_group` plus `foreign_worker`, and the output/report stay at per-condition CSP tables instead of producing one coherent overall CSP comparison across groups. |
| **Total** | **20** | **16.5** |  |

### Main Strengths

- Uses `german.data` and validates the dataset shape: `check_user2/main.py:57-64`.
- Excludes `personal_status_and_sex` and `credit_risk` from `X`: `check_user2/main.py:146-149`.
- Keeps `A95` in the fairness group list and reports it as zero-support/NA where needed: `check_user2/main.py:51-54`, `204-231`.
- The first three fairness metrics are implemented cleanly and summarized clearly.

### Main Deductions

- `age` is collapsed into a binary `age_group` of `<25` vs `>=25`: `check_user2/main.py:54`, `67-70`. This is much coarser than `L = <age, foreign_worker>`.
- The saved prediction file uses `predicted_label` rather than the requested `credit_risk_pred`, and it is not written back as the requested testing-dataset-style output: `check_user2/main.py:188-201`, `335-342`.
- CSP is reported as four separate condition-level results rather than one integrated group-level metric plus one integrated pairwise synthesis: `check_user2/main.py:314-327`.
- The report mirrors this fragmented CSP treatment by listing Condition 1 through Condition 4 separately rather than giving a single overall CSP comparison across the five groups.

### Risk

- `High` format risk.
- The submission does not follow the requested package structure closely: it has `main.py`, `report.pdf`, and `outputs/` at the top level rather than a standard `project` folder containing the runnable project.

## Cross-Submission Comparison

### Best Content

- `submission` is now the strongest content submission.
- After the latest revision, it satisfies the full rubric cleanly: it keeps `A95` in the fairness framework, preserves the requested prediction output, and implements CSP with exact `age` and `foreign_worker` while also explaining support-related instability.

### Safest Package

- `submission` is still the safest package structurally, but it should regenerate `report.pdf` before final hand-in.
- Under the current `Rubric + risk` evaluation mode, it is the best overall submission.

### Main Differentiators

- `A95` handling:
  - `submission`: retained consistently as zero-support/NA.
  - `check_user1`: retained consistently as zero-support/NA.
  - `check_user2`: retained consistently as zero-support/NA.
- CSP quality:
  - `submission`: strongest overall because it now combines exact-age CSP, complete group coverage, support-aware explanation, and the most polished overall package.
  - `check_user1`: still strong.
  - `check_user2`: materially weaker because it stays fragmented by condition and uses a coarse age grouping.
- Submission compliance:
  - `submission`: best.
  - `check_user1`: missing `report.pdf`.
  - `check_user2`: non-standard project structure.

## Final Recommendation

- If you are ranking by `content only`, use:
  1. `submission`
  2. `check_user1`
  3. `check_user2`

- If the instructor enforces `submission-format compliance` strictly, then `submission` is also the clearest overall winner because it matches the required package structure much better than the other two.
