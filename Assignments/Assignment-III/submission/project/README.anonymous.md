# CE - Assignment-III - Bias Mitigation Project

**Name:** ***

**Student ID:** ***

**Date:** 2026.05.06

## Files

- `baseline_model.py`: prediction model with bias retained for the before-mitigation test
- `mitigated_model.py`: counterfactual augmentation and post-processing mitigation model
- `bias_evaluation.py`: demographic parity, equalized opportunity, and regression-error summaries
- `run_assignment3.py`: full executable pipeline
- `results/`: generated tables and prediction files
- `figures/`: generated dataset and before/after bias plots
- `models/`: generated serialized model files

## Rubric Mapping

- Biased prediction model: `baseline_model.py`
- Bias test before mitigation: `bias_evaluation.py` plus `results/bias_*_before_after.csv`
- Bias-mitigated model: `mitigated_model.py`
- Bias test after mitigation: same evaluation code, reported under the `mitigated` rows
- Written report: `../report.md` and `../report.pdf`

## Run

From this `project` folder:

```powershell
python run_assignment3.py
```

The script expects `train.csv`, `test.csv`, and `sample_submission.csv` to be in the Assignment-III folder, two levels above this project directory. Different paths can be supplied with:

```powershell
python run_assignment3.py --train-path path\to\train.csv --test-path path\to\test.csv
```

## Output

Important generated files:

- `results/dataset_sensitive_summary.csv`
- `results/bias_group_metrics_before_after.csv`
- `results/bias_summary_before_after.csv`
- `results/validation_model_performance.csv`
- `results/validation_predictions_before_after.csv`
- `results/test_predictions_before_after.csv`
- `results/submission.csv`
- `../submission.csv`
- `../report.md`
- `../report.pdf`
- `models/baseline_biased_model.joblib`
- `models/mitigated_model.joblib`

## Main Assumptions

- The task is treated as wage-income regression.
- `occ` and `ind` are categorical code columns, not numeric magnitude features.
- `gender` and `race` are retained in the feature table as required.
- A high-wage favorable outcome is defined by the training-set 75th percentile, which is used for demographic parity and equalized opportunity checks.
- The mitigation method uses counterfactual sensitive-attribute expansion and then a conservative group-mean shift correction.
