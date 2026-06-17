# Robust Ensemble Search Branch

This is a fresh protocol-reset branch. It does not promote earlier full-score
search results and does not use official holdout metrics for model selection.

Protocol:

- Outer split follows `benchmark.ipynb`: official train is
  `sample(frac=0.8, random_state=200)`.
- Candidate development uses repeated CV inside the official train split.
- Fold-local comparisons use a Keras benchmark-like MLP trained on that
  fold's training rows and evaluated on that fold's validation rows.
- Ensemble weights, calibration, postprocessing, and thresholds are selected
  from CV validation folds only.
- The official holdout and `official_benchmark_predictions.csv` are read only
  after one candidate is frozen.

Re-run the original search only if a new protocol is explicitly required. The
submitted result is frozen and can be audited/regenerated with
`python scripts/run_robust_ensemble_final.py`.

Original search command:

```bash
python -m pip install lightgbm catboost fairlearn
ROBUST_REPEATS=3 ROBUST_FOLDS=5 python robust_ensemble_search/run_robust_ensemble_search.py
```

Final branch result:

- CV protocol: `5 folds x 3 repeats`
- Candidate rows in robust CV summary: `66`
- Frozen candidate: `single__lgbm_r4_sex_joint_Female_b1p05|cal=sigmoid__w_1.00__global`
- Selected postprocessing: sigmoid calibration plus global threshold `0.5475`
- Post-freeze fixed-candidate CV audit mean/min/std improved count: `8.7333 / 6.0 / 2.0166`
- Final official holdout improved count: `10/13`
- Report and slide were updated to the robust ensemble version.
