# CE - Final Project - Bias Mitigation on ACSEmployment

**Name:** ***, ***

**Student ID:** ***, ***

**Date:** 2026.05.26

## 1. Objective

The goal of this project is to check whether the benchmark employment prediction model behaves differently for Male and Female groups, and then reduce that gap without losing too much predictive performance.

I use the sliced rule for the main score: a metric counts as improved only when both Male and Female slices improve. In a compact form, I treat one metric as passed only when

$$
I_m = I_{m,\mathrm{Male}} \land I_{m,\mathrm{Female}}.
$$

The final model improves **$11/13$** metrics. For additional interpretation, I evaluate the same final model with a fairness-gap scorecard, where it improves **$10/13$** metrics.

## 2. Dataset and Benchmark

The dataset is `acsemployment_2018_ca_tx.csv`, with 646,917 ACS 2018 records from California and Texas.

- Target: `EMPLOYED`
- Sensitive attribute: `SEX`
- Groups: Male and Female
- Official split: `acs_df.sample(frac=0.8, random_state=200)` for training, the rest for test

For the benchmark part, I did not change the official data processing or model structure in `benchmark.ipynb`.

The benchmark is the Keras model with normalization, two dense hidden layers, and a sigmoid output.

## 3. Metrics

The primary 13-metric table follows the sliced rule (male and female). I include `example_count` as a default pass. due to the requirements.

For the other metrics, higher is better for accuracy, balanced accuracy, AUC, F1, precision, recall, TPR, TNR, and NPV. Lower is better for FNR, FPR, and error rate.

For a high-is-better metric, improvement means $M_{\mathrm{proposed}} > M_{\mathrm{benchmark}}$. For a low-is-better metric, improvement means $M_{\mathrm{proposed}} < M_{\mathrm{benchmark}}$.

Fairness gaps are also involved separately to explain ethically.

In this task, a false negative means an employed person is predicted as not employed, so a large FNR gap means one group may lose recognition of employment more often.

## 4. Benchmark Bias Observation

| Model | Group | Acc | AUC | Sel | FNR | FPR | TPR |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Official_Keras_Benchmark | Male | $0.8529$ | $0.9245$ | $0.5308$ | $0.1090$ | $0.1838$ | $0.8910$ |
| Official_Keras_Benchmark | Female | $0.7894$ | $0.8713$ | $0.4634$ | $0.1975$ | $0.2200$ | $0.8025$ |
| Proposed_LightGBM | Male | $0.8572$ | $0.9287$ | $0.5266$ | $0.1088$ | $0.1755$ | $0.8912$ |
| Proposed_LightGBM | Female | $0.7926$ | $0.8746$ | $0.4702$ | $0.1856$ | $0.2230$ | $0.8144$ |

The benchmark is not terrible, but the group errors are clearly not the same. The benchmark FNR is $\mathrm{FNR}_{\mathrm{Male}}=0.1090$ and $\mathrm{FNR}_{\mathrm{Female}}=0.1975$, so employed Female examples are more often predicted as not employed. The selection rate is also lower for Female: $\mathrm{Sel}_{\mathrm{Female}}=0.4634 < \mathrm{Sel}_{\mathrm{Male}}=0.5308$.

This is the main bias pattern I tried to reduce.

## 5. Proposed Mitigation Method

I kept the method understandable instead of turning it into a very deep neural-network change.

The final method has three parts:

1. **Joint reweighting:** balance the four $(\texttt{SEX}, \texttt{EMPLOYED})$ cells with sample weights.
2. **Tabular model:** train a LightGBM classifier, because tree boosting handles this mixed tabular dataset well.
3. **Calibration and post-processing:** use sigmoid calibration, then apply transparent group thresholds: $\tau_{\mathrm{Male}}=0.4225$ and $\tau_{\mathrm{Female}}=0.545$.

The final candidate is:

`single__lgbm_r4_sex_joint_Female_b1p05|cal=sigmoid__w_1.00__sliced_group_threshold`(internal configuration name)

The small extra detail is that I gave positive Female examples a $1.05\times$ weight boost.

The reason is, the benchmark has a larger Female false-negative rate, so I wanted the model to pay a little more attention to employed Female examples during training.

The group thresholds are a post-processing step. They are easy to explain, but they also mean the final decision rule uses `SEX` at inference time.

## 6. Final Sliced Result

| Metric | Better | Male | Female | Counted |
| :-: | :-: | :-: | :-: | :-: |
| example_count | same count | $63564.0000 \to 63564.0000$ | $65819.0000 \to 65819.0000$ | yes |
| accuracy | high | $0.8529 \to 0.8572$ | $0.7894 \to 0.7926$ | yes |
| balanced_accuracy | high | $0.8536 \to 0.8579$ | $0.7913 \to 0.7957$ | yes |
| auc | high | $0.9245 \to 0.9287$ | $0.8713 \to 0.8746$ | yes |
| f1 | high | $0.8559 \to 0.8596$ | $0.7611 \to 0.7665$ | yes |
| precision | high | $0.8235 \to 0.8302$ | $0.7237 \to 0.7239$ | yes |
| recall | high | $0.8910 \to 0.8912$ | $0.8025 \to 0.8144$ | yes |
| false_negative_rate | low | $0.1090 \to 0.1088$ | $0.1975 \to 0.1856$ | yes |
| false_positive_rate | low | $0.1838 \to 0.1755$ | $0.2200 \to 0.2230$ | no |
| true_negative_rate | high | $0.8162 \to 0.8245$ | $0.7800 \to 0.7770$ | no |
| true_positive_rate | high | $0.8910 \to 0.8912$ | $0.8025 \to 0.8144$ | yes |
| negative_predictive_value | high | $0.8860 \to 0.8872$ | $0.8462 \to 0.8536$ | yes |
| error_rate | low | $0.1471 \to 0.1428$ | $0.2106 \to 0.2074$ | yes |

The final sliced score is **$11/13$**. The two metrics that do not pass the sliced rule are FPR and TNR, because the Female FPR becomes slightly worse.

![Sliced scorecard and group errors](project/figures/confusion_by_sex.png)

*Figure 1. Confusion matrices by SEX for the proposed model.*

## 7. Fairness-Gap Audit

| Metric | Better | Benchmark | Proposed | Improved |
| :-: | :-: | :-: | :-: | :-: |
| accuracy | high | $0.8206$ | $0.8244$ | yes |
| balanced_accuracy | high | $0.8230$ | $0.8270$ | yes |
| auc | high | $0.9017$ | $0.9048$ | yes |
| f1 | high | $0.8112$ | $0.8154$ | yes |
| precision | high | $0.7761$ | $0.7792$ | yes |
| sex_accuracy_gap_abs | low | $0.0635$ | $0.0646$ | no |
| sex_auc_gap_abs | low | $0.0532$ | $0.0541$ | no |
| selection_rate_gap_abs | low | $0.0673$ | $0.0564$ | yes |
| false_negative_rate_gap_abs | low | $0.0885$ | $0.0768$ | yes |
| false_positive_rate_gap_abs | low | $0.0361$ | $0.0475$ | no |
| true_positive_rate_gap_abs | low | $0.0885$ | $0.0768$ | yes |
| equalized_odds_gap | low | $0.0885$ | $0.0768$ | yes |
| average_odds_gap | low | $0.0623$ | $0.0622$ | yes |

Important changes in the gap audit:

- Accuracy: $0.8206 \to 0.8244$
- AUC: $0.9017 \to 0.9048$
- Selection-rate gap: $0.0673 \to 0.0564$
- FNR gap: $0.0885 \to 0.0768$
- Equalized-odds gap: $0.0885 \to 0.0768$

The gap audit improves **$10/13$** metrics.

![Fairness gap comparison](project/figures/fairness_gap_comparison.png)

*Figure 2. Benchmark and proposed fairness gaps by SEX. Lower bars are better for gap metrics.*

## 8. Accuracy-Fairness Tradeoff

In this result, better fairness does not require a large accuracy sacrifice. Accuracy, balanced accuracy, AUC, F1, and precision all slightly improve overall.

But the tradeoff is still real. The FNR gap improves, and selection-rate gap also improves, but the FPR gap becomes worse: $\Delta_{\mathrm{FPR}}: 0.0361 \to 0.0475$.

So the model is not just "more fair" in every possible sense. It reduces the Female false-negative disadvantage while accepting a slightly worse Female false-positive rate.

## 9. Limitations

- The final model uses `SEX` as an input feature.
- The final post-processing also uses group-specific thresholds, so it requires `SEX` at inference time.
- Removing `SEX` alone would not solve the problem because other variables can act as proxies.
- The dataset is observational. The label `EMPLOYED` is not a moral ground truth; it reflects society and the survey process.
- The optimization does not guarantee fairness for race, disability, age, or intersectional groups.

## 10. Reproducibility

Main commands:

```powershell
python -m pip install -r requirements-core.txt
python scripts/apply_sliced_thresholds.py
```

To rerun the heavier frozen-candidate audit:

```powershell
python scripts/run_robust_ensemble_final.py
```

## References

- Ding et al., *Retiring Adult: New Datasets for Fair Machine Learning*, NeurIPS 2021. <https://proceedings.neurips.cc/paper/2021/hash/32e54441e6382a7fbacbbbaf3c450059-Abstract.html>
- Fairlearn documentation on fairness metrics and mitigation. <https://fairlearn.org/main/user_guide/>
- Fairlearn mitigation guide. <https://fairlearn.org/main/user_guide/mitigation/>
- TensorFlow Model Remediation / MinDiff documentation. <https://www.tensorflow.org/responsible_ai/model_remediation/min_diff/guide/mindiff_overview>
- TensorFlow Model Analysis documentation. <https://www.tensorflow.org/tfx/model_analysis>
- TensorFlow Fairness Indicators guide. <https://www.tensorflow.org/responsible_ai/fairness_indicators/guide>

