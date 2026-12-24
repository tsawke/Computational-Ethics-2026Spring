# CE - Assignment-III - Bias Mitigation Report

**Name:** ***

**Student ID:** ***

**Date:** 2026.05.06

## 1. Objective

The goal of this assignment is to build a wage-income prediction model, then test and reduce its bias on two sensitive attributes:

- `gender`
- `race`

The target column is `incwage`, so I treated the main prediction task as regression. For the fairness part, I converted the regression output into a favorable-outcome indicator:

$$
Y_{high}=1 \quad \text{if} \quad \texttt{incwage} \geq 55000.
$$

The threshold 55000 is the 75th percentile of the training-set wage. In this report, a favorable prediction means that the model predicts a person into this high-wage group.

The question I focused on is:

> If the model predicts wage directly from the original data, do some gender or race groups receive high-wage predictions much less often? If yes, can I reduce that gap without making the wage model useless?

## 2. Dataset Overview

The training file has 157,776 rows and the test file has 60,336 rows. The target variable is quite skewed:

| Statistic | `incwage` |
| --- | ---: |
| mean | 45,126.89 |
| median | 35,000 |
| 75% | 55,000 |
| 95% | 107,930 |
| max | 1,259,999 |

This skew matters because a few very high wages can pull the average far away from the typical case.

### Gender

| Gender | Count | Share | Mean wage | High-wage rate |
| --- | ---: | ---: | ---: | ---: |
| Female | 56,006 | 35.5% | 28,517 | 11.0% |
| Male | 101,770 | 64.5% | 54,268 | 34.3% |

### Race

| Race | Count | Share | Mean wage | High-wage rate |
| --- | ---: | ---: | ---: | ---: |
| Asian | 10,199 | 6.5% | 42,554 | 24.8% |
| Black | 12,482 | 7.9% | 32,493 | 13.6% |
| Other | 17,936 | 11.4% | 29,548 | 10.4% |
| White | 117,159 | 74.3% | 49,082 | 29.8% |

So the dataset is not only imbalanced in group size. The label distribution is also different across groups. This is exactly the kind of situation where a model can look technically reasonable while still reproducing biased social patterns.

The generated dataset summaries are saved in `project/results/dataset_sensitive_summary.csv`.

![Dataset gender bias](project/figures/dataset_gender_bias.png)

![Dataset race bias](project/figures/dataset_race_bias.png)

## 3. Feature Engineering and Experiment Setup

The assignment explicitly says that `gender` and `race` must be retained during feature engineering, so I kept both attributes in the model input.

I used these feature groups:

- Categorical: `gender`, `race`, `marst`, `sch`, `empstat`, `occ`, `ind`, `union`, `region`
- Numerical: `age`, `annhrs`, `uhrswork`, `wkswork1`

I treated `occ` and `ind` as categorical code columns. Their values are codes, not real numeric magnitudes, so using them as ordinary continuous numbers would be misleading.

For validation, I used an 80/20 split of the training data with random seed 42. I stratified by the high-wage indicator so that the validation set has a similar high-wage share. After validation, the final test submission is produced by refitting the models on the full training data.

## 4. Prediction Model

The baseline wage model uses:

- `TargetEncoder` for categorical variables
- `StandardScaler` for numerical variables
- `HistGradientBoostingRegressor`
- a log transform on the wage target

The target transformation is:

$$
z=\log(1+\texttt{incwage}).
$$

I used this because wage income has a long right tail. The model is trained in log-wage space, and predictions are transformed back into wage units for evaluation and submission.

This direct baseline is my "prediction model with bias exists" part of the assignment.

## 5. Bias Metrics

I used two fairness metrics from Assignment-II style evaluation.

### Demographic Parity

Demographic parity checks whether different groups receive favorable predictions at similar rates:

$$
P(\hat{Y}_{high}=1 \mid A=a).
$$

Here, $\hat{Y}_{high}=1$ means the predicted wage is at least 55000.

### Equalized Opportunity

Equalized opportunity checks whether truly high-wage people are recognized at similar rates across groups:

$$
P(\hat{Y}_{high}=1 \mid A=a, Y_{high}=1).
$$

I evaluated both metrics for:

- `gender`
- `race`
- `gender / race`

The intersection `gender / race` is not required as a separate sensitive attribute, but I included it because some disparities become clearer when the two attributes are combined.

## 6. Bias Before Mitigation

Validation performance of the direct baseline:

| Model | MAE | RMSE | $R^2$ |
| --- | ---: | ---: | ---: |
| Baseline biased | 15,298.61 | 37,918.48 | 0.4039 |

Bias summary before mitigation:

| Attribute | DP gap | DP ratio | EO gap | EO ratio | Predicted mean wage gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| gender | 0.2468 | 0.1899 | 0.3282 | 0.5106 | 21,029 |
| race | 0.1989 | 0.2209 | 0.2504 | 0.6190 | 17,149 |
| gender / race | 0.3418 | 0.0551 | 0.4626 | 0.3429 | 31,190 |

The gender gap is very visible. The baseline predicts high wage for only 5.8% of female validation samples, but for 30.5% of male validation samples.

| Gender | Predicted high-wage rate | TPR among truly high-wage people |
| --- | ---: | ---: |
| Female | 0.0578 | 0.3425 |
| Male | 0.3046 | 0.6707 |

The race result also shows disparity. `Other` and `Black` receive much lower high-wage prediction rates than `White` and `Asian`.

| Race | Predicted high-wage rate | TPR among truly high-wage people |
| --- | ---: | ---: |
| Asian | 0.2250 | 0.6572 |
| Black | 0.0885 | 0.4488 |
| Other | 0.0564 | 0.4068 |
| White | 0.2552 | 0.6401 |

So the baseline is useful for wage prediction, but it clearly carries group disparity.

## 7. Bias Mitigation Method

I used a two-part mitigation method.

### 7.1 Counterfactual Sensitive-Attribute Augmentation

For each training sample, I generated counterfactual copies with all observed gender and race combinations:

$$
(x_i, g_i, r_i, y_i)
\rightarrow
\{(x_i, g, r, y_i): g \in G,\ r \in R\}.
$$

In this dataset:

$$
G=\{\text{Female},\text{Male}\},
\quad
R=\{\text{Asian},\text{Black},\text{Other},\text{White}\}.
$$

The non-sensitive features and wage label stay the same. The point is to tell the model that changing only `gender` or `race` should not automatically change the wage prediction.

This does not remove `gender` or `race` from the feature table. They are still retained, but their direct shortcut effect is weakened.

### 7.2 Conservative Group-Mean Shift Correction

After training the augmented model, I applied a light post-processing correction. For each sensitive attribute value, I measured how far that group's average training prediction was from the global average prediction. Then I adjusted the prediction by:

$$
\tilde{y}_i
=
\hat{y}_i
-
\lambda \cdot
\frac{1}{|S|}
\sum_{s \in S}
\left(
\bar{\hat{y}}_{s=a_i}
-
\bar{\hat{y}}
\right),
$$

where:

$$
S=\{\texttt{gender},\texttt{race}\},
\qquad
\lambda=0.45.
$$

I kept $\lambda$ below 1 because full equalization would be too aggressive. The dataset itself has real distribution differences, and the goal here is mitigation, not pretending every group distribution is identical.

## 8. Bias After Mitigation

Validation performance after mitigation:

| Model | MAE | RMSE | $R^2$ |
| --- | ---: | ---: | ---: |
| Baseline biased | 15,298.61 | 37,918.48 | 0.4039 |
| Mitigated | 15,995.28 | 38,766.63 | 0.3769 |

The MAE increases by about 697, or around 4.6%. That is a real cost, but it is not a collapse of the model.

Bias comparison:

| Attribute | Metric | Baseline | Mitigated | Change |
| --- | --- | ---: | ---: | ---: |
| gender | DP gap | 0.2468 | 0.1507 | -38.9% |
| gender | EO gap | 0.3282 | 0.0434 | -86.8% |
| gender | Predicted mean wage gap | 21,029 | 12,913 | -38.6% |
| race | DP gap | 0.1989 | 0.1639 | -17.6% |
| race | EO gap | 0.2504 | 0.1796 | -28.3% |
| race | Predicted mean wage gap | 17,149 | 11,629 | -32.2% |
| gender / race | DP gap | 0.3418 | 0.2355 | -31.1% |
| gender / race | EO gap | 0.4626 | 0.2106 | -54.5% |
| gender / race | Predicted mean wage gap | 31,190 | 19,216 | -38.4% |

The strongest improvement is for gender equalized opportunity. The gap drops from 0.3282 to 0.0434.

The gender high-wage prediction rates become less extreme:

| Gender | Baseline predicted high-wage rate | Mitigated predicted high-wage rate |
| --- | ---: | ---: |
| Female | 0.0578 | 0.1082 |
| Male | 0.3046 | 0.2589 |

For race, the mitigation is weaker but still helpful:

| Race | Baseline predicted high-wage rate | Mitigated predicted high-wage rate |
| --- | ---: | ---: |
| Asian | 0.2250 | 0.2448 |
| Black | 0.0885 | 0.1219 |
| Other | 0.0564 | 0.0809 |
| White | 0.2552 | 0.2305 |

The mitigated model does not erase all disparity. But it makes the model less dependent on sensitive-group shortcuts, especially for gender.

![Before after gender bias](project/figures/before_after_gender_bias.png)

![Before after race bias](project/figures/before_after_race_bias.png)

## 9. Advantages and Limitations

The main advantage of my method is that it is easy to explain. If changing only `gender` or `race` changes the model output too much, that is suspicious. Counterfactual augmentation directly pushes against that behavior.

Another advantage is that it follows the assignment rule: `gender` and `race` are retained in the feature table.

There are also limitations.

First, the method assumes the wage label should stay fixed under a counterfactual change of gender or race. I think this is ethically reasonable for mitigation, but statistically it is still an assumption.

Second, this method mainly weakens direct sensitive-attribute dependence. It cannot fully remove proxy bias from variables like occupation, industry, working hours, education, or region.

Third, the post-processing correction improves group gaps, but it can reduce calibration and individual-level accuracy. This is visible in the MAE increase.

So I would not say the final model is fair. I would say it is less biased than the direct baseline under the metrics I measured.

## 10. Ambiguities and My Choices

### Regression versus fairness classification

The assignment is a wage prediction problem, so the model should predict a wage amount. But demographic parity and equalized opportunity are easier to define with a favorable outcome. I therefore kept the model as regression and only thresholded the output for fairness evaluation.

### High-wage threshold

I used the training-set 75th percentile, 55000, as the high-wage threshold. This avoids choosing a completely arbitrary number after seeing the validation result.

### Why include the intersection group

The required sensitive attributes are `gender` and `race`. I still included `gender / race` as an extra diagnostic because a model can look less biased on single attributes while still having a worse gap for combined groups.

### Why not simply remove `gender` and `race`

The assignment says these two attributes must be retained. Also, simply removing them would not remove proxy information from features like occupation or education. My method keeps the columns but tries to reduce their direct shortcut role.

## 11. Generated Files

The code and outputs are in `submission/project`.

Important files:

- `baseline_model.py`: baseline model with bias
- `mitigated_model.py`: bias-mitigated model
- `bias_evaluation.py`: demographic parity and equalized-opportunity evaluation
- `run_assignment3.py`: executable end-to-end pipeline
- `project/results/dataset_sensitive_summary.csv`
- `project/results/bias_group_metrics_before_after.csv`
- `project/results/bias_summary_before_after.csv`
- `project/results/validation_model_performance.csv`
- `project/results/submission.csv`
- `submission.csv`: top-level copy of the final test prediction file
- `project/models/baseline_biased_model.joblib`
- `project/models/mitigated_model.joblib`

## 12. Conclusion

The original dataset has clear wage imbalance across both `gender` and `race`. A direct model learns this pattern and produces biased high-wage prediction rates.

After counterfactual augmentation and a conservative group-mean correction, the validation MAE becomes slightly worse, but the fairness gaps become smaller. The gender equalized-opportunity gap drops the most, from 0.3282 to 0.0434. Race and intersection gaps also improve, although they are not fully solved.

Overall, the mitigation gives a reasonable trade-off: a small loss in predictive performance for a meaningful reduction in measured bias.
