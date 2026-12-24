# CS340 Final Project 详细介绍与 Presentation Guide

这份文档是 presentation 前快速理解项目用的。它不是正式 report，而是帮助你把项目讲清楚：项目做了什么、rubric 怎么给分、方法为什么合理、结果怎么看，以及 TA 可能会问什么。

---

## 0. 一句话总结

这个 project 在 `ACSEmployment 2018 CA/TX` 数据集上做 employment prediction 的 bias mitigation。

任务是预测一个人是否就业：

- target: `EMPLOYED`
- sensitive attribute: `SEX`
- groups: Male / Female

我们先保持官方 Keras benchmark 不变，然后分析 Male/Female 两个 group 的错误差异，最后提出一个新的 mitigation pipeline：

```text
joint (SEX, EMPLOYED) reweighting
+ LightGBM
+ sigmoid calibration
+ group-specific thresholds
```

最终结果：

```text
sliced main score: 11 / 13 metrics improved
fairness-gap audit: 10 / 13 metrics improved
```

最短 pre 口径：

> The final model improves 11 of 13 sliced metrics and reduces the Female false-negative disadvantage, but fairness is still a tradeoff because the FPR gap becomes worse and the method uses SEX.

---

## 1. 项目任务是什么

数据集是 `acsemployment_2018_ca_tx.csv`，来自 2018 American Community Survey，只使用 California 和 Texas，一共 `646,917` 条记录。

每条记录描述一个人，包含年龄、教育、婚姻、残障、公民身份、迁移、性别、种族等特征。我们要预测这个人是否 `EMPLOYED`。

这个项目不是只看 accuracy，而是要看模型是否对不同性别 group 有不同错误模式。

核心问题是：

> 如果两个 group 的真实就业情况相同，模型是否更容易对某一个 group 犯错？

---

## 2. Benchmark 是什么

官方给了 `benchmark.ipynb`，里面是一个 Keras neural network。

我们保留官方 benchmark 的：

- data processing
- official train/test split
- model structure
- prediction pipeline

官方 split 是：

```python
acs_train_df = acs_df.sample(frac=0.8, random_state=200)
acs_test_df = acs_df.drop(acs_train_df.index)
```

benchmark model 大致结构：

```text
Normalization
Dense(64), ReLU
Dense(32), ReLU
Dense(1), sigmoid
```

保留 benchmark 不变很重要，因为 final comparison 才公平。

---

## 3. Rubric 怎么给分

项目总分 30 分：

| Part | Points | 要求 | 我们怎么满足 |
| --- | ---: | --- | --- |
| Dataset and Benchmark | 5 | 跑官方 benchmark，分析 benchmark bias | 保留官方 benchmark，分析 Male/Female metrics |
| Experiment and Report | 10 | 设计自己的 mitigation 方法，不能只是调 hyperparameter | 使用 reweighting + LightGBM + calibration + thresholds |
| Performance | 5 | 看 13 个 metrics 里有多少超过 benchmark | final sliced score 是 11/13 |
| Presentation | 10 | 讲清 plan、design、result、pros/cons | 已准备 slides 和这份 guide |

Performance 档位：

| Level | Improved metrics | Points |
| --- | ---: | ---: |
| Lv1 | >= 2 | 1 |
| Lv2 | >= 4 | 2 |
| Lv3 | >= 6 | 3 |
| Lv4 | >= 8 | 4 |
| Lv5 | >= 10 | 5 |

我们是 `11 / 13`，所以 performance 是 Lv5。

---

## 4. Sliced rule 是什么

TA 最新提示的重点是：

> 一个 metric 必须 Male slice 和 Female slice 都 improved，才算这个 metric improved。

也就是：

$$
I_m = I_{m,\mathrm{Male}} \land I_{m,\mathrm{Female}}
$$

通俗理解：

- Male 变好，Female 也变好：这个 metric 才算 improved
- 只要其中一边没变好：这个 metric 不算 improved

比如 `accuracy`：

```text
Male:   0.8529 -> 0.8572  improved
Female: 0.7894 -> 0.7926  improved
```

所以 `accuracy` 算 improved。

再比如 `false_positive_rate`：

```text
Male:   0.1838 -> 0.1755  improved
Female: 0.2200 -> 0.2230  not improved
```

所以 `false_positive_rate` 不算 improved。

---

## 5. 是否有自定义指标

主评分没有使用自定义指标。

主评分用的是 sliced 13 metrics：

| Metric | Direction | 含义 |
| --- | --- | --- |
| `example_count` | same | 测试样本数，相同即可 |
| `accuracy` | high | 预测正确比例 |
| `balanced_accuracy` | high | 正负类平衡后的 accuracy |
| `auc` | high | score 区分正负类的能力 |
| `f1` | high | precision 和 recall 的综合 |
| `precision` | high | 预测 employed 的人中有多少是真的 |
| `recall` | high | 真实 employed 的人中有多少被找出 |
| `false_negative_rate` | low | 真实 employed 却被预测为 not employed 的比例 |
| `false_positive_rate` | low | 真实 not employed 却被预测为 employed 的比例 |
| `true_negative_rate` | high | 真实 not employed 且预测正确的比例 |
| `true_positive_rate` | high | 真实 employed 且预测正确的比例 |
| `negative_predictive_value` | high | 预测 not employed 的人中有多少是真的 |
| `error_rate` | low | 错误率 |

额外的 `fairness-gap audit` 是辅助分析，不是主评分，也不是 bonus。它用于解释 Male/Female gap 是否变小。

---

## 6. Benchmark 发现了什么 bias

benchmark group metrics：

| Group | Accuracy | AUC | Selection Rate | FNR | FPR | TPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Male | 0.8529 | 0.9245 | 0.5308 | 0.1090 | 0.1838 | 0.8910 |
| Female | 0.7894 | 0.8713 | 0.4634 | 0.1975 | 0.2200 | 0.8025 |

最重要的问题是 Female FNR 更高：

```text
Male FNR   = 0.1090
Female FNR = 0.1975
```

FNR 是 false negative rate。在本项目里，false negative 表示：

> 真实是 employed，但模型预测成 not employed。

所以 benchmark 的问题可以这样讲：

> Employed Female examples are more often missed by the benchmark model.

Female selection rate 也更低：

```text
Male selection rate   = 0.5308
Female selection rate = 0.4634
```

这说明 benchmark 更少把 Female 预测为 employed。

---

## 7. Final method 怎么实现

### 7.1 Joint reweighting

我们按 `(SEX, EMPLOYED)` 分成 4 个 cell：

```text
Male, not employed
Male, employed
Female, not employed
Female, employed
```

然后给训练样本加权，让模型训练时更平衡地看到不同 group-label combination。

因为 benchmark 的 Female FNR 明显更高，所以还给 positive Female examples 一个轻微 boost：

```text
female_positive_boost = 1.05
```

### 7.2 LightGBM

LightGBM 是 gradient boosting decision tree 模型，适合 tabular data。

它适合本项目的原因：

- ACS 是表格数据
- 支持 sample weights
- 对 mixed tabular features 表现稳定
- 比较容易解释和复现

### 7.3 Sigmoid calibration

LightGBM 输出 raw score。这个 score 可以排序，但不一定是可靠概率。

sigmoid calibration 做的是：

```text
raw LightGBM score -> calibrated score
```

这样后面用 threshold 做 0/1 decision 时更稳定。

### 7.4 Group-specific thresholds

最终 thresholds：

```text
Male threshold   = 0.4225
Female threshold = 0.5450
```

也就是：

```text
Male:   score >= 0.4225 -> employed
Female: score >= 0.5450 -> employed
```

这是一个 post-processing 方法。它合理且常见，但需要 `SEX` at inference time，所以我们把它写成 limitation。

---

## 8. Final evaluation

### 8.1 Sliced main score

主评分文件：

```text
results/comparison_13_metrics.csv
```

最终：

```text
11 / 13 improved
```

没有通过的两个：

```text
false_positive_rate
true_negative_rate
```

原因是 Female FPR 稍微变差：

```text
Female FPR: 0.2200 -> 0.2230
```

### 8.2 Fairness-gap audit

gap audit 文件：

```text
results/gap_comparison_13_metrics.csv
```

它不是主评分，只是辅助解释 fairness。

最终：

```text
10 / 13 improved
```

重点结果：

```text
Accuracy:           0.8206 -> 0.8244
AUC:                0.9017 -> 0.9048
Selection-rate gap: 0.0673 -> 0.0564
FNR gap:            0.0885 -> 0.0768
Equalized-odds gap: 0.0885 -> 0.0768
FPR gap:            0.0361 -> 0.0475
```

结论：

> The model reduces the Female false-negative disadvantage, but it is not perfectly fair because the FPR gap becomes worse.

---

## 9. Submission 文件结构

最终提交包：

```text
***-***-FinalProject.zip
```

requirements 要求 zip 里至少有：

```text
project.zip
written report PDF
```

当前项目中重要文件：

| File/Folder | 用途 |
| --- | --- |
| `benchmark.ipynb` | 官方 benchmark notebook |
| `src/data.py` | 数据加载和 official split |
| `src/metrics.py` | 指标、group metrics、gap audit、sliced comparison |
| `src/mitigation.py` | reweighting 和候选模型逻辑 |
| `src/figures.py` | 生成 report 中使用的图片 |
| `scripts/apply_sliced_thresholds.py` | 应用最终 thresholds 并刷新结果 |
| `scripts/run_robust_ensemble_final.py` | 复现 frozen candidate audit 和 final outputs |
| `scripts/run_official_tf_benchmark.py` | 重新跑官方 TensorFlow benchmark |
| `results/` | 最终指标和预测结果 |
| `figures/` | report 图片 |

不放在 submission 里的内容：

```text
Project/archived/robust_ensemble_search
Project/archived/baseline_runner.py
Project/archived/run_all.py
```

这些是搜索记录或旧辅助 runner，不是当前最终提交的必要运行链。

---

## 10. 复现命令

在项目目录下：

```powershell
cd D:\workspace\Computational-Ethics-2026Spring\Project\submission\project
conda activate ce
python scripts/apply_sliced_thresholds.py
```

如果要跑更重的 frozen candidate audit：

```powershell
python scripts/run_robust_ensemble_final.py
```

如果要重新编译 Beamer slides：

```powershell
D:\workspace\Computational-Ethics-2026Spring\Project\submission\compile_beamer_ce.bat
```

---

## 11. Presentation 推荐话术

Opening:

> My project studies bias mitigation on the ACSEmployment dataset. The task is to predict whether a person is employed, and the sensitive attribute is SEX.

Benchmark bias:

> The benchmark has reasonable overall performance, but the group errors are not balanced. Female FNR is about 0.1975, while Male FNR is about 0.1090.

Method:

> My method combines joint reweighting, LightGBM, sigmoid calibration, and group-specific thresholds.

Result:

> The final model improves 11 out of 13 sliced metrics. The fairness-gap audit improves 10 out of 13 metrics.

Tradeoff:

> The model reduces the Female false-negative disadvantage, but the FPR gap becomes worse, so I do not claim perfect fairness.

Closing:

> For real deployment, I would evaluate more sensitive attributes and review whether using SEX and group thresholds is legally and ethically acceptable.

---

## 12. 可能被问的问题

### Q1: gap audit 是不是新指标？

答：

> It includes extra gap-based fairness metrics, but I use them only for interpretation. The main performance score follows the sliced 13 metrics.

### Q2: 为什么使用 group thresholds？

答：

> It is a standard post-processing fairness method. It is transparent and useful for group-specific errors, but it requires SEX at inference time, so I report it as a limitation.

### Q3: 为什么不用 MinDiff 作为 final method？

答：

> MinDiff is useful as an example, but LightGBM with reweighting is more suitable for this large tabular dataset and easier to explain.

### Q4: 为什么 FPR gap 变差还说模型更好？

答：

> I do not claim perfect fairness. The model improves 11 of 13 sliced metrics and reduces the Female false-negative disadvantage, but FPR gap is a real tradeoff.

### Q5: baseline_runner.py 是什么？

答：

> It was an older helper for TensorFlow benchmark and MinDiff experiments. The current submission uses `run_official_tf_benchmark.py` for benchmark reproduction and saved official benchmark predictions, so `baseline_runner.py` is archived outside submission.

---

## 13. 必须记住的数字

```text
Dataset rows: 646,917
Target: EMPLOYED
Sensitive attribute: SEX

Benchmark FNR:
Male   = 0.1090
Female = 0.1975

Final thresholds:
Male   = 0.4225
Female = 0.5450

Sliced main score:
11 / 13

Fairness-gap audit:
10 / 13

Accuracy:
0.8206 -> 0.8244

AUC:
0.9017 -> 0.9048

FNR gap:
0.0885 -> 0.0768

FPR gap:
0.0361 -> 0.0475
```

