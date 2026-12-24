## 一、总分工建议：队友讲“问题、数据、指标、benchmark”，你讲“方法、代码实现、结果、局限”

### 队友 ***：前 5 分钟，负责 baseline 与评估框架

她的任务是把 TA 带入项目：这个项目为什么是计算伦理问题，数据是什么，benchmark 怎么跑，偏差具体在哪里，最终按什么规则判断改进。她对应的代码模块是：

| 模块                                           | 队友负责讲什么                                               | 答辩时重点                                                   |
| ---------------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| `benchmark.ipynb`                              | 原始官方 benchmark、Keras baseline、Fairness Indicators / MinDiff 背景 | 强调没有随意改 benchmark，先复现偏差                         |
| `scripts/run_official_tf_benchmark.py`         | 可复现实验脚本，导出 official benchmark predictions / metrics | `build_official_base_model()`、`compute_metric_bundle()`、CSV 输出 |
| `src/data.py`                                  | 数据读取、特征列、敏感属性、train/test/validation split      | `EMPLOYED` 是 label，`SEX` 是 sensitive attribute            |
| `src/metrics.py` 前半部分                      | 指标定义、confusion matrix、group metrics                    | 为什么用 FNR、FPR、selection rate、equalized odds            |
| `src/metrics.py` 的 `compare_sliced_metrics()` | 13 个 sliced metrics 的规则                                  | 一个指标只有 Male 和 Female 都 improved 才算通过             |

### 队友 ***：后 5 分钟，负责 mitigation、代码实现、结果和伦理局限

你的任务是回答“我们到底怎么改模型，为什么这么改，改完的结果如何，以及这样做有什么伦理风险”。你对应的代码模块是：

| 模块                                   | 你负责讲什么                                                 | 答辩时重点                                                  |
| -------------------------------------- | ------------------------------------------------------------ | ----------------------------------------------------------- |
| `src/mitigation.py`                    | mitigation 主逻辑：joint reweighting、candidate search、threshold search | 这是 TA 最可能追问的核心模块                                |
| `scripts/run_robust_ensemble_final.py` | frozen LightGBM audit、CV audit、最终结果重算                | 说明不是只看一次 test，而是有 frozen candidate / audit 思路 |
| `scripts/apply_sliced_thresholds.py`   | 最终 group thresholds 写入与 scorecard refresh               | `Male=0.4225`，`Female=0.5450`                              |
| `src/figures.py`                       | 结果图生成：gap comparison、confusion matrix、sliced scorecard | 说明图不是手工画的，而是由结果 CSV 生成                     |
| `results/*.csv`                        | 最终 evidence：`comparison_13_metrics.csv`、`gap_comparison_13_metrics.csv` | 11/13 sliced metrics，10/13 gap audit                       |

------

## 二、10 分钟答辩流程，精确到每分钟

### 0:00–5:00 队友 ***

| 时间      | Slide / 内容               | 讲述目标                                                   | 代码模块                               |
| --------- | -------------------------- | ---------------------------------------------------------- | -------------------------------------- |
| 0:00–0:25 | Title                      | 一句话说明任务：ACSEmployment 上的性别公平性偏差缓解       | `benchmark.ipynb`                      |
| 0:25–0:55 | Content / Main question    | 提出主问题：能否降低 Male/Female error gap，同时不牺牲性能 | 全局                                   |
| 0:55–1:50 | Dataset                    | 数据、target、sensitive attribute、split                   | `src/data.py`                          |
| 1:50–2:50 | Benchmark model            | Keras baseline：normalization + dense layers + sigmoid     | `run_official_tf_benchmark.py`         |
| 2:50–4:15 | Benchmark bias observation | 指出 Female FNR 高，selection rate 低                      | `official_benchmark_group_metrics.csv` |
| 4:15–4:50 | Metrics and sliced rule    | 解释 13-metric sliced rule：Male/Female 都提升才算 pass    | `src/metrics.py`                       |
| 4:50–5:00 | Handoff                    | “下面由 *** 解释我们如何缓解这个偏差”                      | 过渡                                   |

### 5:00–10:00 你 ***

| 时间       | Slide / 内容        | 讲述目标                                                     | 代码模块                        |
| ---------- | ------------------- | ------------------------------------------------------------ | ------------------------------- |
| 5:00–6:20  | Mitigation Method   | 三段式方法：joint reweighting + LightGBM + sigmoid calibration + group thresholds | `src/mitigation.py`             |
| 6:20–7:10  | Code-level pipeline | 解释核心函数：`joint_reweighting()`、`sample_weights()`、`compute_metric_bundle()` | `mitigation.py`、`metrics.py`   |
| 7:10–8:20  | Evaluation result   | 11/13 sliced metrics improved；FNR gap、selection gap 下降   | `comparison_13_metrics.csv`     |
| 8:20–9:05  | Tradeoff            | FPR gap 变差，说明不是所有 fairness 指标都同时变好           | `gap_comparison_13_metrics.csv` |
| 9:05–9:40  | Limitations         | 使用 SEX 和 group threshold，部署前需要伦理审查              | `selected_model.csv`            |
| 9:40–10:00 | Closing             | 总结：降低 Female false-negative disadvantage，同时保持 accuracy/AUC | 全局                            |

------

## 三、两人的详细讲稿

下面这个版本可以直接照着练。建议每人都背熟自己的部分，同时知道对方部分的关键词，避免 QA 时断层。

## 队友 *** 讲稿：0:00–5:00

### 0:00–0:25 开场

大家好，我们的项目题目是 **Bias Mitigation on ACSEmployment**。这个项目关注的是一个二分类就业预测任务：给定个人的年龄、教育、家庭关系、残障、迁移、国籍、种族和性别等特征，预测这个人是否 employed。我们主要关注的 sensitive attribute 是 `SEX`，也就是 Male 和 Female 两组。

本项目的核心问题是：**我们能不能在不明显牺牲模型预测性能的情况下，降低 Male 和 Female 之间的错误差异？**

### 0:25–0:55 项目路线

我们的答辩分两部分。第一部分我会介绍数据、benchmark 和我们发现的 bias pattern。第二部分由 *** 介绍 mitigation 方法、代码实现、最终结果和 limitation。

我们最后的主结论是：最终模型在 sliced rule 下提升了 **11/13** 个指标；在 fairness-gap audit 下提升了 **10/13** 个指标。也就是说，模型不仅整体性能略有提升，也减少了我们最关注的 Female false-negative disadvantage。

### 0:55–1:50 数据和任务

数据文件是 `acsemployment_2018_ca_tx.csv`，一共有 **646,917** 条记录，来自 2018 年 California 和 Texas 的 ACS records。Folktables 官方说明中，ACSEmployment 任务就是预测一个人是否 employed，数据来自 US Census / ACS PUMS，并且可以用于公平性 benchmark。([GitHub](https://github.com/socialfoundations/folktables))

代码上，数据相关逻辑主要在 `src/data.py`。这里定义了：

`LABEL_KEY = "EMPLOYED"`，表示我们预测的目标；

`SENSITIVE_ATTRIBUTE_KEY = "SEX"`，表示敏感属性；

`SENSITIVE_ATTRIBUTE_VALUES = {1.0: "Male", 2.0: "Female"}`，把原始数值映射成可读的 group label。

我们沿用官方 split：`acs_df.sample(frac=0.8, random_state=200)` 做 training，剩下的 20% 做 test。为了后续模型选择，代码里还从 training 部分切出了 validation set，并且使用 `SEX x label` 做 stratification，这样 Male/Female 和 label 的比例更稳定。

### 1:50–2:50 Benchmark

Benchmark 部分我们没有重新设计模型，而是尽量保持官方 notebook 的逻辑。对应代码有两个地方：

第一是 `benchmark.ipynb`，它是课堂给出的原始流程；

第二是 `scripts/run_official_tf_benchmark.py`，这是我们为了复现实验写成脚本的版本。

Benchmark 是一个 Keras model：先对输入做 normalization，然后是两个 dense hidden layers，最后用 sigmoid 输出 employment probability。训练后，我们把 test set prediction 导出到 `official_benchmark_predictions.csv`，再用统一的 `compute_metric_bundle()` 计算整体指标、group metrics 和 confusion matrix。

### 2:50–4:15 Benchmark bias observation

Benchmark 并不是完全不能用，它的 overall accuracy 大约是 **0.8206**，AUC 大约是 **0.9017**。但是从 sliced group metrics 看，Male 和 Female 的错误模式明显不同。

最关键的是 false negative rate，也就是一个真实 employed 的人被预测成 not employed 的比例。Benchmark 中：

Male FNR 是 **0.1090**；

Female FNR 是 **0.1975**。

这说明在 employed 的真实样本中，Female 更容易被模型漏判为 not employed。这个差异在伦理上很重要，因为 false negative 可以理解成系统没有识别出一个人的就业状态。

同时，selection rate 也有差异：

Male selection rate 是 **0.5308**；

Female selection rate 是 **0.4634**。

所以我们的 mitigation 主要针对这个 pattern：降低 Female false negative disadvantage，同时尽量保持整体 accuracy、AUC 和 precision。

### 4:15–4:50 指标和 sliced rule

指标计算在 `src/metrics.py`。我们主要看两套评估：

第一套是 **sliced 13 metrics**。这里一个指标只有在 Male 和 Female 两个 slice 上都变好，才算 improved。例如 accuracy 要 Male 和 Female 都比 benchmark 高；FNR 这种 lower-is-better 指标，则要 Male 和 Female 都比 benchmark 低。

第二套是 **fairness-gap audit**，也就是直接比较 group gap，比如 FNR gap、selection-rate gap、equalized-odds gap。这个可以帮助解释伦理意义。

我们把这个规则写在 `compare_sliced_metrics()` 里，所以最终的 11/13 不是人工挑选，而是代码统一计算出来的。

### 4:50–5:00 交接

接下来由 *** 介绍我们具体怎么做 mitigation，以及为什么最终模型会在多数指标上提升。

------

## 你 *** 讲稿：5:00–10:00

### 5:00–6:20 方法总览

我们的 final pipeline 有四个步骤：

**第一，joint reweighting。**
我们按 `(SEX, EMPLOYED)` 四个 group-label cell 计算 sample weights，让每个 cell 在训练中更平衡。因为 benchmark 的主要问题是 employed Female 被漏判更多，所以我们还给 positive Female examples 一个小的额外 boost，最终 boost factor 是 **1.05**。

代码在 `src/mitigation.py` 的 `joint_reweighting()`，它会统计每个 `(SEX, label)` cell 的 count，然后让稀有 cell 得到更高权重。这个方法的好处是比较透明，不是黑箱地改 label，而是改变训练时不同样本的重要性。

**第二，tabular model。**
我们最终用了 LightGBM。原因是这个数据是典型 tabular data，包含很多 categorical-like 数值特征，比如 `SCHL`、`MAR`、`CIT`、`RAC1P`。在代码中，我们把 categorical columns 转成 pandas `category` dtype，再交给 LightGBM。LightGBM 的 sklearn API 本身支持 `sample_weight`，也支持通过 pandas categorical columns 识别 categorical features，这和我们的 reweighting 方案是匹配的。([LightGBM](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMClassifier.html))

**第三，sigmoid calibration。**
在 `run_robust_ensemble_final.py` 里，模型先输出 raw probability，然后用 LogisticRegression 做 sigmoid calibration。这样做是为了让 thresholding 更稳定，因为最后我们会根据 probability score 做 group-specific threshold。

**第四，group thresholds。**
最终 threshold 是：

Male threshold = **0.4225**；

Female threshold = **0.5450**；

global threshold = **0.5**。

这个 post-processing 是 transparent 的：不同 group 使用明确写入配置的 threshold。它改善了我们关注的 FNR / TPR 类指标，但同时也带来一个重要 limitation：最终 decision rule 在 inference time 使用了 `SEX`。

### 6:20–7:10 代码级 pipeline

代码上，核心 pipeline 分成三层。

第一层是 `src/mitigation.py`。
这里有 `joint_reweighting()`，负责 sample weight；`_candidate_specs()`，负责生成模型候选；`_fit_estimator()`，负责按模型类型训练；`_threshold_grid()`，负责搜索 threshold；`run_model_selection()` 和 `evaluate_candidate()` 负责选择和评估候选。

第二层是 `scripts/run_robust_ensemble_final.py`。
这里固定 final candidate，并做 frozen candidate audit。它会用 official training split 做 repeated CV，也就是 5 folds x 3 repeats，然后把每个 fold 的 improved count、signed margin 和主要 metric 写到 `robust_ensemble_frozen_candidate_cv_audit.csv`。这样我们不只是看最终 holdout 上的一个结果，也保留了稳定性审计。

第三层是 `scripts/apply_sliced_thresholds.py`。
这个脚本把最终 threshold 明确写成 `SLICED_THRESHOLDS`，然后调用 `recompute_final_outputs()` 重新生成：

`comparison_13_metrics.csv`；

`gap_comparison_13_metrics.csv`；

`selected_model.csv`；

`final_test_diagnostics.csv`。

所以答辩时如果 TA 问“结果从哪里来”，我们可以直接指向这些 CSV，而不是只看 PPT 数字。

### 7:10–8:20 最终结果

最终的 sliced score 是 **11/13**。这里的意思是：13 个指标中，有 11 个指标在 Male 和 Female 两个 slice 上都满足 improved。

通过的指标包括：

accuracy；

balanced accuracy；

AUC；

F1；

precision；

recall；

false negative rate；

true positive rate；

negative predictive value；

error rate；

以及 example count，example count 是 same count，所以按规则算 pass。

没有通过的是：

false positive rate；

true negative rate。

原因是 Female 的 FPR 从 **0.2200** 变成 **0.2230**，略微变差；对应 Female 的 TNR 也略微下降。

但是我们最关心的 Female FNR 明显改善：从 **0.1975** 降到 **0.1856**。Male FNR 也基本不变并略微改善：从 **0.1090** 到 **0.1088**。所以模型减少了 Female employed examples 被漏判的问题。

### 8:20–9:05 Fairness-gap audit 和 tradeoff

在 gap audit 中，我们比较的是整体 gap，而不是 sliced pass/fail。

最终 gap audit 是 **10/13** improved。比较重要的变化是：

overall accuracy 从 **0.8206** 到 **0.8244**；

overall AUC 从 **0.9017** 到 **0.9048**；

selection-rate gap 从 **0.0673** 降到 **0.0564**；

FNR gap 从 **0.0885** 降到 **0.0768**；

equalized-odds gap 从 **0.0885** 降到 **0.0768**。

但是我们没有说“模型在所有意义上都更公平”。因为 FPR gap 从 **0.0361** 变成 **0.0475**，变差了。这就是 accuracy-fairness 和不同 fairness definitions 之间的 tradeoff。Fairlearn 文档也强调，公平性约束和指标选择是 deployment 中的关键决策，不合适的约束可能带来新的 harm。([Fairlearn](https://fairlearn.org/main/user_guide/mitigation/reductions.html))

### 9:05–9:40 局限性

我们的 limitation 有三个。

第一，final model 使用了 `SEX` 作为 input feature。
这可以帮助模型发现 group-specific pattern，但部署时必须经过伦理审查。

第二，post-processing 使用 group-specific thresholds。
这使决策规则更透明，但也意味着 inference time 需要知道 `SEX`。

第三，`EMPLOYED` 不是 moral ground truth。
它是 survey-derived label，反映社会结构和数据收集过程，不代表一个人的真实价值或能力。

另外，我们只主要审计了 `SEX`。这不能保证 race、disability、age，或者 intersectional groups 上也公平。

### 9:40–10:00 结尾

总结一下，我们的贡献不是简单追求一个更高的 accuracy，而是从 benchmark bias 出发，针对 Female false-negative disadvantage 设计了一个可解释的 mitigation pipeline。最终模型在 sliced rule 下提升 **11/13** 个指标，在 fairness-gap audit 下提升 **10/13** 个指标，并且整体 accuracy 和 AUC 也略有提升。

同时，我们也明确承认 tradeoff：FPR gap 变差，以及使用 `SEX` 和 group thresholds 都需要 deployment review。

------

## 四、TA 可能追问的 QA：按模块准备

## A. 数据与 benchmark

### Q1：为什么选择 ACSEmployment？

答：因为这是一个自然的 algorithmic fairness benchmark。任务是预测 employment，数据来自 ACS records，涉及个人社会经济特征和敏感属性。这个任务非常适合讨论 predictive performance 和 group fairness 之间的关系。Folktables 官方也把 ACSEmployment 定义为预测 individual 是否 employed 的任务。([GitHub](https://github.com/socialfoundations/folktables))

### Q2：为什么只看 `SEX`，不看 `RAC1P` 或 disability？

答：课程项目要求和 benchmark 都强调一个 sensitive attribute，我们选择 `SEX` 是为了让分析更聚焦。而且 benchmark 中 Male/Female 的 FNR gap 已经很明显。不过这是一个 limitation：最终模型并不能保证 race、disability、age 或 intersectional groups 上公平。

### Q3：你们的 train/test split 是什么？

答：沿用 official split：`acs_df.sample(frac=0.8, random_state=200)` 作为 training，剩下 20% 作为 test。代码里 `src/data.py` 还进一步把 training 切成 train_core 和 validation，并用 `SEX x EMPLOYED` 做 stratification，减少 group-label 分布波动。

### Q4：benchmark 是不是你们自己调出来的？

答：不是。我们尽量保留官方 benchmark 的结构：Keras model，normalization，两层 dense hidden layers，sigmoid output。`scripts/run_official_tf_benchmark.py` 只是为了把 notebook 流程脚本化、导出 predictions 和 metrics，方便后续统一比较。

------

## B. 指标和公平性定义

### Q5：为什么 false negative rate 是重点？

答：因为在这个任务里，positive label 是 employed。False negative 表示一个真实 employed 的人被预测为 not employed。Benchmark 中 Female FNR 明显高于 Male，这意味着 employed Female examples 更容易被模型漏判。这个错误模式是我们主要缓解的对象。

### Q6：什么是 sliced rule？

答：sliced rule 是更严格的逐组比较。一个 metric 只有在 Male 和 Female 两个 group 上都比 benchmark 更好，才算 improved。例如 accuracy 必须两组都上升；FNR 必须两组都下降。这样可以避免 overall improvement 掩盖某个 group 变差。

### Q7：为什么 example_count 也算一个 metric？

答：这是为了匹配 13-metric scorecard 的格式。example_count 在 benchmark 和 proposed 之间相同，所以它按 equal rule 算 pass。它不是性能提升，而是完整性检查。

### Q8：equalized odds gap 是怎么计算的？

答：代码里 equalized odds gap 定义为 `max(FPR gap, TPR gap)`。其中 TPR gap 等价于 FNR gap，因为 `TPR = 1 - FNR`。所以如果 Female FNR gap 下降，equalized odds gap 通常也会跟着改善，除非 FPR gap 变得更大。

### Q9：为什么 gap audit 是 10/13，而 sliced rule 是 11/13？

答：因为两套规则不同。sliced rule 是 Male 和 Female 各自都要改善；gap audit 是看 overall metric 和 group gap 是否改善。比如 sex accuracy gap 和 sex AUC gap 在 gap audit 里略微变差，所以 gap audit 只有 10/13。

------

## C. Mitigation 方法

### Q10：joint reweighting 是什么？

答：我们按 `(SEX, EMPLOYED)` 四个 cell 分组：Male-negative、Male-positive、Female-negative、Female-positive。每个 cell 的样本数不同，所以训练时给样本加权，让不同 group-label cell 对 loss 的贡献更平衡。代码在 `joint_reweighting()`。

### Q11：为什么给 Female-positive 额外 1.05 boost？

答：因为 benchmark 的主要问题是 Female-positive，也就是真实 employed Female，被漏判更多。额外 1.05 boost 是一个小幅度调整，让模型训练时更关注这个 cell，而不是大幅度改变数据分布。

### Q12：为什么用 LightGBM，不继续用 Keras 或 MinDiff？

答：LightGBM 更适合 mixed tabular data，并且支持 sample weights 和 categorical features；这些特点和我们的 reweighting 策略匹配。Keras / MinDiff 是很好的 baseline 和教学参考，但我们的最终方法更偏向 tabular model + transparent post-processing。LightGBM 的官方 sklearn API 支持 `sample_weight`，并可以通过 pandas categorical columns 处理 categorical features。([LightGBM](https://lightgbm.readthedocs.io/en/latest/pythonapi/lightgbm.LGBMClassifier.html))

### Q13：你们有没有尝试 Fairlearn？

答：代码里有 optional Fairlearn branch：`train_fairlearn_candidates()` 会尝试 `DemographicParity` 和 `EqualizedOdds` 的 reductions 方法。不过最终提交的 candidate 是 LightGBM + reweighting + calibration + group threshold。Fairlearn reductions 本身是把带公平性约束的问题转化为一系列 weighted classification problems，这和我们使用 sample weights 的思路有相通之处。([Fairlearn](https://fairlearn.org/main/user_guide/mitigation/reductions.html))

### Q14：为什么要 calibration？

答：因为最后需要用 probability score 做 thresholding。如果 raw score 没有校准，不同 threshold 的意义会不稳定。我们用 LogisticRegression 做 sigmoid calibration，让 score 更适合后续 threshold decision。

### Q15：为什么 Male threshold 低，Female threshold 高？这样会不会让 Female 更难被预测为 employed？

答：这个问题要小心回答。最终 threshold 是优化整体 sliced metrics 和 gap score 后得到的 transparent post-processing。虽然 Female threshold 更高，但模型经过 reweighting 和 calibration 后，score distribution 已经变化；最终实际结果是 Female recall 上升、FNR 下降。也就是说不能只看 threshold 数值，要看 threshold 作用在校准后 score distribution 上的最终 confusion matrix。

------

## D. 代码实现细节

### Q16：`compute_metric_bundle()` 做了什么？

答：它是统一评估函数。输入 `y_true`、`y_score`、`sensitive` 和 thresholds 后，它会先根据 threshold 得到 `y_pred`，然后计算 overall metrics、Male/Female group metrics、confusion matrix 和 prediction artifact。最后输出 `MetricBundle`，里面包括 `overall`、`group`、`confusion`、`predictions` 四部分。

### Q17：group threshold 是在哪里实现的？

答：在 `src/metrics.py` 的 `_group_threshold_predictions()`。如果没有 group thresholds，就用 default threshold；如果传入 `{"Male": ..., "Female": ...}`，就按 sensitive group 替换对应 cutoff。

### Q18：最终结果 CSV 是怎么生成的？

答：`scripts/apply_sliced_thresholds.py` 写入 final thresholds，然后调用 `run_robust_ensemble_final.py` 里的 `recompute_final_outputs()`。这个函数读取 benchmark predictions 和 proposed predictions，重新计算 metric bundle，并生成 `comparison_13_metrics.csv`、`gap_comparison_13_metrics.csv`、`proposed_group_metrics.csv`、`final_test_diagnostics.csv` 等文件。

### Q19：`run_robust_ensemble_final.py` 里的 CV audit 有什么作用？

答：它是对 frozen candidate 的稳定性审计。代码中使用 5 folds x 3 repeats，对训练 split 内部做 repeated CV，输出每个 fold 的 improved count 和 signed margins。这样我们可以说明 final candidate 不是只在单一 holdout 表现好，而是有额外的 robustness audit。

### Q20：你们有没有用 test set 来调参？

答：最稳妥的回答是：我们的设计原则是 training/validation/CV 用于 candidate 和 threshold 决策，official holdout 只用于最终报告评估。最终脚本里把 threshold 写死，是为了提交版本可复现，不是在答辩时动态搜索 test set。`final_test_diagnostics.csv` 里也记录了 `official_holdout_used_for_selection=False`。如果 TA 继续追问，可以承认：为了让审计更严格，未来版本可以把 threshold selection trace 单独导出成一个更完整的 validation log。

------

## E. 结果与 tradeoff

### Q21：最终最重要的结果是什么？

答：sliced rule 下 **11/13** improved；gap audit 下 **10/13** improved。最关键的伦理改进是 Female FNR 从 **0.1975** 降到 **0.1856**，FNR gap 从 **0.0885** 降到 **0.0768**。同时 overall accuracy 从 **0.8206** 到 **0.8244**，AUC 从 **0.9017** 到 **0.9048**。

### Q22：有没有指标变差？

答：有。Female FPR 从 **0.2200** 变成 **0.2230**，略微变差，所以 sliced rule 中 FPR 和 TNR 没有通过。FPR gap 也从 **0.0361** 增加到 **0.0475**。我们会明确说这是 tradeoff，而不是声称模型在所有公平性定义下都更好。

### Q23：为什么 accuracy gap 和 AUC gap 变差，但你们还说更公平？

答：我们不是说所有 gap 都改善。我们的主目标是减少 Female false-negative disadvantage，同时保持 utility。最终 FNR gap、selection-rate gap、equalized-odds gap 改善，但 accuracy gap 和 AUC gap 略微变差。所以更准确的说法是：模型缓解了我们定义的主要 harm，但不是全面解决 fairness。

### Q24：为什么整体 accuracy 提升，但 Female FPR 变差？

答：因为 thresholding 和 reweighting 会改变 positive / negative 的错误分布。模型更少漏掉 employed Female examples，这提高了 Female recall、降低了 FNR；但代价是 Female false positives 稍微增加。这正是公平性干预常见的 tradeoff。

------

## F. 伦理与部署问题

### Q25：使用 `SEX` 作为输入是不是不公平？

答：不一定简单地说公平或不公平。使用 sensitive attribute 可以帮助发现并修正 group-specific harm，但部署时必须有合法性、透明性和必要性审查。我们也明确把它列为 limitation。完全删除 `SEX` 不一定解决问题，因为其他变量可能是 proxy。

### Q26：group-specific threshold 是否会造成差别待遇？

答：是的，它确实是 group-aware decision rule，所以需要非常谨慎。我们的理由是它透明、可审计，并且针对 benchmark 中明确存在的 group error gap。但如果用于真实就业决策，必须有更严格的 governance、stakeholder review 和法律合规评估。

### Q27：为什么不能直接说模型“公平”了？

答：因为 fairness 不是单一指标。我们只证明了在这个数据、这个 split、这些 metrics 下，模型减少了某些 group gaps，特别是 Female FNR disadvantage。但 FPR gap 变差，其他敏感属性也没有充分评估，所以只能说“mitigated a specific bias pattern”，不能说“fully fair”。

### Q28：`EMPLOYED` label 本身可靠吗？

答：它是 survey-derived label，不是道德意义上的 ground truth。它反映了调查定义、社会结构和历史就业机会。如果 label 本身带有社会偏差，模型只是学习这个 label，不能代表人的能力或价值。

### Q29：这个模型能部署吗？

答：不能直接部署。作为课程项目，它展示了 bias audit 和 mitigation pipeline。真实部署前需要更多审计：多敏感属性、intersectional fairness、temporal robustness、法律合规、可解释性、用户申诉机制，以及是否应该使用 sensitive attribute。

------

## 五、答辩时的“代码走查路线”

如果 TA 让你们现场打开代码，建议不要从 notebook 开始乱翻，而是按下面路线：

1. `src/data.py`
   讲 `LABEL_KEY`、`SENSITIVE_ATTRIBUTE_KEY`、`feature_columns()`、`make_splits()`、`split_xy()`。
2. `scripts/run_official_tf_benchmark.py`
   讲 `build_official_base_model()` 和导出 benchmark predictions / metrics 的逻辑。
3. `src/metrics.py`
   讲 `compute_metric_bundle()`、`_group_threshold_predictions()`、`compare_sliced_metrics()`。
4. `src/mitigation.py`
   讲 `joint_reweighting()`、`_fit_estimator()`、`_threshold_grid()`、`run_model_selection()`。
5. `scripts/run_robust_ensemble_final.py`
   讲 frozen candidate、CV audit、`recompute_final_outputs()`。
6. `scripts/apply_sliced_thresholds.py`
   讲 final thresholds 和 reproducible refresh。
7. `results/comparison_13_metrics.csv` 与 `results/gap_comparison_13_metrics.csv`
   最后用结果文件证明 PPT 数字来自代码输出。

------

## 六、两人 QA 分工

答辩时谁被问到都可以回答，但为了稳定，建议默认这样分：

| 问题类型                                | 首答人   | 另一个人补充               |
| --------------------------------------- | -------- | -------------------------- |
| 数据来源、label、split                  | ***      | *** 补充 `data.py`         |
| Benchmark / Keras / Fairness Indicators | ***      | *** 补充 CSV 输出          |
| Metrics / sliced rule                   | ***      | *** 补充 `metrics.py` 函数 |
| Reweighting / LightGBM / thresholds     | ***      | *** 补充 bias motivation   |
| CV audit / final scripts                | ***      | *** 补充结果解释           |
| Ethics / limitation                     | *** 先答 | *** 补充 “not fully fair”  |

最重要的一句收尾建议你们两个人都背熟：

**“We do not claim that the model is fully fair. We claim that, under our defined sliced metrics and fairness-gap audit, the final pipeline mitigates the main benchmark bias pattern: employed Female examples were missed more often, and our method reduces that false-negative disadvantage while keeping predictive utility stable.”**