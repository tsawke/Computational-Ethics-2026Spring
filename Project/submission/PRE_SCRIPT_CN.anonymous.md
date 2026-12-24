# CS340 Final Project Presentation Script

这份稿子按当前 6 页 slides 来讲，适合 5 到 7 分钟 presentation。可以不用逐字背，重点是把每一页的主线说清楚。

## Slide 1: Title

大家好，我们这个 final project 做的是 ACSEmployment 数据集上的 bias mitigation。  

我们的任务是预测一个人是否处于 employed 状态，目标变量是 `EMPLOYED`，主要关注的 sensitive attribute 是 `SEX`，也就是 Male 和 Female 两组之间的表现差异。

这个 project 是 group project，由 *** 和 *** 完成。我们最后的核心问题是：在尽量不牺牲模型预测性能的情况下，能不能减少 Male 和 Female 两组之间的错误差异。

## Slide 2: Content

我会按照这个流程介绍。  

前半部分先讲 task 和 benchmark，也就是原始模型在这个数据集上表现如何，以及我们观察到了什么 bias。  

然后介绍我们最后使用的 mitigation method。这里不是做一个特别复杂、很难解释的模型，而是用一个比较常见的 tabular model，再配合 reweighting、calibration 和 thresholds。

后半部分讲 evaluation。这里最重要的是 sliced scorecard，因为 TA 的要求是：一个指标只有在 Male 和 Female 两个 slice 上都改进，才算这个指标改进。最后我会总结改进了什么，以及还有什么 limitation。

## Slide 3: Task and Benchmark Bias

这一页是任务和 baseline bias 的观察。  

数据集是 ACSEmployment 2018 CA/TX，总共有 646,917 行。模型输入包括年龄、教育、婚姻、残疾状态、公民身份、race、sex 等变量，预测目标是 `EMPLOYED`。

我们先看 benchmark model。它整体 accuracy 和 AUC 都不差，但是分组以后可以看到明显差异。  

Male group 的 accuracy 是 0.8529，AUC 是 0.9245；Female group 的 accuracy 是 0.7894，AUC 是 0.8713。更重要的是 FNR，也就是 false negative rate。Male 的 FNR 是 0.1090，而 Female 的 FNR 是 0.1975。

这里 FNR 的含义是：真实 employed，但是模型预测成 not employed 的比例。所以 Female FNR 更高，说明 benchmark 更容易漏掉真实 employed 的 Female examples。这就是我们后面重点想缓解的问题。

## Slide 4: Mitigation Method

这一页是最终方法。我们的 final pipeline 是 joint `(SEX, EMPLOYED)` reweighting，加 LightGBM，加 sigmoid calibration，最后加 group-specific thresholds。

第一步是 reweighting。我们不是只按 `SEX` 加权，而是按 `SEX` 和 `EMPLOYED` 的组合来加权，也就是 Male-positive、Male-negative、Female-positive、Female-negative 四个 cell。这样做的目的，是让训练时模型不要过度偏向样本量更占优势或更容易预测的 cell。我们还对 Female-positive cell 做了一个很小的 boost，系数是 1.05，因为 benchmark 里 Female employed examples 被漏掉得更多。

第二步是 LightGBM。LightGBM 是一个 gradient boosting decision tree model，很适合 tabular data，也支持 sample weight，所以比较适合这里的 reweighting 设置。

第三步是 sigmoid calibration。LightGBM 输出的是 score，但这个 score 不一定是很好的 probability。Calibration 的作用是把 score 调整得更像概率，这样后面选 threshold 会更稳定。

最后是 group-specific thresholds。我们对 Male 和 Female 使用不同阈值：Male 是 0.4225，Female 是 0.5450。这样做的目标不是让所有指标都完美，而是在 TA 的 sliced rule 下尽量让两组同时改进更多指标。

这里也要说明一个 limitation：最终模型在 inference 时使用了 `SEX`，而且 threshold 也是 group-specific，所以如果真实部署，一定需要额外的 ethical review。

## Slide 5: Evaluation Result

这一页是最重要的结果页。  

TA 的 evaluation rule 是 sliced rule：一个 metric 只有在 Male 和 Female 两个 slice 上都比 benchmark 好，才算这个 metric improved。比如只让 Male 变好、Female 变差，这个指标不能算 improved。

图里列出了全部 13 个 sliced metrics。中间两列是 Male 和 Female 的变化，已经按指标方向归一化了。所以正数代表改进，负数代表退化。最后一列是这个 metric 是否通过 sliced rule。

最终结果是 11 out of 13 metrics improved。通过的指标包括 accuracy、balanced accuracy、AUC、F1、precision、recall、false negative rate、true positive rate、negative predictive value 和 error rate。`example_count` 没有变化，所以也通过。

没有通过的是 false positive rate 和 true negative rate。可以看到这两个指标 Male 方向是好的，但 Female 方向是负的，所以按照 sliced rule 不能算改进。

整体上，accuracy 从 0.8206 提高到 0.8244，AUC 从 0.9017 提高到 0.9048。更符合我们 fairness 目标的是 FNR gap 从 0.0885 降到 0.0768，也就是 Female false negative disadvantage 有所缓解。

所以我的理解是：这个方法不是声称实现了完美 fairness，而是在保持甚至略微提升 utility 的同时，缓解了一个很关键的错误差异。

## Slide 6: Summary

最后总结一下。  

第一，benchmark model 的主要问题是 Female group 的 false negative rate 明显更高，也就是更容易把真实 employed 的 Female examples 漏掉。

第二，我们的 final method 使用 reweighting、LightGBM、sigmoid calibration 和 group thresholds。这个组合相对容易解释，也比较符合 tabular ML 的常见做法。

第三，最终结果是在 TA 的 sliced rule 下，13 个指标里有 11 个 improved。同时，FNR gap 和 selection-rate gap 都变小，说明模型在关键 fairness direction 上有改进。

但是也有局限：false positive rate 和 true negative rate 没有同时改进；而且 final rule 使用了 `SEX` 和 group-specific thresholds，所以不能简单地说“这个模型可以直接部署”。更合理的结论是：这是一个在课程评测标准下表现较好的 mitigation attempt，同时也保留了对实际使用风险的说明。

## Possible Q&A

### Q1: 为什么不用去掉 `SEX` 的方法？

去掉 `SEX` 不一定能消除 bias，因为其他变量可能是 proxy，比如婚姻、教育、年龄、race 等。模型仍然可能从这些变量中间接学到 group difference。所以我们选择显式使用 `SEX` 做 reweighting 和 thresholding，至少这个过程是透明、可解释、可以被 audit 的。

### Q2: 为什么 threshold 可以按 group 分开？

这是 fairness post-processing 里常见的做法。因为同一个 score threshold 对不同 group 的错误率影响可能不同。分组 threshold 可以直接调整 FNR、FPR、selection rate 等指标。不过它需要使用 sensitive attribute，所以 ethical tradeoff 必须写清楚。

### Q3: 为什么说 sigmoid calibration 有帮助？

因为 threshold 是作用在 score 上的。如果 score 不稳定或者不能很好表示 probability，那么 threshold search 可能会比较偶然。Sigmoid calibration 相当于用一个简单 logistic model 把 raw score 映射成更平滑、更像概率的 score，使 threshold 更可靠。

### Q4: 没有通过的两个指标重要吗？

重要。FPR 和 TNR 没有通过说明这个模型不是在所有 fairness sense 上都变好。我们的结论应该是 balanced 的：它主要改善了 false negative disadvantage 和大部分 sliced metrics，但不是 perfect fairness。

