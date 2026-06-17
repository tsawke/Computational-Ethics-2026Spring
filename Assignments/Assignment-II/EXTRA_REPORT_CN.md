# 额外说明报告（中文基底，关键词附英文）

这份文档是给你查看的额外说明（extra report），放在 `Assignment-II` 根目录，而不是 `submission/` 里。  
内容是我这次完成作业时的执行流程（execution flow）、高层决策过程（high-level decision log）和实现依据（implementation rationale）。  
它不是正式提交材料（submission material），也不是逐字展开的内部推理（hidden chain-of-thought），而是便于你复盘的工作记录（work log）。

## 1. 任务目标（task objective）

这次工作的核心目标（main goal）是：

- 阅读作业说明（assignment PDF）和公平性指标说明（fairness metrics PDF）
- 以原始数据集（raw dataset）`german.data` 为主，而不是 Kaggle 风格文件（Kaggle-style file）`german_credit_data.csv`
- 完成一个可运行（runnable）、结构简洁（simple）、像学生作业（student-style）的偏差评估（bias assessment）项目
- 输出脚本（script）、报告（report）、说明文件（README）和结果表（result tables）

## 2. 我实际做过的检查步骤（inspection steps）

### 2.1 先检查目录和已有文件（directory inspection）

我先确认了 `Assignment-II` 下的关键文件（key files）是否存在：

- `CS340 Assignment 2.pdf`
- `CS340 Assignment 2 - Fairness Metrics.pdf`
- `statlog+german+credit+data/german.data`
- `statlog+german+credit+data/german.data-numeric`
- `statlog+german+credit+data/german.doc`
- `statlog+german+credit+data/Index`
- `statlog+german+credit+data/dataProcess.py`
- `statlog+german+credit+data/german_credit_data.csv`

这一步的目的（purpose）是避免先写代码（coding）再发现数据路径（data path）或文件结构（file structure）不匹配。

### 2.2 阅读原始数据说明（dataset documentation）

我读取了：

- `german.doc`
- `Index`
- `dataProcess.py`

其中：

- `german.doc` 提供了 UCI 原始字段定义（original feature definitions）
- `Index` 只是文件清单（file index）
- `dataProcess.py` 更像以前的探索性脚本（exploratory script），不适合作为最终作业主脚本（final assignment script）直接复用

所以最后的决定（decision）是：  
参考（reference）`dataProcess.py` 的一些背景线索，但不直接复用（do not directly reuse），而是单独新写一个更干净的脚本（clean script）。

### 2.3 阅读两个 PDF（PDF reading）

由于环境里没有现成的 Python PDF 库（PDF library），我先检查了本地工具（local tools），然后找到系统里的 `pdftotext`，用它提取了：

- 作业说明（assignment prompt）
- 公平性定义（fairness definitions）

这一步很关键（critical），因为作业里有几个容易误读（easy to misread）的点：

- 必须优先使用 `german.data`
- `credit_risk` 里 `1 = good`，`2 = bad`
- 公平性评估（fairness evaluation）是围绕 `personal_status_and_sex`
- 训练输入（model input）`X` 不能包含 `personal_status_and_sex`
- 合法因素（legitimate factors）`L = <age, foreign_worker>`

## 3. 数据理解与关键判断（data understanding and key decisions）

### 3.1 为什么选 `german.data`（why `german.data`）

虽然题目 PDF 里有一句话提到 `german_credit.csv`，但后面的任务说明（task details）明确要求理解和使用 `german.data`。  
再加上你额外给的解释规则（interpretation rules）也明确要求使用原始数据（raw data），所以最终以 `german.data` 为唯一主数据源（primary data source）。

### 3.2 列数与目标变量（columns and target）

我确认了 `german.data` 的实际结构（actual structure）：

- 总共 21 列（21 columns）
- 其中 20 列是特征（features）
- 最后一列是目标（target）`credit_risk`

并按作业要求做了目标重映射（target remapping）：

- `credit_risk == 1` 映射为 `y = 1`
- `credit_risk == 2` 映射为 `y = 0`

这样正类（positive class）就代表有利结果（favorable outcome），也更适合做公平性指标（fairness metrics）。

### 3.3 为什么把 `personal_status_and_sex` 从 `X` 里去掉（exclude sensitive feature from X）

这是作业明确写出来的限制（explicit requirement），不是我额外加的。  
所以训练时：

- `Y = credit_risk` 的重映射版本 `y`
- `X = 除 personal_status_and_sex、credit_risk 之外的其他列`

同时我也把派生辅助列（derived helper column）`age_bin` 排除在训练输入之外，因为它只用于条件统计平等（conditional statistical parity, CSP）的分析，不是训练特征（training feature）。

### 3.4 为什么不硬编码 5 个敏感组（dynamic group handling）

题目例子（example）里列出了 `A91` 到 `A95` 五类，但我检查原始数据（raw data）后发现本份数据里实际只出现了 4 类：

- `A91`
- `A92`
- `A93`
- `A94`

没有 `A95`。  
因此我采用动态分组（dynamic group handling），即从数据里实际出现的组（observed groups）推断，不强行补一个不存在的类别（missing category）。

这是为了避免：

- 结果表（result table）里出现空组（empty group）
- 分母为零（division by zero）
- 报告里写出不真实的样本数（invented sample count）

### 3.5 为什么把 `telephone` 判成二元（binary）

在 `german.doc` 里，`telephone` 用 `A191` 和 `A192` 两个编码值（coded values）表示。  
虽然原始文件里是字符串编码（symbolic code），但从统计类型（statistical type）看，它只有两个取值（two unique values），因此我把它归类为二元变量（binary variable）。

同理：

- `foreign_worker` 是二元（binary）
- `number_of_people_being_liable_to_provide_maintenance_for` 只有 2 个数值取值，因此也归为二元（binary）

## 4. 为什么选这个模型与预处理（model and preprocessing rationale）

### 4.1 模型选择（model choice）

我选的是：

- 逻辑回归（Logistic Regression）

原因（reasons）很直接：

- 简单（simple）
- 可解释（interpretable）
- 训练快（fast to train）
- 符合作业“不看性能、主要看公平评估”（performance is not the grading focus）的语境

我没有用更复杂的模型（complex model），比如随机森林（Random Forest）或深度学习（deep learning），因为那会让作业看起来过度工程化（overengineered），不符合“学生作业风格”（student-style project）的要求。

### 4.2 预处理方式（preprocessing）

我采用了一个标准但不过度复杂的流水线（pipeline）：

- 类别特征（categorical features）用独热编码（OneHotEncoder）
- 数值特征（numerical features）用标准化（StandardScaler）
- 模型（model）用 `LogisticRegression`

为什么这样做：

- `german.data` 里大量列是类别编码（categorical codes）
- 逻辑回归（Logistic Regression）需要数值化输入（numeric input）
- `OneHotEncoder + LogisticRegression` 是最常见、最合理的基线方案（baseline solution）

### 4.3 训练测试划分（train/test split）

我用了：

- 80/20 划分（80/20 split）
- 对 `y` 做分层抽样（stratification on y）
- 随机种子（random state）设为 `42`

这样做的目的（purpose）是：

- 保持好/坏信用比例（class distribution）在训练集（training set）和测试集（test set）里大致一致
- 保证结果可复现（reproducible）

## 5. 公平性计算是怎么落地的（how fairness metrics were operationalized）

### 5.1 人口统计平等（demographic parity）

对每个 `personal_status_and_sex` 组（group），计算：

- 选择率（selection rate）`P(Y' = 1 | A = group)`

再做两类汇总（summary）：

- 组间绝对差（pairwise absolute difference）
- 组间最小/最大比率（pairwise min/max ratio）

比率定义（ratio definition）按你的规则写成：

`ratio(i, j) = min(v_i, v_j) / max(v_i, v_j)`

这样所有比率（ratio）都落在 `[0, 1]`。

### 5.2 机会平等（equalized opportunity）

对每个组计算：

- 真正例率（true positive rate, TPR）
- 也就是 `P(Y' = 1 | A = group, Y = 1)`

然后同样输出：

- 每组指标值（group-level indicator）
- 两两绝对差（pairwise absolute difference）
- 两两比率（pairwise ratio）

### 5.3 均等化机会与错误率（equalized odds）

对每个组同时计算：

- 真正例率（true positive rate, TPR）
- 假正例率（false positive rate, FPR）

因为这个指标（metric）不是单一数字（single number），所以我在两组比较（pairwise comparison）时做了一个清晰的汇总规则（summary rule）：

- 总体差异（overall difference）= `max(TPR difference, FPR difference)`
- 总体比率（overall ratio）= `min(TPR ratio, FPR ratio)`

这样可以得到一个可直接汇总的最坏情况（worst-case style）指标，便于写表格（table）和报告（report）。

### 5.4 条件统计平等（conditional statistical parity, CSP）

这个部分是整份作业里最有解释空间（most ambiguous part）的地方，因为：

- 合法因素（legitimate factors）给的是 `<age, foreign_worker>`
- 其中 `age` 是连续变量（continuous variable）

所以我采用了一个防守性强（defensible）的实现方式（implementation）：

1. 先把年龄（age）分箱（binning）为：
   - `19-25`
   - `26-35`
   - `36-50`
   - `51+`

2. 再把：
   - `age_bin`
   - `foreign_worker`

   组合成分层（strata）

3. 在每个非空分层（non-empty stratum）里比较不同 `personal_status_and_sex` 组的预测正例率（predicted positive rate）

4. 最后按分层样本量（stratum size）做加权汇总（sample-size weighted aggregation）

同时我还做了一个更稳妥的成对比较（pairwise comparison）策略：

- 只在两个组共同出现（shared / common strata）的分层里比较
- 避免某个组在某层完全没有样本（no observed samples）时硬算指标

## 6. 我对现有 `dataProcess.py` 的判断（assessment of existing script）

我确实先检查了 `dataProcess.py`。  
它的问题（issues）主要是：

- 混有旧的注释代码（commented-out old code）
- 更像一次性分析脚本（one-off exploratory script）
- 包含与当前正式作业目标（formal assignment target）不一致的处理逻辑
- 没有形成完整的、端到端（end-to-end）的公平性评估结构

因此我的选择（choice）是：

- 不直接修补（patch）它
- 新建一个更干净的主脚本（clean main script）
- 让结果输出（result output）、控制台打印（console output）、报告（report）三部分一致

## 7. 我最终创建了哪些文件（created files）

### 7.1 正式提交目录（submission directory）

我创建了：

- `submission/assignment2_bias_assessment.py`
- `submission/report.md`
- `submission/README.md`
- `submission/results/column_types.csv`
- `submission/results/sensitive_group_summary.csv`
- `submission/results/demographic_parity.csv`
- `submission/results/demographic_parity_pairwise.csv`
- `submission/results/equalized_odds.csv`
- `submission/results/equalized_odds_pairwise.csv`
- `submission/results/equalized_opportunity.csv`
- `submission/results/equalized_opportunity_pairwise.csv`
- `submission/results/conditional_statistical_parity.csv`
- `submission/results/conditional_statistical_parity_pairwise.csv`
- `submission/results/conditional_statistical_parity_strata.csv`
- `submission/results/fairness_metric_summary.csv`
- `submission/results/test_predictions.csv`

### 7.2 根目录额外说明（root-level extra file）

本文件：

- `EXTRA_REPORT_CN.md`

它只用于查看（for review），不属于正式提交（not part of submission）。

## 8. 我是怎么验证结果的（verification process）

### 8.1 脚本可运行性（runnability）

我实际运行了脚本（ran the script end-to-end）并确认：

- 可以从 `Assignment-II` 根目录直接运行（run from root directory）
- 使用的是相对路径（relative paths）
- 会自动生成结果文件（generated CSV outputs）
- 会在控制台打印摘要（console summary）

### 8.2 结果完整性（result completeness）

我核对了是否满足作业要求（requirement check）：

- 读取的是 `german.data`
- 列名（column names）完整
- 列类型（column types）已识别
- 敏感属性汇总（sensitive attribute summary）已输出
- 数据平衡性（group balance）已分析
- 模型已训练（model trained）
- 测试预测（test predictions）已保存
- 4 个公平性指标（4 fairness metrics）都已计算
- 每个指标都输出了：
  - 每组指标值（per-group values）
  - 两两绝对差（pairwise absolute differences）
  - 两两比率（pairwise ratios）
  - 最小差异（smallest difference）
  - 最大差异（largest difference）
  - 最小比率（smallest ratio）
  - 最大比率（largest ratio）

## 9. 高层“思考过程”总结（high-level decision summary）

如果把整个处理过程（overall process）压缩成一条简洁路线（compact workflow），大概是：

1. 先核对文件（inspect files），避免路径和数据源选错
2. 先读 PDF（read PDFs），避免实现偏离题意
3. 先读 `german.doc`（read dataset doc），避免列名和编码解释出错
4. 先看 `dataProcess.py`（inspect existing script），判断是复用还是重写
5. 确认分组真实情况（observed groups），避免硬编码不存在的类别
6. 选最简单可信的基线模型（simple credible baseline model）
7. 先把公平性指标定义好（define metrics clearly），再写脚本
8. 让脚本一次运行完成全部步骤（single end-to-end run）
9. 根据实际计算结果（actual computed results）再写报告，而不是先编结论（do not invent conclusions）

换句话说，我整体的工作原则（working principle）是：

- 先对题（align with the assignment）
- 再对数（align with the data）
- 最后才写代码（implement code last）

## 10. 结果层面的简要结论（brief findings）

基于最终结果（final results），有几个比较明确的发现（findings）：

- `A91` 是最不利群体（most disadvantaged group）
- `A94` 是最有利群体（most advantaged group）
- 人口统计平等（demographic parity）和条件统计平等（CSP）都显示明显差异（clear disparity）
- 均等化机会与错误率（equalized odds）的违背最严重（largest violation）
- 数据集本身就存在组别不平衡（dataset imbalance）和标签分布差异（label distribution difference），这很可能是模型公平性问题的一部分来源（source of unfairness）

## 11. 如果你要把这份额外说明怎么用（how you can use this file）

这份文件比较适合拿来做这些事情：

- 复盘我为什么这样实现（understand implementation rationale）
- 写你自己的中文版说明（Chinese explanation draft）
- 准备答辩或口头说明（oral explanation / defense）
- 对照正式报告（report.md）看哪些内容属于“提交版”（submission version），哪些属于“工作记录”（work log）

如果你愿意，我下一步还可以继续帮你做两种版本：

- 一个更像“给老师解释”的中文答辩稿（presentation-style Chinese note）
- 一个更像“自己留档”的超简版步骤清单（compact checklist）
