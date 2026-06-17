# # import pandas as pd
# # import urllib.request
# # import os

# # # 下载 UCI 原始数据（.data 格式）
# # # url = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
# # data_file = "D:\\MyGraduate\\course\\computational_ethics\\2026\\CS340_Assignment2\\statlog+german+credit+data\\german.data-numeric"



# # # 定义列名（UCI 官方标准特征名）
# # columns = [
# #     "checking_account",  # 支票账户状态（敏感特征相关）
# #     "duration",          # 贷款期限
# #     "credit_history",    # 信用历史
# #     "purpose",           # 贷款目的
# #     "credit_amount",     # 贷款金额
# #     "savings_account",   # 储蓄账户
# #     "employment",        # 就业状态
# #     "installment_rate",  # 分期付款率
# #     "personal_status",   # 个人状态（性别+婚姻 = 敏感特征）
# #     "other_debtors",     # 其他债务人
# #     "residence_since",   # 居住年限
# #     "property",          # 财产
# #     "age",               # 年龄（核心敏感特征）
# #     "other_installment", # 其他分期付款
# #     "housing",           # 住房类型
# #     "existing_credits",  # 现有信用数
# #     "job",               # 工作类型
# #     "people_liable",     # 责任人数量
# #     "telephone",         # 电话
# #     "foreign_worker",    # 外籍工人（敏感特征）
# #     "credit_risk"        # 目标变量：1=好信用，2=坏信用
# # ]

# # # 读取并转换为 DataFrame
# # df = pd.read_csv(data_file, sep=" ", names=columns, header=None)

# # # 保存为标准 CSV 文件
# # df.to_csv("german_credit1.csv", index=False)

# # print("✅ 转换完成！已生成：german_credit.csv")
# # print(f"数据集大小：{df.shape[0]} 行，{df.shape[1]} 列")
# # print("\n敏感特征列：personal_status, age, foreign_worker")
# # print("目标列：credit_risk (1=good, 2=bad)")

# # Import libraries
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.model_selection import train_test_split, cross_val_score
# from sklearn.metrics import (
#     roc_auc_score, accuracy_score, precision_score,
#     recall_score, f1_score, roc_curve
# )
# from sklearn.linear_model import LogisticRegression
# from sklearn.tree import DecisionTreeClassifier
# import warnings
# warnings.filterwarnings('ignore')

# # Font settings - using default fonts with English labels
# plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
# plt.rcParams['axes.unicode_minus'] = False

# print('Libraries imported successfully!')

# import pandas as pd

# df = pd.read_csv("german_credit.csv")

# mapping = {
#     "A11": "小于0马克", "A12": "0<=x<200马克", "A13": ">=200马克", "A14": "无支票账户",
#     "A30": "无欠款/所有欠款按时还清", "A31": "还清所有银行欠款", "A32": "欠款按时还清",
#     "A33": "延迟还款", "A34": "有严重欠款记录",
#     "A40": "新车", "A41": "二手车", "A42": "家具/设备", "A43": "收音机/电视",
#     "A44": "家电", "A45": "维修", "A46": "教育", "A47": "假期", "A48": "再培训",
#     "A49": "商业", "A410": "其他",
#     "A61": "小于100马克", "A62": "100<=x<500马克", "A63": "500<=x<1000马克",
#     "A64": ">=1000马克", "A65": "未知/无储蓄账户",
#     "A71": "失业", "A72": "小于1年", "A73": "1<=x<4年", "A74": "4<=x<7年", "A75": ">=7年",
#     "A91": "男-离婚/分居", "A92": "女-离婚/分居/丧偶", "A93": "男-单身",
#     "A94": "男-已婚/丧偶", "A95": "女-单身",
#     "A101": "无", "A102": "共同申请人", "A103": "担保人",
#     "A121": "不动产", "A122": "建筑储蓄/人寿保险", "A123": "汽车/其他", "A124": "未知/无财产",
#     "A141": "银行", "A142": "商店", "A143": "无",
#     "A151": "租房", "A152": "自有房", "A153": "免费住房",
#     "A171": "失业/无技能", "A172": "非熟练-常驻", "A173": "熟练技工", "A174": "管理层/高技能",
#     "A191": "无电话", "A192": "有电话",
#     "A201": "是", "A202": "否"
# }

# df = df.replace(mapping)

# df["credit_risk"] = df["credit_risk"].map({1: "好信用", 2: "坏信用"})

# df.to_csv("german_credit_decoded.csv", index=False, encoding="utf-8-sig")

# print("✅ 解码完成！生成文件：german_credit_decoded.csv")
# print(f"✅ 所有Axx编码已转换为中文含义")

import pandas as pd
import matplotlib.pyplot as plt

# ---------------------- 1. 读取解码后的CSV ----------------------
df = pd.read_csv("german_credit_decoded.csv", encoding="utf-8-sig")

# ---------------------- 2. 从 personal_status 提取性别 ----------------------
# 自动拆分出 男/女
df['gender'] = df['personal_status'].str.split('-').str[0]

# ---------------------- 3. 年龄分组（方便偏见分析） ----------------------
df['age_group'] = pd.cut(
    df['age'],
    bins=[18, 25, 35, 55, 100],
    labels=['年轻(18-25)', '青年(26-35)', '中年(36-55)', '老年(56+)']
)

# ---------------------- 4. 核心：敏感群体分布统计 ----------------------
print("="*60)
print("📊 German Credit 数据集 - 敏感群体分布统计")
print("="*60)

# 4.1 性别分布
print("\n【1. 性别分布】")
gender_count = df['gender'].value_counts()
gender_pct = df['gender'].value_counts(normalize=True).mul(100).round(2)
gender_stats = pd.DataFrame({'数量': gender_count, '占比(%)': gender_pct})
print(gender_stats)

# 4.2 年龄组分布
print("\n【2. 年龄组分布】")
age_count = df['age_group'].value_counts().sort_index()
age_pct = df['age_group'].value_counts(normalize=True).mul(100).round(2).sort_index()
age_stats = pd.DataFrame({'数量': age_count, '占比(%)': age_pct})
print(age_stats)

# 4.3 外籍工人分布
print("\n【3. 外籍工人分布】")
foreign_count = df['foreign_worker'].value_counts()
foreign_pct = df['foreign_worker'].value_counts(normalize=True).mul(100).round(2)
foreign_stats = pd.DataFrame({'数量': foreign_count, '占比(%)': foreign_pct})
print(foreign_stats)

# ---------------------- 5. 关键：各群体信用好坏比例（偏见分析核心） ----------------------
print("\n" + "="*60)
print("📌 各敏感群体 - 好信用 / 坏信用 比例")
print("="*60)

# 5.1 性别 vs 信用风险
print("\n【1. 性别 vs 信用好坏】")
gender_credit = pd.crosstab(df['gender'], df['credit_risk'], normalize='index') * 100
print(gender_credit.round(2))

# 5.2 年龄组 vs 信用风险
print("\n【2. 年龄组 vs 信用好坏】")
age_credit = pd.crosstab(df['age_group'], df['credit_risk'], normalize='index') * 100
print(age_credit.round(2))

# 5.3 外籍工人 vs 信用风险
print("\n【3. 外籍工人 vs 信用好坏】")
foreign_credit = pd.crosstab(df['foreign_worker'], df['credit_risk'], normalize='index') * 100
print(foreign_credit.round(2))

# ---------------------- 6. 保存统计结果到文件（可直接写进作业） ----------------------
with open("sensitive_group_stats.txt", "w", encoding="utf-8") as f:
    f.write("=== German Credit 敏感群体统计结果 ===\n")
    f.write(f"总样本数：{len(df)}\n\n")
    
    f.write("【性别分布】\n")
    f.write(gender_stats.to_string())
    f.write("\n\n【年龄组分布】\n")
    f.write(age_stats.to_string())
    f.write("\n\n【外籍工人分布】\n")
    f.write(foreign_stats.to_string())
    
    f.write("\n\n=== 群体信用好坏比例 ===\n")
    f.write("\n【性别 vs 信用】\n")
    f.write(gender_credit.round(2).to_string())
    f.write("\n\n【年龄 vs 信用】\n")
    f.write(age_credit.round(2).to_string())
    f.write("\n\n【外籍 vs 信用】\n")
    f.write(foreign_credit.round(2).to_string())

print("\n✅ 统计完成！")
print("✅ 结果已保存到：sensitive_group_stats.txt")
print("✅ 可直接复制到 CS340 作业报告中！")