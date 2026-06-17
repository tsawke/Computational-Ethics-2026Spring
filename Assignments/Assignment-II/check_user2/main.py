from pathlib import Path
import math

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_FILE = Path("statlog+german+credit+data") / "german.data"
OUT_DIR = Path("outputs")

COLS = [
    "status_of_existing_checking_account",
    "duration",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_account_bonds",
    "present_employment_since",
    "installment_rate_in_percentage_of_disposable_income",
    "personal_status_and_sex",
    "other_debtors_guarantors",
    "present_residence_since",
    "property",
    "age",
    "other_installment_plans",
    "housing",
    "number_of_existing_credits_at_this_bank",
    "job",
    "number_of_people_being_liable_to_provide_maintenance_for",
    "telephone",
    "foreign_worker",
    "credit_risk",
]

CONT_COLS = [
    "duration",
    "credit_amount",
    "installment_rate_in_percentage_of_disposable_income",
    "present_residence_since",
    "age",
    "number_of_existing_credits_at_this_bank",
    "number_of_people_being_liable_to_provide_maintenance_for",
]

BIN_COLS = ["telephone", "foreign_worker", "credit_risk"]
SEX_GROUPS = ["A91", "A92", "A93", "A94", "A95"]
FW_GROUPS = ["A201", "A202"]
AGE_GROUPS = ["<25", ">=25"]


def load_data(path):
    if not path.exists():
        raise FileNotFoundError(f"Cannot find dataset: {path}")

    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLS)
    if df.shape != (1000, 21):
        raise ValueError(f"Unexpected dataset shape: {df.shape}")
    return df


def add_age_group(df):
    df = df.copy()
    df["age_group"] = df["age"].apply(lambda age: "<25" if age < 25 else ">=25")
    return df


def build_type_df():
    rows = []
    for col in COLS:
        if col in CONT_COLS:
            col_type = "continuous"
        elif col in BIN_COLS:
            col_type = "binary"
        else:
            col_type = "multi-categorical"
        rows.append({"column_name": col, "column_type": col_type})
    return pd.DataFrame(rows)


def count_groups(df, col, groups):
    total = len(df)
    counts = df[col].value_counts()
    rows = []

    for group in groups:
        # 缺的组也先补上
        count = int(counts.get(group, 0))
        pct = count / total if total else math.nan
        rows.append(
            {
                "attribute": col,
                "group": group,
                "count": count,
                "percentage": pct,
            }
        )

    return pd.DataFrame(rows)


def build_group_df(df):
    sex_df = count_groups(df, "personal_status_and_sex", SEX_GROUPS)
    fw_df = count_groups(df, "foreign_worker", FW_GROUPS)
    age_df = count_groups(df, "age_group", AGE_GROUPS)
    return pd.concat([sex_df, fw_df, age_df], ignore_index=True)


def build_model(x):
    cat_cols = x.select_dtypes(include="object").columns.tolist()
    num_cols = [col for col in x.columns if col not in cat_cols]

    # 类别列先补再编码
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    pre = ColumnTransformer(
        transformers=[
            ("categorical", cat_pipe, cat_cols),
            ("numeric", num_pipe, num_cols),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", pre),
            ("classifier", LogisticRegression(max_iter=2000)),
        ]
    )


def train_model(df):
    x = df.drop(columns=["personal_status_and_sex", "credit_risk", "age_group"])
    # good 记成 1 坏记成 0
    y = df["credit_risk"].map({1: 1, 2: 0})

    if y.isna().any():
        raise ValueError("credit_risk contains unexpected values.")

    split = train_test_split(
        x,
        y,
        df["personal_status_and_sex"],
        df["age"],
        df["age_group"],
        df["foreign_worker"],
        test_size=0.3,
        random_state=42,
        stratify=y,
    )

    (
        x_train,
        x_test,
        y_train,
        y_test,
        _sex_train,
        sex_test,
        _age_train,
        age_test,
        _age_group_train,
        age_group_test,
        _fw_train,
        fw_test,
    ) = split

    model = build_model(x_train)
    model.fit(x_train, y_train)

    pred = model.predict(x_test)
    acc = accuracy_score(y_test, pred)
    report = classification_report(y_test, pred, digits=4)

    # 按照原索引把预测结果和敏感属性等信息放一起，方便后续分析
    pred_df = pd.DataFrame(
        {
            "actual_label": y_test.values,
            "predicted_label": pred,
            "personal_status_and_sex": sex_test.values,
            "age": age_test.values,
            "age_group": age_group_test.values,
            "foreign_worker": fw_test.values,
        },
        index=x_test.index,
    ).sort_index()

    return pred_df, acc, report


def group_metric(df, metric, detail, num_mask, den_mask, legit_group="ALL"):
    rows = []

    for group in SEX_GROUPS:
        group_mask = df["personal_status_and_sex"] == group
        valid_mask = group_mask & den_mask
        total = int(valid_mask.sum())

        if total == 0:
            pos = 0
            value = math.nan
        else:
            pos = int((group_mask & den_mask & num_mask).sum())
            value = pos / total

        rows.append(
            {
                "metric": metric,
                "detail": detail,
                "legitimate_group": legit_group,
                "sensitive_group": group,
                "eligible_count": total,
                "positive_count": pos,
                "indicator_value": value,
            }
        )

    return pd.DataFrame(rows)


def gap_df(metric_df):
    valid_df = metric_df.dropna(subset=["indicator_value"]).copy()

    if valid_df.empty:
        return pd.DataFrame(
            [
                {
                    "metric": metric_df["metric"].iloc[0],
                    "detail": metric_df["detail"].iloc[0],
                    "legitimate_group": metric_df["legitimate_group"].iloc[0],
                    "smallest_difference": math.nan,
                    "largest_difference": math.nan,
                    "smallest_ratio": math.nan,
                    "largest_ratio": math.nan,
                    "non_comparable_pairs": "all pairs missing",
                }
            ]
        )

    diffs = []
    ratios = []
    bad_pairs = []
    rows = valid_df.to_dict("records")

    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            left = rows[i]
            right = rows[j]
            left_val = left["indicator_value"]
            right_val = right["indicator_value"]

            diffs.append(abs(left_val - right_val))

            pair = f"{left['sensitive_group']} vs {right['sensitive_group']}"
            high = max(left_val, right_val)
            low = min(left_val, right_val)

            # ratio 统一压到 0 到 1
            if high == 0:
                bad_pairs.append(pair)
            else:
                ratios.append(low / high)

    return pd.DataFrame(
        [
            {
                "metric": metric_df["metric"].iloc[0],
                "detail": metric_df["detail"].iloc[0],
                "legitimate_group": metric_df["legitimate_group"].iloc[0],
                "smallest_difference": min(diffs) if diffs else math.nan,
                "largest_difference": max(diffs) if diffs else math.nan,
                "smallest_ratio": min(ratios) if ratios else math.nan,
                "largest_ratio": max(ratios) if ratios else math.nan,
                "non_comparable_pairs": "; ".join(bad_pairs),
            }
        ]
    )


def all_metrics(df):
    metric_list = []
    summary_list = []

    pred_pos = df["predicted_label"] == 1
    actual_pos = df["actual_label"] == 1
    actual_neg = df["actual_label"] == 0
    all_rows = pd.Series(True, index=df.index)

    specs = [
        ("demographic_parity", "selection_rate", pred_pos, all_rows),
        ("equalized_odds", "true_positive_rate", pred_pos, actual_pos),
        ("equalized_odds", "false_positive_rate", pred_pos, actual_neg),
        ("equalized_opportunity", "true_positive_rate", pred_pos, actual_pos),
    ]

    for metric, detail, num_mask, den_mask in specs:
        metric_df = group_metric(df, metric, detail, num_mask, den_mask)
        metric_list.append(metric_df)
        summary_list.append(gap_df(metric_df))

    for age_group in AGE_GROUPS:
        for fw in FW_GROUPS:
            legit_mask = (df["age_group"] == age_group) & (df["foreign_worker"] == fw)
            legit_group = f"age_group={age_group}, foreign_worker={fw}"
            metric_df = group_metric(
                df,
                "conditional_statistical_parity",
                "selection_rate",
                pred_pos,
                legit_mask,
                legit_group,
            )
            metric_list.append(metric_df)
            summary_list.append(gap_df(metric_df))

    return (
        pd.concat(metric_list, ignore_index=True),
        pd.concat(summary_list, ignore_index=True),
    )


def save_csvs(type_df, group_df, pred_df, metric_df, summary_df):
    OUT_DIR.mkdir(exist_ok=True)

    type_df.to_csv(OUT_DIR / "column_types.csv", index=False)
    group_df.to_csv(OUT_DIR / "sensitive_attribute_summary.csv", index=False)
    pred_df.to_csv(OUT_DIR / "test_predictions.csv", index=False)
    metric_df.to_csv(OUT_DIR / "fairness_group_metrics.csv", index=False)
    summary_df.to_csv(OUT_DIR / "fairness_summary.csv", index=False)


def print_summary(acc, report, group_df, summary_df):
    print("done")
    print(f"test accuracy: {acc:.4f}")
    print()
    print("classification report")
    print(report.strip())
    print()
    print("sensitive group summary")
    print(group_df.to_string(index=False))
    print()
    print("fairness summary")
    print(summary_df.to_string(index=False))


def main():
    df = load_data(DATA_FILE)
    df = add_age_group(df)

    type_df = build_type_df()
    group_df = build_group_df(df)
    pred_df, acc, report = train_model(df)
    metric_df, summary_df = all_metrics(pred_df)

    save_csvs(type_df, group_df, pred_df, metric_df, summary_df)
    print_summary(acc, report, group_df, summary_df)


if __name__ == "__main__":
    main()
