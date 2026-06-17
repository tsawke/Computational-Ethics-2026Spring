# -*- coding: utf-8 -*-
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR=Path(__file__).resolve().parent
COLUMN_NAMES=[
    "status_of_existing_checking_account", "duration", "credit_history", "purpose", "credit_amount",
    "savings_account_bonds", "present_employment_since",
    "installment_rate_in_percentage_of_disposable_income", "personal_status_and_sex",
    "other_debtors_guarantors", "present_residence_since", "property", "age",
    "other_installment_plans", "housing", "number_of_existing_credits_at_this_bank", "job",
    "number_of_people_being_liable_to_provide_maintenance_for", "telephone", "foreign_worker",
    "credit_risk",
]

NUMERIC_COLUMNS=[
    "duration", "credit_amount", "installment_rate_in_percentage_of_disposable_income",
    "present_residence_since", "age", "number_of_existing_credits_at_this_bank",
    "number_of_people_being_liable_to_provide_maintenance_for",
]

CATEGORICAL_COLUMNS=[
    "status_of_existing_checking_account", "credit_history", "purpose", "savings_account_bonds",
    "present_employment_since", "personal_status_and_sex", "other_debtors_guarantors", "property",
    "other_installment_plans", "housing", "job", "telephone", "foreign_worker",
]

SENSITIVE_FEATURES=["personal_status_and_sex", "age", "foreign_worker"]
GROUP_ORDERS={"personal_status_and_sex": ["A91", "A92", "A93", "A94", "A95"], "foreign_worker": ["A201", "A202"]}
GROUP_LABELS={
    "personal_status_and_sex": {
        "A91": "male_divorced_or_separated", "A92": "female_divorced_or_separated_or_married",
        "A93": "male_single", "A94": "male_married_or_widowed", "A95": "female_single",
    },
    "foreign_worker": {"A201": "yes", "A202": "no"},
}
FAIRNESS_ORDER=["demographic_parity", "equalized_odds_true_positive_rate", "equalized_odds_false_positive_rate", "equalized_opportunity", "conditional_statistical_parity"]
FAIRNESS_FIGURES={
    "demographic_parity": ("Demographic Parity by Group", "demographic_parity.png"),
    "equalized_odds_true_positive_rate": ("Equalized Odds - True Positive Rate", "equalized_odds_true_positive_rate.png"),
    "equalized_odds_false_positive_rate": ("Equalized Odds - False Positive Rate", "equalized_odds_false_positive_rate.png"),
    "equalized_opportunity": ("Equalized Opportunity by Group", "equalized_opportunity.png"),
    "conditional_statistical_parity": ("Conditional Statistical Parity by Group", "conditional_statistical_parity.png"),
}
COLUMN_TYPE_COLUMNS=["column_name", "data_family", "data_type", "role", "used_in_model", "used_as_sensitive_attribute"]
COLUMN_TYPE_ROWS=[
    ("status_of_existing_checking_account", "categorical", "multi_categorical", "account_status", "yes", "no"),
    ("duration", "numerical", "discrete_numerical", "loan_duration_months", "yes", "no"),
    ("credit_history", "categorical", "multi_categorical", "credit_history", "yes", "no"),
    ("purpose", "categorical", "multi_categorical", "loan_purpose", "yes", "no"),
    ("credit_amount", "numerical", "continuous_or_discrete_amount", "loan_amount", "yes", "no"),
    ("savings_account_bonds", "categorical", "multi_categorical", "savings_status", "yes", "no"),
    ("present_employment_since", "categorical", "multi_categorical", "employment_duration", "yes", "no"),
    ("installment_rate_in_percentage_of_disposable_income", "numerical", "discrete_numerical", "installment_rate", "yes", "no"),
    ("personal_status_and_sex", "categorical", "multi_categorical", "main_sensitive_attribute", "no", "yes"),
    ("other_debtors_guarantors", "categorical", "multi_categorical", "co_applicant_or_guarantor", "yes", "no"),
    ("present_residence_since", "numerical", "discrete_numerical", "residence_duration", "yes", "no"),
    ("property", "categorical", "multi_categorical", "property_status", "yes", "no"),
    ("age", "numerical", "discrete_numerical", "sensitive_attribute_age", "yes", "yes"),
    ("other_installment_plans", "categorical", "multi_categorical", "other_installment_plans", "yes", "no"),
    ("housing", "categorical", "multi_categorical", "housing_status", "yes", "no"),
    ("number_of_existing_credits_at_this_bank", "numerical", "discrete_numerical", "existing_credits", "yes", "no"),
    ("job", "categorical", "multi_categorical", "job_type", "yes", "no"),
    ("number_of_people_being_liable_to_provide_maintenance_for", "numerical", "binary_or_small_discrete_numerical", "maintenance_people", "yes", "no"),
    ("telephone", "categorical", "binary_categorical", "telephone_status", "yes", "no"),
    ("foreign_worker", "categorical", "binary_categorical", "sensitive_attribute_foreign_worker", "yes", "yes"),
    ("credit_risk", "categorical", "binary_target", "target_variable", "no", "no"),
]
MODEL_FEATURE_COLUMNS=[name for name in COLUMN_NAMES if name not in {"credit_risk", "personal_status_and_sex"}]
MODEL_NUMERIC_COLUMNS=[name for name in MODEL_FEATURE_COLUMNS if name in NUMERIC_COLUMNS]
MODEL_CATEGORICAL_COLUMNS=[name for name in MODEL_FEATURE_COLUMNS if name in CATEGORICAL_COLUMNS]
def ordered_groups(data_frame, column_name):
    return GROUP_ORDERS.get(column_name, sorted(data_frame[column_name].dropna().unique()))
def group_label(column_name, group_name):
    return GROUP_LABELS.get(column_name, {}).get(group_name, str(group_name))
def positive_rate(data_frame):
    return None if data_frame.empty else float(data_frame["y_pred"].mean())


def pair_summary(metric_name, rows):
    summary={
        "metric_name": metric_name, "smallest_difference": None, "smallest_difference_pair": "",
        "largest_difference": None, "largest_difference_pair": "", "smallest_ratio": None,
        "smallest_ratio_pair": "", "largest_ratio": None, "largest_ratio_pair": "",
    }
    for key, pair_key in [("difference_value", "group_pair"), ("ratio_value", "group_pair")]:
        valid_rows=rows if key=="difference_value" else [row for row in rows if pd.notna(row["ratio_value"])]
        if not valid_rows:
            continue
        smallest_row=min(valid_rows, key=lambda row: row[key])
        largest_row=max(valid_rows, key=lambda row: row[key])
        prefix="difference" if key=="difference_value" else "ratio"
        summary[f"smallest_{prefix}"]=smallest_row[key]
        summary[f"smallest_{prefix}_pair"]=smallest_row[pair_key]
        summary[f"largest_{prefix}"]=largest_row[key]
        summary[f"largest_{prefix}_pair"]=largest_row[pair_key]
    return summary


def sort_by_metric_order(data_frame, extra_columns):
    if data_frame.empty:
        return data_frame
    order_map={name: i for i, name in enumerate(FAIRNESS_ORDER)}
    sort_columns=["metric_order"] + [name for name in extra_columns if name in data_frame.columns]
    return (
        data_frame.assign(metric_order=data_frame["metric_name"].map(order_map))
        .sort_values(sort_columns, kind="stable")
        .drop(columns="metric_order")
        .reset_index(drop=True)
    )


def load_german_data():
    return pd.read_csv(BASE_DIR / "data" / "german.data", sep=r"\s+", header=None, names=COLUMN_NAMES)


def build_column_type_summary():
    return pd.DataFrame(COLUMN_TYPE_ROWS, columns=COLUMN_TYPE_COLUMNS)


def add_analysis_columns(data_frame):
    data_frame=data_frame.copy()
    data_frame["credit_risk_binary"]=(data_frame["credit_risk"]==1).astype(int)
    return data_frame


def get_model_feature_columns():
    return MODEL_FEATURE_COLUMNS


def build_model():
    preprocessor=ColumnTransformer(
        [
            ("numeric", StandardScaler(), MODEL_NUMERIC_COLUMNS),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), MODEL_CATEGORICAL_COLUMNS),
        ]
    )
    model=Pipeline(
        [
            ("preprocessor", preprocessor),
            ("logistic_regression", LogisticRegression(max_iter=1000, solver="lbfgs")),
        ]
    )
    return model


def split_train_and_test_data(data_frame, test_size=0.3, random_state=42):
    return train_test_split(
        data_frame,
        test_size=test_size,
        random_state=random_state,
        stratify=data_frame["credit_risk_binary"],
    )


def build_test_prediction_frame(model, test_frame, feature_columns):
    x_test=test_frame[feature_columns]
    prediction_frame=test_frame.copy()
    prediction_frame["y_true"]=prediction_frame["credit_risk_binary"]
    prediction_frame["y_pred"]=model.predict(x_test)
    prediction_frame["y_probability"]=model.predict_proba(x_test)[:, 1]
    prediction_frame["credit_risk_pred"]=prediction_frame["y_pred"].map({1: 1, 0: 2})
    return prediction_frame.sort_index().copy()


def calculate_model_performance(prediction_frame):
    y_true=prediction_frame["y_true"]
    y_pred=prediction_frame["y_pred"]
    tn, fp, fn, tp=confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    rows=[
        ("accuracy", accuracy_score(y_true, y_pred)),
        ("precision", precision_score(y_true, y_pred, zero_division=0)),
        ("recall", recall_score(y_true, y_pred, zero_division=0)),
        ("f1_score", f1_score(y_true, y_pred, zero_division=0)),
        ("true_negative_count", int(tn)),
        ("false_positive_count", int(fp)),
        ("false_negative_count", int(fn)),
        ("true_positive_count", int(tp)),
        ("test_sample_count", len(prediction_frame)),
    ]
    return pd.DataFrame(rows, columns=["metric_name", "metric_value"])


def calculate_group_metric(results_frame, sensitive_column, metric_name, y_value=None):
    rows=[]
    for group_name in ordered_groups(results_frame, sensitive_column):
        group_frame=results_frame[results_frame[sensitive_column]==group_name]
        checked_frame=group_frame if y_value is None else group_frame[group_frame["y_true"]==y_value]
        rows.append(
            {
                "metric_name": metric_name,
                "group_name": group_name,
                "group_label": group_label(sensitive_column, group_name),
                "sample_count": len(group_frame),
                "conditioned_sample_count": len(checked_frame),
                "positive_prediction_count": int(checked_frame["y_pred"].sum()),
                "metric_value": positive_rate(checked_frame),
            }
        )
    return pd.DataFrame(rows)


def calculate_equalized_odds(results_frame, sensitive_column):
    rows=[]
    for group_name in ordered_groups(results_frame, sensitive_column):
        group_frame=results_frame[results_frame[sensitive_column]==group_name]
        for metric_name, y_value in [("equalized_odds_true_positive_rate", 1), ("equalized_odds_false_positive_rate", 0)]:
            checked_frame=group_frame[group_frame["y_true"]==y_value]
            rows.append(
                {
                    "metric_name": metric_name,
                    "group_name": group_name,
                    "group_label": group_label(sensitive_column, group_name),
                    "sample_count": len(group_frame),
                    "conditioned_sample_count": len(checked_frame),
                    "positive_prediction_count": int(checked_frame["y_pred"].sum()),
                    "metric_value": positive_rate(checked_frame),
                }
            )
    return pd.DataFrame(rows)


def calculate_conditional_statistical_parity(results_frame, sensitive_column, legitimate_columns):
    rows=[]
    for legitimate_values, stratum_frame in results_frame.groupby(legitimate_columns, sort=False):
        legitimate_values=legitimate_values if isinstance(legitimate_values, tuple) else (legitimate_values,)
        legitimate_name=" | ".join(map(str, legitimate_values))
        stratum_size=len(stratum_frame)
        for group_name in ordered_groups(results_frame, sensitive_column):
            subgroup=stratum_frame[stratum_frame[sensitive_column]==group_name]
            row={
                "metric_name": "conditional_statistical_parity",
                "group_name": group_name,
                "group_label": group_label(sensitive_column, group_name),
                "legitimate_group_name": legitimate_name,
                "sample_count": len(subgroup),
                "positive_prediction_count": int(subgroup["y_pred"].sum()),
                "stratum_sample_count": stratum_size,
                "metric_value": positive_rate(subgroup),
            }
            for column_name, value in zip(legitimate_columns, legitimate_values):
                row[column_name]=value
            rows.append(row)
    detail_frame=pd.DataFrame(rows)
    detail_frame=detail_frame[
        [
            "metric_name",
            "group_name",
            "group_label",
            "legitimate_group_name",
            *legitimate_columns,
            "sample_count",
            "positive_prediction_count",
            "stratum_sample_count",
            "metric_value",
        ]
    ]

    summary_rows=[]
    for group_name in ordered_groups(results_frame, sensitive_column):
        group_detail=detail_frame[
            (detail_frame["group_name"]==group_name)
            & (detail_frame["sample_count"]>0)
            & detail_frame["metric_value"].notna()
        ].copy()
        overall_group=results_frame[results_frame[sensitive_column]==group_name]
        conditioned_sample_count=int(group_detail["sample_count"].sum())
        positive_prediction_count=int(group_detail["positive_prediction_count"].sum())
        support_sample_count=int(group_detail["stratum_sample_count"].sum())
        metric_value=None if support_sample_count==0 or group_detail.empty else float(
            (group_detail["metric_value"] * group_detail["stratum_sample_count"]).sum() / support_sample_count
        )
        summary_rows.append(
            {
                "metric_name": "conditional_statistical_parity",
                "group_name": group_name,
                "group_label": group_label(sensitive_column, group_name),
                "sample_count": len(overall_group),
                "conditioned_sample_count": conditioned_sample_count,
                "positive_prediction_count": None if overall_group.empty else positive_prediction_count,
                "metric_value": metric_value,
                "support_sample_count": support_sample_count,
                "strata_used_count": len(group_detail),
                "aggregation_method": "observed_strata_weighted_average",
            }
        )
    return pd.DataFrame(summary_rows), detail_frame


def build_pairwise_summaries(metric_frame):
    summary_rows, detail_rows=[], []
    for metric_name in metric_frame["metric_name"].drop_duplicates():
        current=metric_frame[
            (metric_frame["metric_name"]==metric_name) & metric_frame["metric_value"].notna()
        ].to_dict("records")
        metric_rows=[]
        for first, second in combinations(current, 2):
            first_value=float(first["metric_value"])
            second_value=float(second["metric_value"])
            larger_value=max(first_value, second_value)
            row={
                "metric_name": metric_name,
                "group_pair": f"{first['group_name']} vs {second['group_name']}",
                "first_group_name": first["group_name"],
                "first_group_label": first["group_label"],
                "second_group_name": second["group_name"],
                "second_group_label": second["group_label"],
                "first_value": first_value,
                "second_value": second_value,
                "difference_value": abs(first_value - second_value),
                "ratio_value": None if larger_value==0 else min(first_value, second_value) / larger_value,
            }
            metric_rows.append(row)
            detail_rows.append(row)
        summary_rows.append(pair_summary(metric_name, metric_rows))
    return pd.DataFrame(summary_rows), pd.DataFrame(detail_rows)


def build_conditional_statistical_parity_pairwise(detail_frame):
    unique_groups=detail_frame["group_name"].drop_duplicates().tolist()
    group_order=[name for name in GROUP_ORDERS["personal_status_and_sex"] if name in unique_groups]
    group_order +=[name for name in unique_groups if name not in group_order]
    stratum_rows=detail_frame[
        ["legitimate_group_name", "age", "foreign_worker", "stratum_sample_count"]
    ].drop_duplicates()

    aggregated_rows, weighted_rows=[], []
    for first_group, second_group in combinations(group_order, 2):
        pair_name=f"{first_group} vs {second_group}"
        pair_rows=[]
        for _, stratum in stratum_rows.iterrows():
            first_row=detail_frame[
                (detail_frame["group_name"]==first_group)
                & (detail_frame["legitimate_group_name"]==stratum["legitimate_group_name"])
            ]
            second_row=detail_frame[
                (detail_frame["group_name"]==second_group)
                & (detail_frame["legitimate_group_name"]==stratum["legitimate_group_name"])
            ]
            if first_row.empty or second_row.empty:
                continue
            first_row=first_row.iloc[0]
            second_row=second_row.iloc[0]
            if first_row["sample_count"]==0 or second_row["sample_count"]==0:
                continue
            first_value=float(first_row["metric_value"])
            second_value=float(second_row["metric_value"])
            larger_value=max(first_value, second_value)
            pair_rows.append(
                {
                    "metric_name": "conditional_statistical_parity",
                    "group_pair": pair_name,
                    "first_group_name": first_group,
                    "first_group_label": group_label("personal_status_and_sex", first_group),
                    "second_group_name": second_group,
                    "second_group_label": group_label("personal_status_and_sex", second_group),
                    "legitimate_group_name": stratum["legitimate_group_name"],
                    "age": stratum["age"],
                    "foreign_worker": stratum["foreign_worker"],
                    "first_group_sample_count": int(first_row["sample_count"]),
                    "second_group_sample_count": int(second_row["sample_count"]),
                    "pair_stratum_sample_count": int(first_row["sample_count"] + second_row["sample_count"]),
                    "first_value": first_value,
                    "second_value": second_value,
                    "difference_value": abs(first_value - second_value),
                    "ratio_value": None if larger_value==0 else min(first_value, second_value) / larger_value,
                }
            )
        if not pair_rows:
            continue

        pair_support=sum(row["pair_stratum_sample_count"] for row in pair_rows)
        ratio_weight_total=0.0
        weighted_first=weighted_second=weighted_difference=weighted_ratio=0.0
        for row in pair_rows:
            row["pair_weight"]=row["pair_stratum_sample_count"] / pair_support
            weighted_rows.append(row)
            weighted_first +=row["first_value"] * row["pair_weight"]
            weighted_second +=row["second_value"] * row["pair_weight"]
            weighted_difference +=row["difference_value"] * row["pair_weight"]
            if pd.notna(row["ratio_value"]):
                weighted_ratio +=row["ratio_value"] * row["pair_weight"]
                ratio_weight_total +=row["pair_weight"]

        aggregated_rows.append(
            {
                "metric_name": "conditional_statistical_parity",
                "group_pair": pair_name,
                "first_group_name": first_group,
                "first_group_label": group_label("personal_status_and_sex", first_group),
                "second_group_name": second_group,
                "second_group_label": group_label("personal_status_and_sex", second_group),
                "first_value": weighted_first,
                "second_value": weighted_second,
                "difference_value": weighted_difference,
                "ratio_value": None if ratio_weight_total==0 else weighted_ratio / ratio_weight_total,
                "pair_support_sample_count": pair_support,
                "strata_used_count": len(pair_rows),
                "aggregation_method": "pairwise_common_support_weighted_average",
            }
        )

    aggregated_frame=pd.DataFrame(aggregated_rows)
    weighted_frame=pd.DataFrame(weighted_rows)
    return pd.DataFrame([pair_summary("conditional_statistical_parity", aggregated_rows)]), aggregated_frame, weighted_frame


def build_group_counts(data_frame, sensitive_feature):
    counts=data_frame[sensitive_feature].value_counts().sort_index()
    return counts.reindex(ordered_groups(data_frame, sensitive_feature), fill_value=0)


def build_sensitive_group_summary(data_frame):
    rows=[]
    total=len(data_frame)
    for sensitive_feature in SENSITIVE_FEATURES:
        counts=build_group_counts(data_frame, sensitive_feature)
        for group_name in ordered_groups(data_frame, sensitive_feature):
            sample_count=int(counts.loc[group_name])
            rows.append(
                {
                    "sensitive_feature": sensitive_feature,
                    "group_name": group_name,
                    "group_label": group_label(sensitive_feature, group_name),
                    "sample_count": sample_count,
                    "percentage": sample_count / total,
                }
            )
    return pd.DataFrame(rows)


def build_balance_assessment_row(sensitive_feature, counts, total):
    nonzero_counts=counts[counts>0]
    largest_name=counts.idxmax()
    smallest_name=nonzero_counts.idxmin()
    largest_count=int(counts.max())
    smallest_count=int(nonzero_counts.min())
    zero_groups=[str(name) for name in counts.index if int(counts.loc[name])==0]
    zero_names="; ".join(zero_groups)
    largest_pct=largest_count / total
    smallest_pct=smallest_count / total

    if sensitive_feature=="personal_status_and_sex":
        text=(
            f"imbalanced: the largest group is {largest_name} ({round(largest_pct * 100, 2)}%), "
            f"the smallest non-zero group is {smallest_name} ({round(smallest_pct * 100, 2)}%), "
            f"and zero-sample groups are {zero_names}."
        )
    elif sensitive_feature=="age":
        text=(
            f"imbalanced at exact-age level: {len(counts.index)} distinct ages, "
            f"with counts ranging from {smallest_count} to {largest_count}."
        )
    else:
        text=(
            f"imbalanced: the largest group is {largest_name} ({round(largest_pct * 100, 2)}%) "
            f"and the smallest non-zero group is {smallest_name} ({round(smallest_pct * 100, 2)}%)."
        )

    return {
        "sensitive_feature": sensitive_feature,
        "group_count": len(counts.index),
        "largest_group_name": largest_name,
        "largest_group_label": group_label(sensitive_feature, largest_name),
        "largest_group_sample_count": largest_count,
        "largest_group_percentage": largest_pct,
        "smallest_nonzero_group_name": smallest_name,
        "smallest_nonzero_group_label": group_label(sensitive_feature, smallest_name),
        "smallest_nonzero_group_sample_count": smallest_count,
        "smallest_nonzero_group_percentage": smallest_pct,
        "zero_sample_group_count": len(zero_groups),
        "zero_sample_group_names": zero_names,
        "balance_assessment": text,
    }


def build_sensitive_balance_assessment(data_frame):
    total=len(data_frame)
    return pd.DataFrame(
        [build_balance_assessment_row(feature, build_group_counts(data_frame, feature), total) for feature in SENSITIVE_FEATURES]
    )


def build_group_credit_risk_summary(data_frame):
    rows=[]
    for sensitive_feature in SENSITIVE_FEATURES:
        for group_name in ordered_groups(data_frame, sensitive_feature):
            group_frame=data_frame[data_frame[sensitive_feature]==group_name]
            sample_count=len(group_frame)
            good_count=int((group_frame["credit_risk_binary"]==1).sum())
            bad_count=int((group_frame["credit_risk_binary"]==0).sum())
            rows.append(
                {
                    "sensitive_feature": sensitive_feature,
                    "group_name": group_name,
                    "group_label": group_label(sensitive_feature, group_name),
                    "sample_count": sample_count,
                    "good_count": good_count,
                    "bad_count": bad_count,
                    "good_percentage": None if sample_count==0 else good_count / sample_count,
                    "bad_percentage": None if sample_count==0 else bad_count / sample_count,
                }
            )
    return pd.DataFrame(rows)


def build_model_feature_summary(feature_columns):
    rows=[]
    for feature_name in feature_columns:
        feature_type="numerical" if feature_name in MODEL_NUMERIC_COLUMNS else "categorical"
        rows.append({"feature_name": feature_name, "feature_type": feature_type, "used_in_model": "yes"})
    return pd.DataFrame(rows)


def save_bar_chart(labels, values, title_text, x_label_text, y_label_text, output_path, color, y_limit=None, figsize=(10, 6)):
    figure, axis=plt.subplots(figsize=figsize)
    axis.bar(labels, values, color=color)
    axis.set_title(title_text)
    axis.set_xlabel(x_label_text)
    axis.set_ylabel(y_label_text)
    axis.tick_params(axis="x", rotation=20)
    if y_limit is not None:
        axis.set_ylim(*y_limit)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def save_sensitive_distribution_figures(data_frame, figures_directory):
    personal_counts=build_group_counts(data_frame, "personal_status_and_sex")
    save_bar_chart(
        personal_counts.index.tolist(), personal_counts.values.tolist(), "Personal Status and Sex Distribution",
        "Group", "Sample Count", figures_directory / "personal_status_distribution.png", "#4C72B0",
    )
    age_counts=build_group_counts(data_frame, "age")
    save_bar_chart(
        age_counts.index.tolist(), age_counts.values.tolist(), "Age Distribution", "Age", "Sample Count",
        figures_directory / "age_distribution.png", "#4C72B0",
    )
    foreign_counts=build_group_counts(data_frame, "foreign_worker")
    save_bar_chart(
        [GROUP_LABELS["foreign_worker"][name] for name in foreign_counts.index], foreign_counts.values.tolist(),
        "Foreign Worker Distribution", "Group", "Sample Count",
        figures_directory / "foreign_worker_distribution.png", "#4C72B0",
    )


def save_all_fairness_figures(metric_frame, figures_directory):
    for metric_name, (title_text, file_name) in FAIRNESS_FIGURES.items():
        current=metric_frame[
            (metric_frame["metric_name"]==metric_name) & metric_frame["metric_value"].notna()
        ]
        labels=[f"{row.group_name}\n{row.group_label}" for row in current.itertuples()]
        values=[float(row.metric_value) for row in current.itertuples()]
        save_bar_chart(
            labels,
            values,
            title_text,
            "Group",
            "Metric Value",
            figures_directory / file_name,
            "#55A868",
            (0, 1),
            (12, 6),
        )


def save_output_tables(output_directory, tables):
    for file_name, data_frame in tables:
        data_frame.to_csv(output_directory / file_name, index=False)


def write_analysis_summary_text(output_path, performance_frame, balance_frame, pairwise_frame, csp_pairwise_detail_frame):
    lines=["CS340 Assignment 2 analysis summary", "", "Sensitive group balance summary"]
    for row in balance_frame.itertuples():
        lines.append(f"{row.sensitive_feature}: {row.balance_assessment}")
    lines +=["", "Model performance metrics"]
    for row in performance_frame.itertuples():
        lines.append(f"{row.metric_name}: {row.metric_value}")
    if not csp_pairwise_detail_frame.empty:
        pair_count=csp_pairwise_detail_frame["group_pair"].nunique()
        stratum_count=csp_pairwise_detail_frame["legitimate_group_name"].nunique()
        lines +=[
            "",
            "Conditional statistical parity note",
            (
                "for CSP, fairness_pairwise_summary.csv and fairness_pairwise_detail.csv use the shared "
                f"age-foreign_worker strata in each group pair. The supplementary detail file covers {pair_count} "
                f"group pairs and {stratum_count} observed age-foreign_worker strata."
            ),
        ]
    lines +=["", "Fairness pairwise summary"]
    for row in pairwise_frame.itertuples():
        lines.append(
            f"{row.metric_name} -> smallest_difference: {row.smallest_difference} ({row.smallest_difference_pair}), "
            f"largest_difference: {row.largest_difference} ({row.largest_difference_pair}), "
            f"smallest_ratio: {row.smallest_ratio} ({row.smallest_ratio_pair}), "
            f"largest_ratio: {row.largest_ratio} ({row.largest_ratio_pair})"
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    output_directory=BASE_DIR / "outputs"
    figures_directory=output_directory / "figures"
    output_directory.mkdir(exist_ok=True)
    figures_directory.mkdir(exist_ok=True)

    raw_data=load_german_data()
    prepared_data=add_analysis_columns(raw_data)
    feature_columns=get_model_feature_columns()
    model=build_model()

    train_frame, test_frame=split_train_and_test_data(prepared_data)
    model.fit(train_frame[feature_columns], train_frame["credit_risk_binary"])
    prediction_frame=build_test_prediction_frame(model, test_frame, feature_columns)

    demographic_parity=calculate_group_metric(prediction_frame, "personal_status_and_sex", "demographic_parity")
    equalized_odds=calculate_equalized_odds(prediction_frame, "personal_status_and_sex")
    equalized_opportunity=calculate_group_metric(prediction_frame, "personal_status_and_sex", "equalized_opportunity", 1)
    csp_summary, csp_detail=calculate_conditional_statistical_parity(
        prediction_frame, "personal_status_and_sex", ["age", "foreign_worker"]
    )

    fairness_group_metrics=pd.concat([demographic_parity, equalized_odds, equalized_opportunity, csp_summary], ignore_index=True)
    fairness_pairwise_summary, fairness_pairwise_detail=build_pairwise_summaries(
        fairness_group_metrics[fairness_group_metrics["metric_name"]!="conditional_statistical_parity"]
    )
    csp_pairwise_summary, csp_pairwise_detail, csp_pairwise_stratum_detail=build_conditional_statistical_parity_pairwise(csp_detail)
    fairness_pairwise_summary=sort_by_metric_order(
        pd.concat([fairness_pairwise_summary, csp_pairwise_summary], ignore_index=True, sort=False),
        ["smallest_difference_pair"],
    )
    fairness_pairwise_detail=sort_by_metric_order(
        pd.concat([fairness_pairwise_detail, csp_pairwise_detail], ignore_index=True, sort=False),
        ["group_pair"],
    )

    performance_frame=calculate_model_performance(prediction_frame)
    column_type_summary=build_column_type_summary()
    sensitive_group_summary=build_sensitive_group_summary(prepared_data)
    sensitive_balance_assessment=build_sensitive_balance_assessment(prepared_data)
    group_credit_risk_summary=build_group_credit_risk_summary(prepared_data)
    train_sensitive_group_summary=build_sensitive_group_summary(train_frame)
    test_sensitive_group_summary=build_sensitive_group_summary(test_frame)
    train_group_credit_risk_summary=build_group_credit_risk_summary(train_frame)
    test_group_credit_risk_summary=build_group_credit_risk_summary(test_frame)
    model_feature_summary=build_model_feature_summary(feature_columns)

    save_output_tables(
        output_directory,
        [
            ("column_type_summary.csv", column_type_summary),
            ("sensitive_group_summary.csv", sensitive_group_summary),
            ("train_sensitive_group_summary.csv", train_sensitive_group_summary),
            ("test_sensitive_group_summary.csv", test_sensitive_group_summary),
            ("sensitive_balance_assessment.csv", sensitive_balance_assessment),
            ("group_credit_risk_summary.csv", group_credit_risk_summary),
            ("train_group_credit_risk_summary.csv", train_group_credit_risk_summary),
            ("test_group_credit_risk_summary.csv", test_group_credit_risk_summary),
            ("model_feature_summary.csv", model_feature_summary),
            ("model_performance.csv", performance_frame),
            ("test_predictions.csv", prediction_frame),
            ("fairness_group_metrics.csv", fairness_group_metrics),
            ("fairness_pairwise_summary.csv", fairness_pairwise_summary),
            ("fairness_pairwise_detail.csv", fairness_pairwise_detail),
            ("conditional_statistical_parity_detail.csv", csp_detail),
            ("conditional_statistical_parity_pairwise_detail.csv", csp_pairwise_stratum_detail),
        ],
    )
    save_sensitive_distribution_figures(prepared_data, figures_directory)
    save_all_fairness_figures(fairness_group_metrics, figures_directory)
    write_analysis_summary_text(
        output_directory / "analysis_summary.txt",
        performance_frame,
        sensitive_balance_assessment,
        fairness_pairwise_summary,
        csp_pairwise_stratum_detail,
    )
    print("Analysis completed successfully.")
    print(f"All result files were saved to: {output_directory}")


if __name__=="__main__":
    main()
