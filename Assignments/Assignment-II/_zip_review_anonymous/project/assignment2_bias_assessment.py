from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


COLUMN_NAMES = [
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

PERSONAL_STATUS_LABELS = {
    "A91": "male_divorced_separated",
    "A92": "female_divorced_separated_married",
    "A93": "male_single",
    "A94": "male_married_widowed",
    "A95": "female_single",
}

FOREIGN_WORKER_LABELS = {
    "A201": "yes",
    "A202": "no",
}

PERSONAL_STATUS_GROUP_ORDER = list(PERSONAL_STATUS_LABELS.keys())
FOREIGN_WORKER_GROUP_ORDER = list(FOREIGN_WORKER_LABELS.keys())

AGE_BINS = [18, 25, 35, 50, np.inf]
AGE_BIN_LABELS = ["19-25", "26-35", "36-50", "51+"]

NUMERICAL_COLUMNS = {
    "duration",
    "credit_amount",
    "installment_rate_in_percentage_of_disposable_income",
    "present_residence_since",
    "age",
    "number_of_existing_credits_at_this_bank",
    "number_of_people_being_liable_to_provide_maintenance_for",
}

RANDOM_STATE = 42
TEST_SIZE = 0.2


# Make coded group values easier to read.
def format_group_label(column_name, value):
    if column_name == "personal_status_and_sex":
        return PERSONAL_STATUS_LABELS.get(value, value)
    if column_name == "foreign_worker":
        return FOREIGN_WORKER_LABELS.get(value, value)
    return str(value)


# Print section title.
def print_heading(title):
    print("\n" + "=" * len(title))
    print(title)
    print("=" * len(title))


# Save a csv with rounded numeric values.
def save_csv(dataframe, output_path):
    dataframe_to_save = dataframe.copy()
    numeric_columns = dataframe_to_save.select_dtypes(include=[np.number]).columns
    dataframe_to_save[numeric_columns] = dataframe_to_save[numeric_columns].round(4)
    dataframe_to_save.to_csv(output_path, index=False)


# Return NaN when a rate is undefined.
def safe_rate(numerator, denominator):
    if denominator == 0:
        return np.nan
    return numerator / denominator


# Read the raw data and add helper columns.
def load_dataset(data_path):
    df = pd.read_csv(data_path, sep=r"\s+", header=None, names=COLUMN_NAMES)
    # good credit = 1, bad credit = 0
    df["y"] = (df["credit_risk"] == 1).astype(int)
    # age groups for the descriptive balance summary
    df["age_bin"] = pd.cut(
        df["age"],
        bins=AGE_BINS,
        labels=AGE_BIN_LABELS,
        include_lowest=True,
        right=True,
    )
    return df


# Label each column type.
def classify_column_types(df):
    rows = []
    for column in COLUMN_NAMES:
        if column == "credit_risk":
            column_type = "target"
        elif column in NUMERICAL_COLUMNS:
            column_type = "continuous / numerical"
        else:
            if df[column].nunique(dropna=False) == 2:
                column_type = "binary"
            else:
                column_type = "multi-categorical"

        example_values = ", ".join(df[column].astype(str).unique()[:5])
        rows.append(
            {
                "column_name": column,
                "column_type": column_type,
                "nunique": df[column].nunique(dropna=False),
                "example_values": example_values,
            }
        )

    return pd.DataFrame(rows)


# Give a simple balance note.
def balance_comment(counts):
    if len(counts) <= 1:
        return "Only one observed group."

    if counts.min() == 0:
        return "Clearly imbalanced."

    ratio = counts.max() / counts.min()
    if ratio <= 1.5:
        return "Roughly balanced."
    if ratio <= 3:
        return "Some imbalance."
    return "Clearly imbalanced."


# Use the assignment-defined group order when it is fixed.
def ordered_groups(column_name, observed_groups):
    if column_name == "personal_status_and_sex":
        return PERSONAL_STATUS_GROUP_ORDER
    if column_name == "foreign_worker":
        return FOREIGN_WORKER_GROUP_ORDER
    return list(observed_groups)


# Summarize the sensitive groups.
def build_sensitive_group_summary(df):
    rows = []

    sensitive_specs = [
        ("personal_status_and_sex", "personal_status_and_sex"),
        ("age_bin", "age"),
        ("foreign_worker", "foreign_worker"),
    ]

    for analysis_column, report_name in sensitive_specs:
        counts = df[analysis_column].value_counts(dropna=False).sort_index()
        group_order = ordered_groups(analysis_column, counts.index)
        counts = counts.reindex(group_order, fill_value=0)
        proportions = counts / len(df)
        balance = balance_comment(counts)

        for group_value in counts.index:
            mask = df[analysis_column] == group_value
            good_count = int((df.loc[mask, "y"] == 1).sum())
            bad_count = int((df.loc[mask, "y"] == 0).sum())
            group_count = int(counts[group_value])
            rows.append(
                {
                    "attribute": report_name,
                    "group": str(group_value),
                    "group_label": format_group_label(report_name, group_value),
                    "count": group_count,
                    "proportion": float(proportions[group_value]),
                    "good_credit_count": good_count,
                    "bad_credit_count": bad_count,
                    "good_credit_rate": safe_rate(good_count, group_count),
                    "balance_assessment": balance,
                }
            )

    return pd.DataFrame(rows)


# Keep the pairwise ratio in [0, 1].
def min_max_ratio(value_1, value_2):
    if pd.isna(value_1) or pd.isna(value_2):
        return np.nan

    max_value = max(value_1, value_2)
    min_value = min(value_1, value_2)

    if max_value == 0:
        return 1.0
    # min(v_i, v_j) / max(v_i, v_j)
    return min_value / max_value


# Get min/max differences and ratios.
def summarize_pairwise(pairwise_df, difference_column, ratio_column):
    valid_difference_df = pairwise_df.loc[pairwise_df[difference_column].notna()].copy()
    valid_ratio_df = pairwise_df.loc[pairwise_df[ratio_column].notna()].copy()

    summary = {
        "smallest_difference": (
            float(valid_difference_df[difference_column].min()) if not valid_difference_df.empty else np.nan
        ),
        "largest_difference": (
            float(valid_difference_df[difference_column].max()) if not valid_difference_df.empty else np.nan
        ),
        "smallest_ratio": float(valid_ratio_df[ratio_column].min()) if not valid_ratio_df.empty else np.nan,
        "largest_ratio": float(valid_ratio_df[ratio_column].max()) if not valid_ratio_df.empty else np.nan,
        "smallest_difference_pair": "",
        "largest_difference_pair": "",
        "smallest_ratio_pair": "",
        "largest_ratio_pair": "",
    }

    if not valid_difference_df.empty:
        smallest_difference_row = valid_difference_df.loc[valid_difference_df[difference_column].idxmin()]
        largest_difference_row = valid_difference_df.loc[valid_difference_df[difference_column].idxmax()]
        summary["smallest_difference_pair"] = (
            f"{smallest_difference_row['group_1']} vs {smallest_difference_row['group_2']}"
        )
        summary["largest_difference_pair"] = (
            f"{largest_difference_row['group_1']} vs {largest_difference_row['group_2']}"
        )

        if "common_strata_count" in pairwise_df.columns:
            summary["smallest_difference_common_strata_count"] = int(
                smallest_difference_row["common_strata_count"]
            )
            summary["largest_difference_common_strata_count"] = int(
                largest_difference_row["common_strata_count"]
            )
            summary["smallest_difference_common_support_sample_count"] = int(
                smallest_difference_row["common_support_sample_count"]
            )
            summary["largest_difference_common_support_sample_count"] = int(
                largest_difference_row["common_support_sample_count"]
            )

    if not valid_ratio_df.empty:
        smallest_ratio_row = valid_ratio_df.loc[valid_ratio_df[ratio_column].idxmin()]
        largest_ratio_row = valid_ratio_df.loc[valid_ratio_df[ratio_column].idxmax()]
        summary["smallest_ratio_pair"] = f"{smallest_ratio_row['group_1']} vs {smallest_ratio_row['group_2']}"
        summary["largest_ratio_pair"] = f"{largest_ratio_row['group_1']} vs {largest_ratio_row['group_2']}"

        if "common_strata_count" in pairwise_df.columns:
            summary["smallest_ratio_common_strata_count"] = int(
                smallest_ratio_row["common_strata_count"]
            )
            summary["largest_ratio_common_strata_count"] = int(
                largest_ratio_row["common_strata_count"]
            )
            summary["smallest_ratio_common_support_sample_count"] = int(
                smallest_ratio_row["common_support_sample_count"]
            )
            summary["largest_ratio_common_support_sample_count"] = int(
                largest_ratio_row["common_support_sample_count"]
            )

    return summary


# Compare every pair of groups.
def make_pairwise_table(group_df, value_column, group_size_column):
    rows = []
    groups = group_df["group"].tolist()

    for group_1, group_2 in combinations(groups, 2):
        row_1 = group_df.loc[group_df["group"] == group_1].iloc[0]
        row_2 = group_df.loc[group_df["group"] == group_2].iloc[0]
        value_1 = float(row_1[value_column])
        value_2 = float(row_2[value_column])

        rows.append(
            {
                "group_1": group_1,
                "group_1_label": row_1["group_label"],
                "group_1_size": int(row_1[group_size_column]),
                "group_1_value": value_1,
                "group_2": group_2,
                "group_2_label": row_2["group_label"],
                "group_2_size": int(row_2[group_size_column]),
                "group_2_value": value_2,
                "absolute_difference": abs(value_1 - value_2),
                "ratio": min_max_ratio(value_1, value_2),
            }
        )

    return pd.DataFrame(rows)


# Compute demographic parity.
def demographic_parity_table(test_df):
    rows = []
    for group in PERSONAL_STATUS_GROUP_ORDER:
        group_df = test_df.loc[test_df["personal_status_and_sex"] == group]
        predicted_positive_count = int(group_df["y_pred"].sum())
        group_size = len(group_df)
        rows.append(
            {
                "group": group,
                "group_label": format_group_label("personal_status_and_sex", group),
                "group_size": group_size,
                "predicted_positive_count": predicted_positive_count,
                # predicted positive rate
                "selection_rate": safe_rate(predicted_positive_count, group_size),
            }
        )

    metric_df = pd.DataFrame(rows)
    pairwise_df = make_pairwise_table(metric_df, "selection_rate", "group_size")
    return metric_df, pairwise_df, summarize_pairwise(pairwise_df, "absolute_difference", "ratio")


# Compute equal opportunity.
def equalized_opportunity_table(test_df):
    rows = []
    for group in PERSONAL_STATUS_GROUP_ORDER:
        group_df = test_df.loc[test_df["personal_status_and_sex"] == group]
        positive_df = group_df.loc[group_df["y"] == 1]
        actual_positive_count = len(positive_df)
        true_positive_count = int(positive_df["y_pred"].sum())
        # true positive rate
        true_positive_rate = safe_rate(true_positive_count, actual_positive_count)

        rows.append(
            {
                "group": group,
                "group_label": format_group_label("personal_status_and_sex", group),
                "group_size": len(group_df),
                "actual_positive_count": actual_positive_count,
                "true_positive_count": true_positive_count,
                "true_positive_rate": true_positive_rate,
            }
        )

    metric_df = pd.DataFrame(rows)
    pairwise_df = make_pairwise_table(metric_df, "true_positive_rate", "group_size")
    return metric_df, pairwise_df, summarize_pairwise(pairwise_df, "absolute_difference", "ratio")


# Compute equalized odds.
def equalized_odds_table(test_df):
    rows = []
    for group in PERSONAL_STATUS_GROUP_ORDER:
        group_df = test_df.loc[test_df["personal_status_and_sex"] == group]
        positive_df = group_df.loc[group_df["y"] == 1]
        negative_df = group_df.loc[group_df["y"] == 0]

        true_positive_count = int(positive_df["y_pred"].sum())
        false_positive_count = int(negative_df["y_pred"].sum())
        # true positive rate
        true_positive_rate = safe_rate(true_positive_count, len(positive_df))
        # false positive rate
        false_positive_rate = safe_rate(false_positive_count, len(negative_df))

        rows.append(
            {
                "group": group,
                "group_label": format_group_label("personal_status_and_sex", group),
                "group_size": len(group_df),
                "actual_positive_count": len(positive_df),
                "actual_negative_count": len(negative_df),
                "true_positive_rate": true_positive_rate,
                "false_positive_rate": false_positive_rate,
            }
        )

    metric_df = pd.DataFrame(rows)

    pairwise_rows = []
    for group_1, group_2 in combinations(PERSONAL_STATUS_GROUP_ORDER, 2):
        row_1 = metric_df.loc[metric_df["group"] == group_1].iloc[0]
        row_2 = metric_df.loc[metric_df["group"] == group_2].iloc[0]

        tpr_1 = float(row_1["true_positive_rate"])
        tpr_2 = float(row_2["true_positive_rate"])
        fpr_1 = float(row_1["false_positive_rate"])
        fpr_2 = float(row_2["false_positive_rate"])
        tpr_difference = abs(tpr_1 - tpr_2)
        fpr_difference = abs(fpr_1 - fpr_2)
        tpr_ratio = min_max_ratio(tpr_1, tpr_2)
        fpr_ratio = min_max_ratio(fpr_1, fpr_2)

        pairwise_rows.append(
            {
                "group_1": group_1,
                "group_1_label": row_1["group_label"],
                "group_2": group_2,
                "group_2_label": row_2["group_label"],
                "tpr_group_1": tpr_1,
                "tpr_group_2": tpr_2,
                "fpr_group_1": fpr_1,
                "fpr_group_2": fpr_2,
                "tpr_difference": tpr_difference,
                "fpr_difference": fpr_difference,
                # use the larger gap and smaller ratio
                "overall_difference": (
                    np.nan
                    if pd.isna(tpr_difference) or pd.isna(fpr_difference)
                    else max(tpr_difference, fpr_difference)
                ),
                "tpr_ratio": tpr_ratio,
                "fpr_ratio": fpr_ratio,
                "overall_ratio": (
                    np.nan if pd.isna(tpr_ratio) or pd.isna(fpr_ratio) else min(tpr_ratio, fpr_ratio)
                ),
            }
        )

    pairwise_df = pd.DataFrame(pairwise_rows)
    summary = summarize_pairwise(pairwise_df, "overall_difference", "overall_ratio")
    return metric_df, pairwise_df, summary


# Compute conditional statistical parity.
def conditional_statistical_parity_table(test_df):
    # strata: age x foreign_worker
    strata_df = (
        test_df.groupby(
            ["age", "foreign_worker", "personal_status_and_sex"],
            observed=True,
        )
        .agg(
            group_count=("y_pred", "size"),
            predicted_positive_count=("y_pred", "sum"),
        )
        .reset_index()
    )
    strata_df["selection_rate"] = strata_df["predicted_positive_count"] / strata_df["group_count"]

    stratum_sizes = (
        test_df.groupby(["age", "foreign_worker"], observed=True).size().rename("stratum_size").reset_index()
    )
    strata_df = strata_df.merge(stratum_sizes, on=["age", "foreign_worker"], how="left")
    strata_df["stratum"] = (
        "age="
        + strata_df["age"].astype(int).astype(str)
        + " | foreign_worker="
        + strata_df["foreign_worker"]
    )
    strata_df["foreign_worker_label"] = strata_df["foreign_worker"].map(FOREIGN_WORKER_LABELS)
    strata_df["group_label"] = strata_df["personal_status_and_sex"].map(PERSONAL_STATUS_LABELS)

    group_rows = []
    for group in PERSONAL_STATUS_GROUP_ORDER:
        group_strata = strata_df.loc[strata_df["personal_status_and_sex"] == group]
        if group_strata.empty:
            weighted_rate = np.nan
            group_size = 0
            observed_strata = 0
        else:
            # weight by the overall stratum size to estimate E_L[P(Y'=1|A=a,L)]
            weighted_rate = np.average(group_strata["selection_rate"], weights=group_strata["stratum_size"])
            group_size = int(group_strata["group_count"].sum())
            observed_strata = int(group_strata["stratum"].nunique())
        group_rows.append(
            {
                "group": group,
                "group_label": format_group_label("personal_status_and_sex", group),
                "group_size": group_size,
                "observed_strata": observed_strata,
                "weighted_conditional_selection_rate": weighted_rate,
            }
        )

    metric_df = pd.DataFrame(group_rows)

    pairwise_rows = []
    for group_1, group_2 in combinations(PERSONAL_STATUS_GROUP_ORDER, 2):
        group_1_df = strata_df.loc[
            strata_df["personal_status_and_sex"] == group_1,
            ["age", "foreign_worker", "stratum", "stratum_size", "group_count", "selection_rate"],
        ].rename(
            columns={
                "group_count": "group_1_count",
                "selection_rate": "group_1_selection_rate",
            }
        )
        group_2_df = strata_df.loc[
            strata_df["personal_status_and_sex"] == group_2,
            ["age", "foreign_worker", "stratum", "stratum_size", "group_count", "selection_rate"],
        ].rename(
            columns={
                "group_count": "group_2_count",
                "selection_rate": "group_2_selection_rate",
            }
        )
        common_df = group_1_df.merge(
            group_2_df,
            on=["age", "foreign_worker", "stratum", "stratum_size"],
            how="inner",
        )

        # only compare shared strata
        if common_df.empty:
            weighted_rate_1 = np.nan
            weighted_rate_2 = np.nan
        else:
            weighted_rate_1 = np.average(
                common_df["group_1_selection_rate"], weights=common_df["stratum_size"]
            )
            weighted_rate_2 = np.average(
                common_df["group_2_selection_rate"], weights=common_df["stratum_size"]
            )

        pairwise_rows.append(
            {
                "group_1": group_1,
                "group_1_label": format_group_label("personal_status_and_sex", group_1),
                "group_2": group_2,
                "group_2_label": format_group_label("personal_status_and_sex", group_2),
                "common_strata_count": int(common_df["stratum"].nunique()),
                "group_1_samples_in_common_strata": int(common_df["group_1_count"].sum()),
                "group_2_samples_in_common_strata": int(common_df["group_2_count"].sum()),
                "common_support_sample_count": int(
                    common_df["group_1_count"].sum() + common_df["group_2_count"].sum()
                ),
                "weighted_selection_rate_group_1": weighted_rate_1,
                "weighted_selection_rate_group_2": weighted_rate_2,
                "absolute_difference": abs(weighted_rate_1 - weighted_rate_2),
                "ratio": min_max_ratio(weighted_rate_1, weighted_rate_2),
            }
        )

    pairwise_df = pd.DataFrame(pairwise_rows)
    return metric_df, pairwise_df, strata_df, summarize_pairwise(
        pairwise_df, "absolute_difference", "ratio"
    )


# Build a version-compatible one-hot encoder.
def build_one_hot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        # Older scikit-learn versions use `sparse` instead of `sparse_output`.
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


# Build the model pipeline.
def build_model(X_train):
    categorical_features = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
    numerical_features = X_train.select_dtypes(exclude=["object", "category"]).columns.tolist()

    # one-hot for categorical, scale numeric
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", build_one_hot_encoder(), categorical_features),
            ("numerical", StandardScaler(), numerical_features),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )


# Combine the fairness summaries.
def build_fairness_summary(summary_map):
    rows = []
    for metric_name, values in summary_map.items():
        rows.append({"metric": metric_name, **values})
    return pd.DataFrame(rows)


# Run everything and save the results.
def main():
    project_dir = Path(__file__).resolve().parent
    assignment_root = project_dir
    dataset_path = assignment_root / "statlog+german+credit+data" / "german.data"
    results_dir = project_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(dataset_path)

    column_types_df = classify_column_types(df)
    sensitive_summary_df = build_sensitive_group_summary(df)

    # do not use the sensitive column in X
    X = df.drop(columns=["personal_status_and_sex", "credit_risk", "y", "age_bin"])
    y = df["y"]

    X_train, X_test, y_train, y_test, train_index, test_index = train_test_split(
        X,
        y,
        df.index,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model = build_model(X_train)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # add predictions back to the test data
    test_results_df = df.loc[test_index].copy()
    test_results_df["y"] = y_test.to_numpy()
    test_results_df["y_pred"] = y_pred
    test_results_df["credit_risk_pred"] = np.where(test_results_df["y_pred"] == 1, 1, 2)
    test_results_df["credit_risk_pred_label"] = np.where(
        test_results_df["y_pred"] == 1, "good", "bad"
    )
    test_results_df = test_results_df.drop(columns=["age_bin"])

    demographic_parity_df, demographic_parity_pairwise_df, demographic_parity_summary = (
        demographic_parity_table(test_results_df)
    )
    equalized_opportunity_df, equalized_opportunity_pairwise_df, equalized_opportunity_summary = (
        equalized_opportunity_table(test_results_df)
    )
    equalized_odds_df, equalized_odds_pairwise_df, equalized_odds_summary = equalized_odds_table(
        test_results_df
    )
    conditional_statistical_parity_df, conditional_statistical_parity_pairwise_df, conditional_strata_df, conditional_statistical_parity_summary = conditional_statistical_parity_table(
        test_results_df
    )

    fairness_summary_df = build_fairness_summary(
        {
            "demographic_parity": demographic_parity_summary,
            "equalized_odds": equalized_odds_summary,
            "equalized_opportunity": equalized_opportunity_summary,
            "conditional_statistical_parity": conditional_statistical_parity_summary,
        }
    )

    save_csv(column_types_df, results_dir / "column_types.csv")
    save_csv(sensitive_summary_df, results_dir / "sensitive_group_summary.csv")
    save_csv(test_results_df, results_dir / "test_predictions.csv")
    save_csv(demographic_parity_df, results_dir / "demographic_parity.csv")
    save_csv(demographic_parity_pairwise_df, results_dir / "demographic_parity_pairwise.csv")
    save_csv(equalized_odds_df, results_dir / "equalized_odds.csv")
    save_csv(equalized_odds_pairwise_df, results_dir / "equalized_odds_pairwise.csv")
    save_csv(equalized_opportunity_df, results_dir / "equalized_opportunity.csv")
    save_csv(equalized_opportunity_pairwise_df, results_dir / "equalized_opportunity_pairwise.csv")
    save_csv(
        conditional_statistical_parity_df,
        results_dir / "conditional_statistical_parity.csv",
    )
    save_csv(
        conditional_statistical_parity_pairwise_df,
        results_dir / "conditional_statistical_parity_pairwise.csv",
    )
    save_csv(conditional_strata_df, results_dir / "conditional_statistical_parity_strata.csv")
    save_csv(fairness_summary_df, results_dir / "fairness_metric_summary.csv")

    accuracy = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)

    print_heading("Column Types")
    print(column_types_df.to_string(index=False))

    print_heading("Sensitive Group Summary")
    print(sensitive_summary_df.to_string(index=False))

    print_heading("Model Summary")
    print(f"Train size: {len(X_train)}")
    print(f"Test size: {len(X_test)}")
    print(f"Test accuracy: {accuracy:.4f}")
    print("Confusion matrix [rows=true, cols=pred]:")
    print(conf_matrix)

    print_heading("Demographic Parity")
    print(demographic_parity_df.to_string(index=False))
    print(pd.DataFrame([demographic_parity_summary]).to_string(index=False))

    print_heading("Equalized Odds")
    print(equalized_odds_df.to_string(index=False))
    print(pd.DataFrame([equalized_odds_summary]).to_string(index=False))

    print_heading("Equalized Opportunity")
    print(equalized_opportunity_df.to_string(index=False))
    print(pd.DataFrame([equalized_opportunity_summary]).to_string(index=False))

    print_heading("Conditional Statistical Parity")
    print(conditional_statistical_parity_df.to_string(index=False))
    print(pd.DataFrame([conditional_statistical_parity_summary]).to_string(index=False))

    print_heading("Saved Files")
    for csv_path in sorted(results_dir.glob("*.csv")):
        print(csv_path.relative_to(assignment_root))


if __name__ == "__main__":
    main()
