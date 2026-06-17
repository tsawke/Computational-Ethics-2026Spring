# -*- coding: utf-8 -*-

import os

import pandas as pd


COLUMN_NAMES=[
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


PERSONAL_STATUS_LABELS={
    "A91":"male_divorced_or_separated",
    "A92":"female_divorced_or_separated_or_married",
    "A93":"male_single",
    "A94":"male_married_or_widowed",
    "A95":"female_single",
}


FOREIGN_WORKER_LABELS={
    "A201":"yes",
    "A202":"no",
}


AGE_GROUP_LABELS=[
    "18-25",
    "26-35",
    "36-55",
    "56+",
]


def get_data_path(file_name):
    current_directory=os.path.dirname(os.path.abspath(__file__))
    data_path=os.path.join(current_directory, file_name)

    return data_path


def load_raw_data():
    data_path=get_data_path("german.data")
    data_frame=pd.read_csv(data_path, sep=r"\s+", header=None, names=COLUMN_NAMES)

    return data_frame


def add_helper_columns(data_frame):
    prepared_frame=data_frame.copy()
    prepared_frame["credit_risk_label"]="bad"
    prepared_frame.loc[prepared_frame["credit_risk"]==1, "credit_risk_label"]="good"

    prepared_frame["personal_status_label"]=prepared_frame["personal_status_and_sex"]
    for group_code in PERSONAL_STATUS_LABELS:
        prepared_frame.loc[
            prepared_frame["personal_status_and_sex"]==group_code,
            "personal_status_label",
        ]=PERSONAL_STATUS_LABELS[group_code]

    prepared_frame["foreign_worker_label"]=prepared_frame["foreign_worker"]
    for group_code in FOREIGN_WORKER_LABELS:
        prepared_frame.loc[
            prepared_frame["foreign_worker"]==group_code,
            "foreign_worker_label",
        ]=FOREIGN_WORKER_LABELS[group_code]

    prepared_frame["age_group"]=pd.cut(
        prepared_frame["age"],
        bins=[18, 25, 35, 55, 100],
        labels=AGE_GROUP_LABELS,
        right=True,
        include_lowest=True,
    )

    return prepared_frame


def build_count_summary(data_frame, column_name, label_column_name=None, ordered_values=None):
    summary_frame=data_frame[column_name].value_counts(dropna=False).rename_axis(column_name).reset_index(name="sample_count")

    if ordered_values is not None:
        summary_frame[column_name]=pd.Categorical(
            summary_frame[column_name],
            categories=ordered_values,
            ordered=True,
        )
        summary_frame=summary_frame.sort_values(column_name).reset_index(drop=True)

    if label_column_name is not None:
        label_map_frame=data_frame[[column_name, label_column_name]].drop_duplicates()
        summary_frame=summary_frame.merge(label_map_frame, on=column_name, how="left")

    summary_frame["percentage"]=summary_frame["sample_count"]/len(data_frame.index)

    return summary_frame


def build_credit_risk_summary(data_frame, column_name, ordered_values=None):
    summary_frame=pd.crosstab(
        data_frame[column_name],
        data_frame["credit_risk_label"],
        normalize="index",
    ).mul(100).reset_index()

    if ordered_values is not None:
        summary_frame[column_name]=pd.Categorical(
            summary_frame[column_name],
            categories=ordered_values,
            ordered=True,
        )
        summary_frame=summary_frame.sort_values(column_name).reset_index(drop=True)

    return summary_frame


def write_output_file(output_path, personal_status_summary, age_group_summary, foreign_worker_summary, personal_status_risk_summary, age_group_risk_summary, foreign_worker_risk_summary):
    with open(output_path, "w", encoding="utf-8") as output_file:
        output_file.write("German Credit sensitive group summary\n\n")

        output_file.write("[personal_status_and_sex]\n")
        output_file.write(personal_status_summary.to_string(index=False))
        output_file.write("\n\n[age_group]\n")
        output_file.write(age_group_summary.to_string(index=False))
        output_file.write("\n\n[foreign_worker]\n")
        output_file.write(foreign_worker_summary.to_string(index=False))

        output_file.write("\n\n[personal_status_and_sex vs credit_risk_label]\n")
        output_file.write(personal_status_risk_summary.to_string(index=False))
        output_file.write("\n\n[age_group vs credit_risk_label]\n")
        output_file.write(age_group_risk_summary.to_string(index=False))
        output_file.write("\n\n[foreign_worker vs credit_risk_label]\n")
        output_file.write(foreign_worker_risk_summary.to_string(index=False))


def main():
    prepared_frame=add_helper_columns(load_raw_data())

    personal_status_summary=build_count_summary(
        prepared_frame,
        "personal_status_and_sex",
        "personal_status_label",
        ["A91", "A92", "A93", "A94", "A95"],
    )
    age_group_summary=build_count_summary(
        prepared_frame,
        "age_group",
        ordered_values=AGE_GROUP_LABELS,
    )
    foreign_worker_summary=build_count_summary(
        prepared_frame,
        "foreign_worker",
        "foreign_worker_label",
        ["A201", "A202"],
    )

    personal_status_risk_summary=build_credit_risk_summary(
        prepared_frame,
        "personal_status_and_sex",
        ["A91", "A92", "A93", "A94", "A95"],
    )
    age_group_risk_summary=build_credit_risk_summary(
        prepared_frame,
        "age_group",
        AGE_GROUP_LABELS,
    )
    foreign_worker_risk_summary=build_credit_risk_summary(
        prepared_frame,
        "foreign_worker",
        ["A201", "A202"],
    )

    output_path=get_data_path("sensitive_group_stats.txt")
    write_output_file(
        output_path,
        personal_status_summary,
        age_group_summary,
        foreign_worker_summary,
        personal_status_risk_summary,
        age_group_risk_summary,
        foreign_worker_risk_summary,
    )

    print("Sensitive group statistics completed successfully.")
    print("Output file: "+output_path)


if __name__=="__main__":
    main()
