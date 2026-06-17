from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def add_intersection_column(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["gender_race"] = out["gender"].astype(str) + " / " + out["race"].astype(str)
    return out


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "mean_prediction": float(np.mean(y_pred)),
    }


def _safe_ratio(values: pd.Series) -> float:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    clean = clean[clean > 0]
    if len(clean) < 2:
        return np.nan
    return float(clean.min() / clean.max())


def _gap(values: pd.Series) -> float:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if len(clean) < 2:
        return np.nan
    return float(clean.max() - clean.min())


def dataset_group_summary(frame: pd.DataFrame, wage_threshold: float, sensitive_cols: list[str]) -> pd.DataFrame:
    data = add_intersection_column(frame)
    rows = []
    for attribute in sensitive_cols:
        for value, group in data.groupby(attribute, dropna=False):
            rows.append(
                {
                    "attribute": attribute,
                    "group": value,
                    "n": int(len(group)),
                    "share": float(len(group) / len(data)),
                    "actual_mean_wage": float(group["incwage"].mean()),
                    "actual_median_wage": float(group["incwage"].median()),
                    "actual_high_wage_rate": float((group["incwage"] >= wage_threshold).mean()),
                }
            )
    return pd.DataFrame(rows)


def group_bias_table(
    frame: pd.DataFrame,
    y_true,
    y_pred,
    sensitive_col: str,
    wage_threshold: float,
) -> pd.DataFrame:
    data = add_intersection_column(frame)
    data = data.assign(
        y_true=np.asarray(y_true, dtype=float),
        y_pred=np.asarray(y_pred, dtype=float),
    )
    data["true_high_wage"] = data["y_true"] >= wage_threshold
    data["predicted_high_wage"] = data["y_pred"] >= wage_threshold

    rows = []
    for value, group in data.groupby(sensitive_col, dropna=False):
        high_true = group[group["true_high_wage"]]
        # Equalized opportunity is just TPR after the wage thresholding.
        if len(high_true) == 0:
            tpr = np.nan
        else:
            tpr = float(high_true["predicted_high_wage"].mean())

        rows.append(
            {
                "attribute": sensitive_col,
                "group": value,
                "n": int(len(group)),
                "actual_mean_wage": float(group["y_true"].mean()),
                "predicted_mean_wage": float(group["y_pred"].mean()),
                "actual_high_wage_rate": float(group["true_high_wage"].mean()),
                "predicted_high_wage_rate": float(group["predicted_high_wage"].mean()),
                "true_positive_rate": tpr,
                "mae": float(mean_absolute_error(group["y_true"], group["y_pred"])),
                "rmse": float(np.sqrt(mean_squared_error(group["y_true"], group["y_pred"]))),
            }
        )
    return pd.DataFrame(rows).sort_values(["attribute", "group"]).reset_index(drop=True)


def summarize_bias_table(table: pd.DataFrame, model_name: str) -> dict[str, float | str]:
    return {
        "model": model_name,
        "attribute": str(table["attribute"].iloc[0]),
        "n_groups": int(len(table)),
        "demographic_parity_gap": _gap(table["predicted_high_wage_rate"]),
        "demographic_parity_ratio": _safe_ratio(table["predicted_high_wage_rate"]),
        "equal_opportunity_gap": _gap(table["true_positive_rate"]),
        "equal_opportunity_ratio": _safe_ratio(table["true_positive_rate"]),
        "predicted_mean_wage_gap": _gap(table["predicted_mean_wage"]),
        "mae_gap": _gap(table["mae"]),
    }


def evaluate_model_bias(
    frame: pd.DataFrame,
    y_true,
    y_pred,
    wage_threshold: float,
    sensitive_cols: list[str],
    model_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tables = []
    summaries = []
    for col in sensitive_cols:
        table = group_bias_table(frame, y_true, y_pred, col, wage_threshold)
        table.insert(0, "model", model_name)
        tables.append(table)
        summaries.append(summarize_bias_table(table, model_name))

    return pd.concat(tables, ignore_index=True), pd.DataFrame(summaries)
