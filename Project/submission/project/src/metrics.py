"""Metric utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


# gap audit metrics
CORE_13_METRICS = [
    "accuracy",
    "balanced_accuracy",
    "auc",
    "f1",
    "precision",
    "sex_accuracy_gap_abs",
    "sex_auc_gap_abs",
    "selection_rate_gap_abs",
    "false_negative_rate_gap_abs",
    "false_positive_rate_gap_abs",
    "true_positive_rate_gap_abs",
    "equalized_odds_gap",
    "average_odds_gap",
]

# sliced scorecard metrics
TA_SLICE_13_METRICS = [
    "example_count",
    "accuracy",
    "balanced_accuracy",
    "auc",
    "f1",
    "precision",
    "recall",
    "false_negative_rate",
    "false_positive_rate",
    "true_negative_rate",
    "true_positive_rate",
    "negative_predictive_value",
    "error_rate",
]

# metric directions
METRIC_DIRECTIONS = {
    "example_count": "equal",
    "accuracy": "high",
    "balanced_accuracy": "high",
    "auc": "high",
    "f1": "high",
    "precision": "high",
    "sex_accuracy_gap_abs": "low",
    "sex_auc_gap_abs": "low",
    "selection_rate_gap_abs": "low",
    "false_negative_rate_gap_abs": "low",
    "false_positive_rate_gap_abs": "low",
    "true_positive_rate_gap_abs": "low",
    "equalized_odds_gap": "low",
    "average_odds_gap": "low",
    "negative_predictive_value_gap_abs": "low",
    "positive_predictive_value_gap_abs": "low",
    "error_rate_gap_abs": "low",
    "log_loss": "low",
    "recall": "high",
    "true_negative_rate": "high",
    "true_positive_rate": "high",
    "false_negative_rate": "low",
    "false_positive_rate": "low",
    "negative_predictive_value": "high",
    "positive_predictive_value": "high",
    "error_rate": "low",
}


@dataclass(frozen=True)
class MetricBundle:
    # shared metric artifact
    overall: dict[str, float]
    group: pd.DataFrame
    confusion: pd.DataFrame
    predictions: pd.DataFrame


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def _group_threshold_predictions(
    y_score: np.ndarray,
    sensitive: np.ndarray,
    thresholds: Mapping[str, float] | None,
    default_threshold: float,
) -> np.ndarray:
    if not thresholds:
        return (y_score >= default_threshold).astype(int)
    cutoffs = np.full_like(y_score, default_threshold, dtype=float)
    for group, threshold in thresholds.items():
        cutoffs[sensitive == group] = float(threshold)
    return (y_score >= cutoffs).astype(int)


def compute_metric_bundle(
    y_true,
    y_score,
    sensitive,
    *,
    thresholds: Mapping[str, float] | None = None,
    default_threshold: float = 0.5,
    model_name: str = "model",
    split: str = "test",
) -> MetricBundle:
    # arrays
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float).reshape(-1)
    y_score = np.clip(y_score, 1e-7, 1 - 1e-7)
    sensitive = np.asarray(sensitive)

    # thresholding
    y_pred = _group_threshold_predictions(
        y_score, sensitive, thresholds=thresholds, default_threshold=default_threshold
    )

    # overall utility
    overall = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "auc": _safe_auc(y_true, y_score),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "log_loss": float(log_loss(y_true, y_score, labels=[0, 1])),
        "selection_rate": float(np.mean(y_pred)),
        "positive_rate": float(np.mean(y_true)),
    }

    group_rows: list[dict[str, float | str | int]] = []
    confusion_rows: list[dict[str, float | str | int]] = []
    for group in ["Male", "Female"]:
        # group slice
        mask = sensitive == group
        gy_true = y_true[mask]
        gy_pred = y_pred[mask]
        gy_score = y_score[mask]

        # confusion terms
        tn, fp, fn, tp = confusion_matrix(gy_true, gy_pred, labels=[0, 1]).ravel()
        tpr = _safe_div(tp, tp + fn)
        fpr = _safe_div(fp, fp + tn)
        fnr = _safe_div(fn, fn + tp)
        tnr = _safe_div(tn, tn + fp)
        ppv = _safe_div(tp, tp + fp)
        npv = _safe_div(tn, tn + fn)
        precision = ppv
        recall = tpr
        f1 = _safe_div(2 * precision * recall, precision + recall)
        accuracy = float(accuracy_score(gy_true, gy_pred)) if len(gy_true) else float("nan")
        group_rows.append(
            {
                "model": model_name,
                "split": split,
                "group": group,
                "n": int(mask.sum()),
                "example_count": int(mask.sum()),
                "positive_rate": float(np.mean(gy_true)) if len(gy_true) else float("nan"),
                "accuracy": accuracy,
                "balanced_accuracy": float(0.5 * (tpr + tnr)),
                "auc": _safe_auc(gy_true, gy_score),
                "f1": float(f1),
                "precision": float(precision),
                "recall": float(recall),
                "selection_rate": float(np.mean(gy_pred)) if len(gy_pred) else float("nan"),
                "true_positive_rate": tpr,
                "false_positive_rate": fpr,
                "false_negative_rate": fnr,
                "true_negative_rate": tnr,
                "positive_predictive_value": ppv,
                "negative_predictive_value": npv,
                "error_rate": 1.0 - accuracy,
            }
        )
        confusion_rows.append(
            {
                "model": model_name,
                "split": split,
                "group": group,
                "TP": int(tp),
                "FP": int(fp),
                "TN": int(tn),
                "FN": int(fn),
            }
        )

    group_df = pd.DataFrame(group_rows)
    confusion_df = pd.DataFrame(confusion_rows)

    male = group_df[group_df["group"] == "Male"].iloc[0]
    female = group_df[group_df["group"] == "Female"].iloc[0]

    # absolute fairness gaps
    gap_map = {
        "sex_accuracy_gap_abs": ("accuracy",),
        "sex_auc_gap_abs": ("auc",),
        "selection_rate_gap_abs": ("selection_rate",),
        "false_negative_rate_gap_abs": ("false_negative_rate",),
        "false_positive_rate_gap_abs": ("false_positive_rate",),
        "true_positive_rate_gap_abs": ("true_positive_rate",),
        "negative_predictive_value_gap_abs": ("negative_predictive_value",),
        "positive_predictive_value_gap_abs": ("positive_predictive_value",),
        "error_rate_gap_abs": ("error_rate",),
    }
    for gap_name, (column,) in gap_map.items():
        overall[gap_name] = float(abs(float(male[column]) - float(female[column])))
    overall["equalized_odds_gap"] = float(
        max(overall["false_positive_rate_gap_abs"], overall["true_positive_rate_gap_abs"])
    )
    overall["average_odds_gap"] = float(
        0.5
        * (overall["false_positive_rate_gap_abs"] + overall["true_positive_rate_gap_abs"])
    )

    # prediction artifact
    pred_df = pd.DataFrame(
        {
            "model": model_name,
            "split": split,
            "y_true": y_true,
            "y_score": y_score,
            "y_pred": y_pred,
            "SEX": sensitive,
        }
    )
    for group in ["Male", "Female"]:
        pred_df[f"threshold_{group}"] = (
            thresholds.get(group, default_threshold) if thresholds else default_threshold
        )

    return MetricBundle(overall=overall, group=group_df, confusion=confusion_df, predictions=pred_df)


def metrics_to_frame(bundle: MetricBundle, model_name: str, split: str) -> pd.DataFrame:
    # long-format metrics
    rows = []
    for metric, value in bundle.overall.items():
        direction = METRIC_DIRECTIONS.get(metric, "high")
        rows.append(
            {
                "model": model_name,
                "split": split,
                "group": "overall",
                "metric": metric,
                "value": value,
                "direction": direction,
                "high_is_better": direction == "high",
                "low_is_better": direction == "low",
            }
        )
    return pd.DataFrame(rows)


def improved(candidate: float, benchmark: float, direction: str, tol: float = 1e-12) -> bool:
    # direction-aware pass
    if pd.isna(candidate) or pd.isna(benchmark):
        return False
    if direction == "equal":
        return bool(abs(candidate - benchmark) <= tol)
    if direction == "high":
        return bool(candidate > benchmark + tol)
    return bool(candidate < benchmark - tol)


def compare_core_metrics(
    benchmark: Mapping[str, float],
    proposed: Mapping[str, float],
    *,
    mindiff: Mapping[str, float] | None = None,
    proposed_validation: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    # gap audit scorecard
    rows = []
    for metric in CORE_13_METRICS:
        direction = METRIC_DIRECTIONS[metric]
        bench_value = benchmark.get(metric, float("nan"))
        proposed_value = proposed.get(metric, float("nan"))
        validation_value = (
            proposed_validation.get(metric, float("nan"))
            if proposed_validation is not None
            else float("nan")
        )
        rows.append(
            {
                "metric": metric,
                "direction": direction,
                "high_is_better": direction == "high",
                "low_is_better": direction == "low",
                "benchmark": bench_value,
                "mindiff": (mindiff or {}).get(metric, float("nan")),
                "proposed_validation": validation_value,
                "proposed_test": proposed_value,
                "improved_validation": improved(validation_value, bench_value, direction)
                if proposed_validation is not None
                else False,
                "improved_test": improved(proposed_value, bench_value, direction),
            }
        )
    return pd.DataFrame(rows)


def compare_sliced_metrics(
    benchmark_group: pd.DataFrame,
    proposed_group: pd.DataFrame,
    *,
    tol: float = 1e-12,
) -> pd.DataFrame:
    # sliced rule: Male pass and Female pass
    rows = []
    benchmark = benchmark_group.set_index("group")
    proposed = proposed_group.set_index("group")
    for metric in TA_SLICE_13_METRICS:
        # both slices required
        direction = METRIC_DIRECTIONS[metric]
        male_bench = float(benchmark.loc["Male", metric])
        male_prop = float(proposed.loc["Male", metric])
        female_bench = float(benchmark.loc["Female", metric])
        female_prop = float(proposed.loc["Female", metric])
        male_improved = improved(male_prop, male_bench, direction, tol=tol)
        female_improved = improved(female_prop, female_bench, direction, tol=tol)
        rows.append(
            {
                "metric": metric,
                "direction": direction,
                "high_is_better": direction == "high",
                "low_is_better": direction == "low",
                "equal_is_pass": direction == "equal",
                "benchmark_male": male_bench,
                "proposed_male": male_prop,
                "improved_male": male_improved,
                "benchmark_female": female_bench,
                "proposed_female": female_prop,
                "improved_female": female_improved,
                "improved": bool(male_improved and female_improved),
                "benchmark_source": "official",
            }
        )
    return pd.DataFrame(rows)


def core_improved_count(comparison: pd.DataFrame, column: str = "improved_test") -> int:
    return int(comparison[column].fillna(False).astype(bool).sum())


def objective_value(metrics: Mapping[str, float], objective: str) -> float:
    # utility terms
    acc = float(metrics.get("accuracy", 0.0))
    bal = float(metrics.get("balanced_accuracy", 0.0))
    auc = float(metrics.get("auc", 0.0))
    f1 = float(metrics.get("f1", 0.0))
    fnr_gap = float(metrics.get("false_negative_rate_gap_abs", 1.0))
    fpr_gap = float(metrics.get("false_positive_rate_gap_abs", 1.0))
    sr_gap = float(metrics.get("selection_rate_gap_abs", 1.0))
    eo_gap = float(metrics.get("equalized_odds_gap", 1.0))

    utility = 1.2 * acc + 0.8 * bal + 0.8 * auc + 0.4 * f1

    # fairness priority
    if objective == "fnr_priority":
        return utility - 6.0 * fnr_gap - 2.0 * eo_gap - 1.0 * sr_gap
    if objective == "demographic_parity_priority":
        return utility - 6.0 * sr_gap - 1.5 * eo_gap - 1.0 * fnr_gap
    if objective == "equalized_odds_priority":
        return utility - 5.0 * eo_gap - 2.0 * fnr_gap - 1.0 * fpr_gap
    return utility - 2.0 * fnr_gap - 2.0 * fpr_gap - 2.0 * sr_gap - 2.0 * eo_gap
