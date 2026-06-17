"""Frozen LightGBM audit."""

from __future__ import annotations

import json
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedShuffleSplit


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import RANDOM_STATE  # noqa: E402
from src.data import (  # noqa: E402
    LABEL_KEY,
    SENSITIVE_ATTRIBUTE_KEY,
    SENSITIVE_ATTRIBUTE_VALUES,
    categorical_columns,
    feature_columns,
    load_dataset,
    make_stratify_key,
)
from src.metrics import (  # noqa: E402
    CORE_13_METRICS,
    METRIC_DIRECTIONS,
    compare_sliced_metrics,
    compute_metric_bundle,
    improved,
    metrics_to_frame,
)
from src.mitigation import joint_reweighting  # noqa: E402


RESULTS = ROOT / "results"
FROZEN_PATH = RESULTS / "robust_ensemble_frozen_candidate.json"
AUDIT_PATH = RESULTS / "robust_ensemble_frozen_candidate_cv_audit.csv"
SUMMARY_PATH = RESULTS / "robust_ensemble_cv_summary.csv"

# stable improvement tolerances
EPS = {metric: 0.0005 for metric in CORE_13_METRICS}
for metric in [
    "sex_accuracy_gap_abs",
    "sex_auc_gap_abs",
    "selection_rate_gap_abs",
    "false_negative_rate_gap_abs",
    "false_positive_rate_gap_abs",
    "true_positive_rate_gap_abs",
    "equalized_odds_gap",
    "average_odds_gap",
]:
    EPS[metric] = 0.001


@dataclass(frozen=True)
class FrozenSpec:
    # frozen model spec
    params: dict[str, Any]
    include_sex: bool
    weight_mode: str
    boost_group: str
    boost_factor: float


def official_train_split() -> pd.DataFrame:
    # official train split
    df = load_dataset(ROOT / "acsemployment_2018_ca_tx.csv")
    return df.sample(frac=0.8, random_state=RANDOM_STATE).copy()


def repeated_folds(train: pd.DataFrame, folds: int = 5, repeats: int = 3):
    # repeated CV
    splitter = RepeatedStratifiedKFold(
        n_splits=folds,
        n_repeats=repeats,
        random_state=RANDOM_STATE,
    )
    key = make_stratify_key(train)
    for fold_id, (tr_idx, val_idx) in enumerate(splitter.split(train, key), start=1):
        yield fold_id, train.iloc[tr_idx].copy(), train.iloc[val_idx].copy()


def model_cal_split(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    # train/calibration split
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    train_idx, cal_idx = next(splitter.split(df, make_stratify_key(df)))
    return df.iloc[train_idx].copy(), df.iloc[cal_idx].copy()


def prep_x(df: pd.DataFrame, include_sex: bool) -> pd.DataFrame:
    # LightGBM categorical dtypes
    x = df[feature_columns(include_sex=include_sex)].copy()
    for col in categorical_columns(include_sex=include_sex):
        x[col] = x[col].astype("category")
    return x


def sample_weights(df: pd.DataFrame, spec: FrozenSpec) -> np.ndarray | None:
    # joint reweighting
    if spec.weight_mode != "joint":
        return None
    weights = joint_reweighting(df, female_positive_boost=1.0)
    if spec.boost_group in {"Female", "Male"} and spec.boost_factor != 1.0:
        # positive-cell boost
        raw_group = 2.0 if spec.boost_group == "Female" else 1.0
        mask = (df[SENSITIVE_ATTRIBUTE_KEY] == raw_group) & (df[LABEL_KEY] == 1)
        weights = weights.copy()
        weights[mask.to_numpy()] *= spec.boost_factor
        weights = weights / np.mean(weights)
    return weights


def fit_fold_scores(
    fold_id: int,
    fold_train: pd.DataFrame,
    fold_val: pd.DataFrame,
    spec: FrozenSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from lightgbm import LGBMClassifier, early_stopping

    # fold train/calibration
    model_df, cal_df = model_cal_split(fold_train, RANDOM_STATE + fold_id)

    # frozen LightGBM
    model = LGBMClassifier(
        objective="binary",
        random_state=RANDOM_STATE + 101 * fold_id,
        n_jobs=12,
        verbosity=-1,
        **spec.params,
    )
    model.fit(
        prep_x(model_df, spec.include_sex),
        model_df[LABEL_KEY].astype(int),
        sample_weight=sample_weights(model_df, spec),
        eval_set=[(prep_x(cal_df, spec.include_sex), cal_df[LABEL_KEY].astype(int))],
        eval_metric="auc",
        callbacks=[early_stopping(60, verbose=False)],
    )

    # sigmoid calibration
    raw_cal = model.predict_proba(prep_x(cal_df, spec.include_sex))[:, 1]
    raw_val = model.predict_proba(prep_x(fold_val, spec.include_sex))[:, 1]
    calibrator = LogisticRegression(solver="lbfgs", random_state=RANDOM_STATE)
    calibrator.fit(raw_cal.reshape(-1, 1), cal_df[LABEL_KEY].astype(int))
    scores = calibrator.predict_proba(raw_val.reshape(-1, 1))[:, 1]
    y_val = fold_val[LABEL_KEY].to_numpy(dtype=int)
    sensitive = fold_val[SENSITIVE_ATTRIBUTE_KEY].map(SENSITIVE_ATTRIBUTE_VALUES).to_numpy()
    return np.clip(scores, 1e-7, 1 - 1e-7), y_val, sensitive


def load_fold_baselines() -> dict[int, dict[str, float]]:
    # fold-local benchmark
    path = RESULTS / "robust_ensemble_fold_metrics.csv"
    if not path.exists():
        raise FileNotFoundError(
            "results/robust_ensemble_fold_metrics.csv is required to reuse the "
            "fold-local Keras benchmark baseline metrics for the CV audit."
        )
    old = pd.read_csv(path)
    baselines: dict[int, dict[str, float]] = {}
    for fold, frame in old.groupby("fold"):
        # reconstruct baseline from margins
        row = frame.iloc[0]
        metrics: dict[str, float] = {}
        for metric in CORE_13_METRICS:
            candidate_value = float(row[f"metric_{metric}"])
            margin = float(row[f"margin_{metric}"])
            if METRIC_DIRECTIONS[metric] == "high":
                metrics[metric] = candidate_value - margin
            else:
                metrics[metric] = candidate_value + margin
        baselines[int(fold)] = metrics
    return baselines


def signed_margins(metrics: dict[str, float], baseline: dict[str, float]) -> dict[str, float]:
    # direction-normalized margins
    margins: dict[str, float] = {}
    for metric in CORE_13_METRICS:
        if METRIC_DIRECTIONS[metric] == "high":
            margins[metric] = metrics[metric] - baseline[metric]
        else:
            margins[metric] = baseline[metric] - metrics[metric]
    return margins


def improved_count(margins: dict[str, float]) -> int:
    # robust count
    return int(sum(margins[m] > EPS[m] for m in CORE_13_METRICS))


def load_frozen() -> tuple[dict[str, Any], FrozenSpec]:
    # frozen json
    frozen = json.loads(FROZEN_PATH.read_text())
    base = frozen["base_specs"][0]
    return frozen, FrozenSpec(
        params=base["params"],
        include_sex=bool(base["include_sex"]),
        weight_mode=str(base.get("weight_mode", "none")),
        boost_group=str(base.get("boost_group", "none")),
        boost_factor=float(base.get("boost_factor", 1.0)),
    )


def run_cv_audit() -> tuple[pd.DataFrame, dict[str, float]]:
    # frozen setup
    frozen, spec = load_frozen()
    default_threshold = float(frozen["thresholds"].get("global", 0.5))
    thresholds = (
        {k: float(v) for k, v in frozen["thresholds"].items() if k in {"Male", "Female"}}
        if frozen.get("postprocess") == "group_threshold"
        else None
    )
    train = official_train_split()
    baselines = load_fold_baselines()
    rows: list[dict[str, Any]] = []

    for fold_id, fold_train, fold_val in repeated_folds(train):
        # fold audit
        print(f"Auditing frozen candidate on fold {fold_id}/15", flush=True)
        scores, y_val, sensitive = fit_fold_scores(fold_id, fold_train, fold_val, spec)
        bundle = compute_metric_bundle(
            y_val,
            scores,
            sensitive,
            thresholds=thresholds,
            default_threshold=default_threshold,
            model_name="Robust_Ensemble_Frozen_CV_Audit",
            split=f"fold_{fold_id}",
        )
        baseline = baselines[fold_id]
        margins = signed_margins(bundle.overall, baseline)
        row: dict[str, Any] = {
            "fold": fold_id,
            "candidate_id": frozen["candidate_id"],
            "calibration": frozen["calibration"],
            "postprocess": frozen["postprocess"],
            "threshold_global": default_threshold,
            "threshold_male": frozen["thresholds"].get("Male", default_threshold),
            "threshold_female": frozen["thresholds"].get("Female", default_threshold),
            "train_rows": len(fold_train),
            "validation_rows": len(fold_val),
            "baseline_source": "reconstructed_fold_local_keras_from_robust_ensemble_fold_metrics",
            "improved_count": improved_count(margins),
            "signed_margin_sum": float(sum(margins.values())),
            "utility_loss_vs_fold_baseline": float(baseline["accuracy"] - bundle.overall["accuracy"]),
        }
        for metric in CORE_13_METRICS:
            row[f"baseline_{metric}"] = baseline[metric]
            row[f"metric_{metric}"] = bundle.overall[metric]
            row[f"margin_{metric}"] = margins[metric]
        rows.append(row)

    # audit table
    audit = pd.DataFrame(rows)
    audit.to_csv(AUDIT_PATH, index=False)

    # audit summary
    stats = {
        "cv_audit_fold_count": float(len(audit)),
        "cv_audit_mean_improved_count": float(audit["improved_count"].mean()),
        "cv_audit_min_improved_count": float(audit["improved_count"].min()),
        "cv_audit_std_improved_count": float(audit["improved_count"].std(ddof=1)),
        "cv_audit_mean_signed_margin_sum": float(audit["signed_margin_sum"].mean()),
        "cv_audit_mean_utility_loss_vs_fold_baseline": float(audit["utility_loss_vs_fold_baseline"].mean()),
    }
    for metric in CORE_13_METRICS:
        stats[f"cv_audit_mean_{metric}"] = float(audit[f"metric_{metric}"].mean())
    return audit, stats


def update_frozen_and_summary(audit: pd.DataFrame, stats: dict[str, float]) -> None:
    # frozen metadata
    frozen = json.loads(FROZEN_PATH.read_text())
    frozen.update(stats)
    frozen["cv_mean_improved_count"] = stats["cv_audit_mean_improved_count"]
    frozen["cv_min_improved_count"] = stats["cv_audit_min_improved_count"]
    frozen["cv_std_improved_count"] = stats["cv_audit_std_improved_count"]
    frozen["cv_lower_confidence_count"] = (
        stats["cv_audit_mean_improved_count"] - stats["cv_audit_std_improved_count"]
    )
    frozen["cv_mean_signed_margin_sum"] = stats["cv_audit_mean_signed_margin_sum"]
    frozen["cv_mean_accuracy"] = stats["cv_audit_mean_accuracy"]
    frozen["cv_mean_auc"] = stats["cv_audit_mean_auc"]
    frozen["cv_mean_balanced_accuracy"] = stats["cv_audit_mean_balanced_accuracy"]
    frozen["cv_mean_equalized_odds_gap"] = stats["cv_audit_mean_equalized_odds_gap"]
    frozen["cv_mean_average_odds_gap"] = stats["cv_audit_mean_average_odds_gap"]
    frozen["cv_mean_selection_rate_gap"] = stats["cv_audit_mean_selection_rate_gap_abs"]
    frozen["cv_audit_note"] = (
        "Post-freeze audit of the unchanged frozen candidate across the actual "
        "5 folds x 3 repeats inside the official training split."
    )
    FROZEN_PATH.write_text(json.dumps(frozen, indent=2))

    if SUMMARY_PATH.exists():
        # summary patch
        summary = pd.read_csv(SUMMARY_PATH)
        mask = summary["candidate_id"] == frozen["candidate_id"]
        if mask.any():
            idx = summary.index[mask][0]
            summary.loc[idx, "mean_improved_count"] = stats["cv_audit_mean_improved_count"]
            summary.loc[idx, "min_improved_count"] = stats["cv_audit_min_improved_count"]
            summary.loc[idx, "std_improved_count"] = stats["cv_audit_std_improved_count"]
            summary.loc[idx, "mean_signed_margin_sum"] = stats["cv_audit_mean_signed_margin_sum"]
            summary.loc[idx, "mean_utility_loss_vs_fold_baseline"] = stats[
                "cv_audit_mean_utility_loss_vs_fold_baseline"
            ]
            summary.loc[idx, "lower_confidence_improved_count"] = (
                stats["cv_audit_mean_improved_count"] - stats["cv_audit_std_improved_count"]
            )
            summary.loc[idx, "fold_count"] = int(stats["cv_audit_fold_count"])
            summary.loc[idx, "raw_row_count"] = int(stats["cv_audit_fold_count"])
            summary.loc[idx, "recomputed_mean_improved_count"] = stats["cv_audit_mean_improved_count"]
            summary.loc[idx, "recomputed_min_improved_count"] = stats["cv_audit_min_improved_count"]
            summary.loc[idx, "recomputed_std_improved_count"] = stats["cv_audit_std_improved_count"]
            for metric in CORE_13_METRICS:
                summary.loc[idx, f"metric_{metric}_mean"] = audit[f"metric_{metric}"].mean()
                summary.loc[idx, f"margin_{metric}_mean"] = audit[f"margin_{metric}"].mean()
                summary.loc[idx, f"margin_{metric}_min"] = audit[f"margin_{metric}"].min()
            summary.loc[idx, "cv_audit_fold_count"] = int(stats["cv_audit_fold_count"])
            summary.loc[idx, "cv_audit_mean_improved_count"] = stats["cv_audit_mean_improved_count"]
            summary.loc[idx, "cv_audit_min_improved_count"] = stats["cv_audit_min_improved_count"]
            summary.loc[idx, "cv_audit_std_improved_count"] = stats["cv_audit_std_improved_count"]
            summary.loc[idx, "cv_audit_note"] = "post_freeze_fixed_candidate_audit"
        summary.to_csv(SUMMARY_PATH, index=False)


def canonicalize_results(stats: dict[str, float]) -> None:
    # canonical filenames
    copy_pairs = [
        ("robust_ensemble_comparison_13_metrics.csv", "comparison_13_metrics.csv"),
        ("robust_ensemble_final_test_diagnostics.csv", "final_test_diagnostics.csv"),
        ("robust_ensemble_proposed_metrics.csv", "proposed_metrics.csv"),
        ("robust_ensemble_predictions_proposed.csv", "predictions_proposed.csv"),
        ("robust_ensemble_predictions_proposed.csv", "robust_ensemble_predictions.csv"),
    ]
    for src_name, dst_name in copy_pairs:
        src = RESULTS / src_name
        if src.exists():
            shutil.copy2(src, RESULTS / dst_name)

    official_group = RESULTS / "official_benchmark_group_metrics.csv"
    proposed_group = RESULTS / "robust_ensemble_group_metrics.csv"
    if official_group.exists() and proposed_group.exists():
        # combined group table
        combined = pd.concat(
            [pd.read_csv(official_group), pd.read_csv(proposed_group)],
            ignore_index=True,
        )
        combined.to_csv(RESULTS / "group_metrics_official_benchmark_vs_proposed.csv", index=False)

    # selected model table
    frozen = json.loads(FROZEN_PATH.read_text())
    selected = pd.DataFrame(
        [
            {
                "selected_candidate": frozen["candidate_id"],
                "threshold_male": frozen["thresholds"]["Male"],
                "threshold_female": frozen["thresholds"]["Female"],
                "threshold_global": frozen["thresholds"]["global"],
                "include_sex": bool(frozen["base_specs"][0]["include_sex"]),
                "objective": "sliced_rule_group_threshold_then_post_freeze_audit",
                "validation_improved_count": frozen.get("cv_audit_mean_improved_count", frozen.get("cv_mean_improved_count")),
                "official_holdout_used_for_selection": False,
            }
        ]
    )
    selected.to_csv(RESULTS / "selected_model.csv", index=False)


def _gap_comparison_frame(benchmark, proposed) -> pd.DataFrame:
    # gap audit comparison
    rows = []
    for metric in CORE_13_METRICS:
        direction = METRIC_DIRECTIONS[metric]
        bench = benchmark.overall[metric]
        prop = proposed.overall[metric]
        rows.append(
            {
                "metric": metric,
                "benchmark_value": bench,
                "proposed_value": prop,
                "high_is_better": direction == "high",
                "low_is_better": direction == "low",
                "improved": improved(prop, bench, direction),
                "benchmark_source": "official",
            }
        )
    return pd.DataFrame(rows)


def recompute_final_outputs() -> tuple[int, int]:
    # final thresholds
    frozen = json.loads(FROZEN_PATH.read_text())
    default_threshold = float(frozen.get("thresholds", {}).get("global", 0.5))
    thresholds = (
        {k: float(v) for k, v in frozen["thresholds"].items() if k in {"Male", "Female"}}
        if frozen.get("postprocess") == "group_threshold"
        else None
    )

    # saved predictions
    benchmark_pred = pd.read_csv(RESULTS / "official_benchmark_predictions.csv")
    proposed_pred = pd.read_csv(RESULTS / "robust_ensemble_predictions_proposed.csv")

    # benchmark bundle
    benchmark = compute_metric_bundle(
        benchmark_pred["y_true"],
        benchmark_pred["y_score"],
        benchmark_pred["SEX"],
        default_threshold=0.5,
        model_name="Official_Keras_Benchmark",
        split="test",
    )

    # proposed bundle
    proposed = compute_metric_bundle(
        proposed_pred["y_true"],
        proposed_pred["y_score"],
        proposed_pred["SEX"],
        thresholds=thresholds,
        default_threshold=default_threshold,
        model_name="Robust_Ensemble_Proposed",
        split="official_holdout",
    )

    # prediction exports
    pred = proposed.predictions.copy()
    if "row_index" in proposed_pred.columns:
        pred.insert(0, "row_index", proposed_pred["row_index"].to_numpy())

    pred.to_csv(RESULTS / "robust_ensemble_predictions_proposed.csv", index=False)
    pred.to_csv(RESULTS / "predictions_proposed.csv", index=False)
    metrics_to_frame(proposed, "Robust_Ensemble_Proposed", "official_holdout").to_csv(
        RESULTS / "robust_ensemble_proposed_metrics.csv", index=False
    )
    metrics_to_frame(proposed, "Robust_Ensemble_Proposed", "official_holdout").to_csv(
        RESULTS / "proposed_metrics.csv", index=False
    )
    proposed.group.to_csv(RESULTS / "robust_ensemble_group_metrics.csv", index=False)
    proposed.group.to_csv(RESULTS / "proposed_group_metrics.csv", index=False)
    proposed.confusion.to_csv(RESULTS / "robust_ensemble_confusion_by_sex.csv", index=False)
    proposed.confusion.to_csv(RESULTS / "proposed_confusion_by_sex.csv", index=False)

    # benchmark exports
    metrics_to_frame(benchmark, "Official_Keras_Benchmark", "test").to_csv(
        RESULTS / "official_benchmark_metrics.csv", index=False
    )
    benchmark.group.to_csv(RESULTS / "official_benchmark_group_metrics.csv", index=False)
    benchmark.confusion.to_csv(RESULTS / "official_benchmark_confusion_by_sex.csv", index=False)

    # combined groups
    combined_group = pd.concat([benchmark.group, proposed.group], ignore_index=True)
    combined_group.to_csv(RESULTS / "group_metrics_official_benchmark_vs_proposed.csv", index=False)

    # gap audit
    gap_comp = _gap_comparison_frame(benchmark, proposed)
    gap_comp.to_csv(RESULTS / "gap_comparison_13_metrics.csv", index=False)
    gap_comp.to_csv(RESULTS / "robust_ensemble_gap_comparison_13_metrics.csv", index=False)

    # sliced rule
    sliced_comp = compare_sliced_metrics(benchmark.group, proposed.group)
    sliced_comp.to_csv(RESULTS / "comparison_13_metrics.csv", index=False)
    sliced_comp.to_csv(RESULTS / "sliced_13_metrics.csv", index=False)
    sliced_comp.to_csv(RESULTS / "robust_ensemble_comparison_13_metrics.csv", index=False)

    gap_count = int(gap_comp["improved"].sum())
    sliced_count = int(sliced_comp["improved"].sum())

    # diagnostics
    diag = {
        "candidate_id": frozen["candidate_id"],
        "final_sliced_count": sliced_count,
        "final_gap_count": gap_count,
        "official_holdout_used_for_selection": False,
        "threshold_male": frozen["thresholds"].get("Male", default_threshold),
        "threshold_female": frozen["thresholds"].get("Female", default_threshold),
        "threshold_global": default_threshold,
    }
    for metric in CORE_13_METRICS:
        diag[f"benchmark_gap_{metric}"] = benchmark.overall[metric]
        diag[f"proposed_gap_{metric}"] = proposed.overall[metric]
    pd.DataFrame([diag]).to_csv(RESULTS / "final_test_diagnostics.csv", index=False)
    pd.DataFrame([diag]).to_csv(RESULTS / "robust_ensemble_final_test_diagnostics.csv", index=False)

    return sliced_count, gap_count


def main() -> None:
    # full audit path
    RESULTS.mkdir(exist_ok=True)
    audit, stats = run_cv_audit()
    update_frozen_and_summary(audit, stats)
    canonicalize_results(stats)
    sliced_count, gap_count = recompute_final_outputs()
    canonicalize_results(stats)
    print("FROZEN_CANDIDATE_CV_AUDIT_COMPLETE")
    print(f"FINAL_SLICED_IMPROVED_COUNT={sliced_count}/13")
    print(f"FINAL_GAP_IMPROVED_COUNT={gap_count}/13")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
