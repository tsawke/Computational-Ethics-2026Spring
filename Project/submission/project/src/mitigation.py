"""Mitigation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import RANDOM_STATE
from .data import (
    LABEL_KEY,
    SENSITIVE_ATTRIBUTE_KEY,
    SplitData,
    categorical_columns,
    feature_columns,
    split_xy,
)
from .metrics import (
    CORE_13_METRICS,
    METRIC_DIRECTIONS,
    compare_core_metrics,
    compute_metric_bundle,
    core_improved_count,
    metrics_to_frame,
    objective_value,
)


# threshold objectives
THRESHOLD_OBJECTIVES = [
    "utility_fairness_balanced",
    "fnr_priority",
    "demographic_parity_priority",
    "equalized_odds_priority",
]


@dataclass
class CandidateResult:
    # validation-selected candidate
    name: str
    estimator: Any
    include_sex: bool
    objective: str
    thresholds: dict[str, float]
    validation_metrics: dict[str, float]
    validation_score: float
    validation_improved_count: int
    test_metrics: dict[str, float] | None = None


def make_preprocessor(include_sex: bool = True) -> ColumnTransformer:
    # tabular preprocessing
    cats = categorical_columns(include_sex=include_sex)
    return ColumnTransformer(
        transformers=[
            ("age", StandardScaler(), ["AGEP"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def joint_reweighting(
    train_df: pd.DataFrame,
    *,
    female_positive_boost: float = 1.0,
) -> np.ndarray:
    # SEX x label cells
    cells = train_df.groupby([SENSITIVE_ATTRIBUTE_KEY, LABEL_KEY], observed=True).size()
    target = float(len(train_df)) / max(len(cells), 1)
    weights = np.ones(len(train_df), dtype=float)
    for (sex, label), count in cells.items():
        mask = (train_df[SENSITIVE_ATTRIBUTE_KEY] == sex) & (train_df[LABEL_KEY] == label)
        cell_weight = target / float(count)

        # Female-positive guardrail
        if sex == 2.0 and int(label) == 1:
            cell_weight *= female_positive_boost
        weights[mask.to_numpy()] = cell_weight
    return weights / np.mean(weights)


def _import_lightgbm():
    # optional dependency
    try:
        from lightgbm import LGBMClassifier

        return LGBMClassifier
    except Exception:
        return None


def _import_catboost():
    # optional dependency
    try:
        from catboost import CatBoostClassifier

        return CatBoostClassifier
    except Exception:
        return None


def _candidate_specs() -> list[dict[str, Any]]:
    # model grid
    specs: list[dict[str, Any]] = []
    LGBMClassifier = _import_lightgbm()
    if LGBMClassifier is not None:
        for variant, params in [
            (
                "fast",
                {
                    "n_estimators": 260,
                    "learning_rate": 0.065,
                    "num_leaves": 31,
                    "min_child_samples": 90,
                    "reg_alpha": 0.04,
                    "reg_lambda": 0.25,
                },
            ),
            (
                "deep",
                {
                    "n_estimators": 420,
                    "learning_rate": 0.045,
                    "num_leaves": 63,
                    "min_child_samples": 70,
                    "reg_alpha": 0.02,
                    "reg_lambda": 0.15,
                },
            ),
        ]:
            specs.append(
                {
                    "family": "lightgbm",
                    "variant": variant,
                    "factory": lambda p=params: LGBMClassifier(
                        objective="binary",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                        verbosity=-1,
                        **p,
                    ),
                }
            )

    CatBoostClassifier = _import_catboost()
    if CatBoostClassifier is not None:
        # optional CatBoost branch
        for variant, params in [
            ("balanced", {"iterations": 220, "depth": 6, "learning_rate": 0.075, "l2_leaf_reg": 4.0}),
        ]:
            specs.append(
                {
                    "family": "catboost",
                    "variant": variant,
                    "factory": lambda p=params: CatBoostClassifier(
                        loss_function="Logloss",
                        eval_metric="AUC",
                        random_seed=RANDOM_STATE,
                        verbose=False,
                        allow_writing_files=False,
                        thread_count=-1,
                        **p,
                    ),
                }
            )

    if not specs:
        # sklearn fallback
        specs.append(
            {
                "family": "hist_gradient_boosting",
                "variant": "fallback",
                "factory": lambda: HistGradientBoostingClassifier(
                    learning_rate=0.06,
                    max_iter=250,
                    max_leaf_nodes=31,
                    l2_regularization=0.04,
                    random_state=RANDOM_STATE,
                ),
            }
        )
    return specs


def _fit_estimator(
    estimator: Any,
    train_df: pd.DataFrame,
    include_sex: bool,
    sample_weight: np.ndarray | None,
) -> Any:
    # X/y split
    x_train, y_train, _ = split_xy(train_df, include_sex=include_sex)

    # CatBoost categorical route
    if estimator.__class__.__module__.startswith("catboost"):
        x_train = x_train.copy()
        for col in categorical_columns(include_sex=include_sex):
            x_train[col] = x_train[col].astype(int).astype(str)
        cat_cols = [x_train.columns.get_loc(c) for c in categorical_columns(include_sex=include_sex)]
        estimator.fit(x_train, y_train, sample_weight=sample_weight, cat_features=cat_cols)
        return estimator

    # LightGBM categorical route
    if estimator.__class__.__module__.startswith("lightgbm"):
        x_train = x_train.copy()
        for col in categorical_columns(include_sex=include_sex):
            x_train[col] = x_train[col].astype("category")
        estimator.fit(x_train, y_train, sample_weight=sample_weight)
        return estimator

    # sklearn pipeline route
    pipe = Pipeline(
        [
            ("preprocess", make_preprocessor(include_sex=include_sex)),
            ("model", estimator),
        ]
    )
    fit_kwargs = {}
    if sample_weight is not None:
        fit_kwargs["model__sample_weight"] = sample_weight
    pipe.fit(x_train, y_train, **fit_kwargs)
    return pipe


def _predict_proba(estimator: Any, df: pd.DataFrame, include_sex: bool) -> np.ndarray:
    # probability scores
    x, _, _ = split_xy(df, include_sex=include_sex)
    if estimator.__class__.__module__.startswith("catboost"):
        x = x.copy()
        for col in categorical_columns(include_sex=include_sex):
            x[col] = x[col].astype(int).astype(str)
    if estimator.__class__.__module__.startswith("lightgbm"):
        x = x.copy()
        for col in categorical_columns(include_sex=include_sex):
            x[col] = x[col].astype("category")
    return np.asarray(estimator.predict_proba(x)[:, 1], dtype=float)


def _threshold_grid(
    y_true: np.ndarray,
    y_score: np.ndarray,
    sensitive: np.ndarray,
    *,
    objective: str,
    benchmark: dict[str, float] | None,
) -> tuple[dict[str, float], dict[str, float], float, int]:
    # base thresholds
    base_grid = np.asarray([0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65])
    quantile_grid = []
    for group in ["Male", "Female"]:
        scores = y_score[sensitive == group]
        if len(scores):
            quantile_grid.extend(np.quantile(scores, [0.40, 0.50, 0.60]))
    grid = np.unique(np.round(np.clip(np.concatenate([base_grid, np.asarray(quantile_grid)]), 0.10, 0.90), 3))

    best_thresholds = {"Male": 0.5, "Female": 0.5}
    best_metrics: dict[str, float] = {}
    best_value = -1e18
    best_improved_count = 0

    # group threshold pairs
    pairs = {(float(t), float(t)) for t in grid}
    core_grid = [0.40, 0.45, 0.50, 0.55, 0.60]
    pairs.update((m, f) for m in core_grid for f in core_grid)
    pairs.update({(0.55, 0.45), (0.60, 0.45), (0.50, 0.40), (0.45, 0.55), (0.40, 0.60)})

    for male_t, female_t in sorted(pairs):
        # validation bundle
        thresholds = {"Male": float(male_t), "Female": float(female_t)}
        bundle = compute_metric_bundle(
            y_true,
            y_score,
            sensitive,
            thresholds=thresholds,
            model_name="candidate",
            split="validation",
        )
        metrics = bundle.overall
        improved_count = 0
        if benchmark:
            # count vs benchmark
            for metric in CORE_13_METRICS:
                direction = METRIC_DIRECTIONS[metric]
                if direction == "high" and metrics[metric] > benchmark[metric]:
                    improved_count += 1
                elif direction == "low" and metrics[metric] < benchmark[metric]:
                    improved_count += 1
        value = 1000.0 * improved_count + objective_value(metrics, objective)
        value += 0.002 * float(metrics.get("accuracy", 0.0)) + 0.001 * float(metrics.get("auc", 0.0))
        if value > best_value:
            best_thresholds = thresholds
            best_metrics = dict(metrics)
            best_value = float(value)
            best_improved_count = int(improved_count)
    return best_thresholds, best_metrics, best_value, best_improved_count


def train_fairlearn_candidates(
    splits: SplitData,
    baseline_validation_metrics: dict[str, float] | None,
) -> list[CandidateResult]:
    # optional Fairlearn branch
    try:
        from fairlearn.reductions import DemographicParity, EqualizedOdds, ExponentiatedGradient
    except Exception:
        return []

    candidates = []
    pre = make_preprocessor(include_sex=False)
    x_core, y_core, s_core = split_xy(splits.train_core, include_sex=False)
    x_val, y_val, s_val = split_xy(splits.validation, include_sex=False)
    x_core_trans = pre.fit_transform(x_core)
    x_val_trans = pre.transform(x_val)
    for constraint_name, constraint in [
        ("equalized_odds", EqualizedOdds()),
        ("demographic_parity", DemographicParity()),
    ]:
        try:
            # reductions model
            base = LogisticRegression(max_iter=500, solver="lbfgs", random_state=RANDOM_STATE)
            eg = ExponentiatedGradient(
                estimator=base,
                constraints=constraint,
                max_iter=20,
                sample_weight_name="sample_weight",
            )
            eg.fit(x_core_trans, y_core, sensitive_features=s_core)
            if hasattr(eg, "_pmf_predict"):
                val_score = np.asarray(eg._pmf_predict(x_val_trans))[:, 1]
            elif hasattr(eg, "predict_proba"):
                val_score = np.asarray(eg.predict_proba(x_val_trans))[:, 1]
            else:
                val_score = np.asarray(eg.predict(x_val_trans), dtype=float)
            sensitive = np.asarray(s_val)
            thresholds, metrics, score, count = _threshold_grid(
                np.asarray(y_val),
                val_score,
                sensitive,
                objective="equalized_odds_priority",
                benchmark=baseline_validation_metrics,
            )
            candidates.append(
                CandidateResult(
                    name=f"fairlearn_{constraint_name}_no_sex",
                    estimator=(pre, eg),
                    include_sex=False,
                    objective="equalized_odds_priority",
                    thresholds=thresholds,
                    validation_metrics=metrics,
                    validation_score=score,
                    validation_improved_count=count,
                )
            )
        except Exception:
            continue
    return candidates


def _predict_fairlearn(estimator_tuple: tuple[Any, Any], df: pd.DataFrame) -> np.ndarray:
    # Fairlearn scores
    pre, eg = estimator_tuple
    x, _, _ = split_xy(df, include_sex=False)
    x_trans = pre.transform(x)
    if hasattr(eg, "_pmf_predict"):
        return np.asarray(eg._pmf_predict(x_trans))[:, 1]
    if hasattr(eg, "predict_proba"):
        return np.asarray(eg.predict_proba(x_trans))[:, 1]
    return np.asarray(eg.predict(x_trans), dtype=float)


def run_model_selection(
    splits: SplitData,
    *,
    baseline_validation_metrics: dict[str, float] | None,
    baseline_test_metrics: dict[str, float] | None,
    output_dir: str | Path = "results",
) -> tuple[CandidateResult, pd.DataFrame]:
    # output folder
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    # validation arrays
    x_val, y_val, s_val = split_xy(splits.validation, include_sex=True)
    y_val_np = np.asarray(y_val)
    s_val_np = np.asarray(s_val)
    log_rows: list[dict[str, Any]] = []
    candidates: list[CandidateResult] = []

    # training variants
    training_variants = [
        (True, "unweighted", None, 1.0),
        (False, "unweighted", None, 1.0),
        (True, "joint_reweight", "joint", 1.0),
        (False, "joint_reweight", "joint", 1.0),
        (True, "joint_reweight_female_pos_1p10", "joint", 1.10),
        (False, "joint_reweight_female_pos_1p10", "joint", 1.10),
    ]

    for spec in _candidate_specs():
        for include_sex, reweight_name, reweight_kind, boost in training_variants:
            # fit candidate
            estimator = spec["factory"]()
            weights = (
                joint_reweighting(splits.train_core, female_positive_boost=boost)
                if reweight_kind == "joint"
                else None
            )
            try:
                fitted = _fit_estimator(estimator, splits.train_core, include_sex, weights)
                if isinstance(fitted, tuple):
                    val_score = _predict_fairlearn(fitted, splits.validation)
                else:
                    val_score = _predict_proba(fitted, splits.validation, include_sex)
                for objective in THRESHOLD_OBJECTIVES:
                    # threshold search
                    thresholds, metrics, score, count = _threshold_grid(
                        y_val_np,
                        val_score,
                        s_val_np,
                        objective=objective,
                        benchmark=baseline_validation_metrics,
                    )
                    name = (
                        f"{spec['family']}_{spec['variant']}_"
                        f"{'with_sex' if include_sex else 'no_sex'}_{reweight_name}_{objective}"
                    )
                    candidate = CandidateResult(
                        name=name,
                        estimator=fitted,
                        include_sex=include_sex,
                        objective=objective,
                        thresholds=thresholds,
                        validation_metrics=metrics,
                        validation_score=score,
                        validation_improved_count=count,
                    )
                    candidates.append(candidate)
                    row = {
                        "candidate": name,
                        "family": spec["family"],
                        "variant": spec["variant"],
                        "include_sex": include_sex,
                        "reweighting": reweight_name,
                        "female_positive_boost": boost,
                        "threshold_objective": objective,
                        "threshold_male": thresholds["Male"],
                        "threshold_female": thresholds["Female"],
                        "validation_score": score,
                        "validation_improved_count": count,
                    }
                    row.update({f"validation_{k}": v for k, v in metrics.items()})
                    log_rows.append(row)
            except Exception as exc:
                log_rows.append(
                    {
                        "candidate": f"{spec['family']}_{spec['variant']}",
                        "family": spec["family"],
                        "variant": spec["variant"],
                        "include_sex": include_sex,
                        "reweighting": reweight_name,
                        "threshold_objective": "fit_failed",
                        "error": repr(exc),
                    }
                )

    fairlearn_candidates = train_fairlearn_candidates(splits, baseline_validation_metrics)
    candidates.extend(fairlearn_candidates)
    for candidate in fairlearn_candidates:
        # log Fairlearn candidate
        row = {
            "candidate": candidate.name,
            "family": "fairlearn",
            "variant": candidate.name,
            "include_sex": candidate.include_sex,
            "reweighting": "reduction",
            "threshold_objective": candidate.objective,
            "threshold_male": candidate.thresholds["Male"],
            "threshold_female": candidate.thresholds["Female"],
            "validation_score": candidate.validation_score,
            "validation_improved_count": candidate.validation_improved_count,
        }
        row.update({f"validation_{k}": v for k, v in candidate.validation_metrics.items()})
        log_rows.append(row)

    if not candidates:
        raise RuntimeError("No mitigation candidates trained successfully.")

    # validation first; no holdout tuning
    candidates.sort(
        key=lambda c: (
            c.validation_improved_count,
            c.validation_score,
            c.validation_metrics.get("accuracy", 0.0),
            c.validation_metrics.get("auc", 0.0),
        ),
        reverse=True,
    )
    best = candidates[0]
    selection_log = pd.DataFrame(log_rows)
    selection_log = selection_log.sort_values(
        ["validation_improved_count", "validation_score"],
        ascending=[False, False],
        na_position="last",
    )
    selection_log.to_csv(output_dir / "model_selection_log.csv", index=False)
    return best, selection_log


def evaluate_candidate(
    candidate: CandidateResult,
    df: pd.DataFrame,
    *,
    split: str,
    model_name: str = "Proposed",
):
    # candidate scores
    x, y, sensitive = split_xy(df, include_sex=candidate.include_sex)
    if isinstance(candidate.estimator, tuple):
        scores = _predict_fairlearn(candidate.estimator, df)
    else:
        scores = _predict_proba(candidate.estimator, df, candidate.include_sex)
    return compute_metric_bundle(
        y,
        scores,
        sensitive,
        thresholds=candidate.thresholds,
        model_name=model_name,
        split=split,
    )


def run_proposed_pipeline(
    splits: SplitData,
    *,
    baseline_validation_metrics: dict[str, float] | None,
    baseline_test_metrics: dict[str, float] | None,
    output_dir: str | Path = "results",
) -> dict[str, Any]:
    # selection
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    best, selection_log = run_model_selection(
        splits,
        baseline_validation_metrics=baseline_validation_metrics,
        baseline_test_metrics=baseline_test_metrics,
        output_dir=output_dir,
    )
    val_bundle = evaluate_candidate(best, splits.validation, split="validation")
    test_bundle = evaluate_candidate(best, splits.test, split="test")
    best.validation_metrics = val_bundle.overall
    best.test_metrics = test_bundle.overall

    # artifact tables
    metrics_df = pd.concat(
        [
            metrics_to_frame(val_bundle, "Proposed", "validation"),
            metrics_to_frame(test_bundle, "Proposed", "test"),
        ],
        ignore_index=True,
    )
    metrics_df.to_csv(output_dir / "proposed_metrics.csv", index=False)
    val_bundle.group.to_csv(output_dir / "proposed_group_metrics_validation.csv", index=False)
    test_bundle.group.to_csv(output_dir / "proposed_group_metrics.csv", index=False)
    test_bundle.confusion.to_csv(output_dir / "proposed_confusion_by_sex.csv", index=False)
    test_bundle.predictions.to_csv(output_dir / "predictions_proposed.csv", index=False)

    pd.DataFrame(
        [
            {
                "selected_candidate": best.name,
                "threshold_male": best.thresholds["Male"],
                "threshold_female": best.thresholds["Female"],
                "include_sex": best.include_sex,
                "objective": best.objective,
                "validation_improved_count": best.validation_improved_count,
            }
        ]
    ).to_csv(output_dir / "selected_model.csv", index=False)

    if baseline_test_metrics:
        # benchmark comparison
        baseline_validation = baseline_validation_metrics or {}
        comparison = compare_core_metrics(
            baseline_test_metrics,
            test_bundle.overall,
            proposed_validation=val_bundle.overall
            if baseline_validation_metrics is not None
            else None,
        )
        comparison.to_csv(output_dir / "comparison_13_metrics.csv", index=False)

    return {
        "selected": best,
        "validation_bundle": val_bundle,
        "test_bundle": test_bundle,
        "selection_log": selection_log,
    }
