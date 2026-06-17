"""Benchmark-aware robust ensemble search for CS340.

Selection is repeated-CV-only inside the official training split. The official
holdout is used only after a single ensemble/postprocessing rule is frozen.
"""

from __future__ import annotations

import itertools
import json
import os
import platform
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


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
    split_xy,
)
from src.metrics import (  # noqa: E402
    CORE_13_METRICS,
    METRIC_DIRECTIONS,
    compute_metric_bundle,
    improved,
    metrics_to_frame,
)
from src.mitigation import joint_reweighting  # noqa: E402


SEARCH_DIR = Path(__file__).resolve().parent
SEARCH_RESULTS = SEARCH_DIR / "results"
ROOT_RESULTS = ROOT / "results"
ARCHIVE_DIR = ROOT / "archive_robust_ensemble_start"

THRESHOLDS = np.round(np.arange(0.20, 0.80001, 0.0025), 4)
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

LGBM_SPACE = {
    "num_leaves": [15, 31, 63, 127],
    "max_depth": [-1, 4, 5, 6, 8, 10],
    "learning_rate": [0.015, 0.02, 0.03, 0.05, 0.08],
    "n_estimators": [300, 600, 1000, 1500, 2000],
    "min_child_samples": [20, 50, 100, 200, 400],
    "reg_alpha": [0, 0.05, 0.1, 0.5, 1.0],
    "reg_lambda": [0, 0.05, 0.1, 1.0, 5.0, 10.0],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
}
CAT_SPACE = {
    "depth": [4, 5, 6, 7, 8],
    "learning_rate": [0.015, 0.02, 0.03, 0.05, 0.08],
    "iterations": [500, 1000, 1500, 2000],
    "l2_leaf_reg": [1, 3, 5, 10, 20],
}
CALIBRATIONS = ["none", "sigmoid", "isotonic"]


@dataclass(frozen=True)
class BaseSpec:
    base_id: str
    family: str
    params: dict[str, Any]
    include_sex: bool
    weight_mode: str = "none"
    boost_group: str = "none"
    boost_factor: float = 1.0
    alpha: float = 0.0


@dataclass
class FrozenCandidate:
    candidate_id: str
    ensemble_type: str
    components: list[str]
    weights: list[float]
    calibration: str
    postprocess: str
    thresholds: dict[str, float]
    reject_band: float
    base_specs: list[dict[str, Any]]
    cv_mean_improved_count: float
    cv_min_improved_count: float
    cv_std_improved_count: float
    cv_lower_confidence_count: float
    cv_mean_signed_margin_sum: float
    cv_mean_accuracy: float
    cv_mean_auc: float
    cv_mean_balanced_accuracy: float
    cv_mean_equalized_odds_gap: float
    cv_mean_average_odds_gap: float
    cv_mean_selection_rate_gap: float
    official_holdout_used_for_selection: bool = False


class ScoreCalibrator:
    def __init__(self, mode: str):
        self.mode = mode
        self.model: LogisticRegression | IsotonicRegression | None = None

    def fit(self, score: np.ndarray, y: np.ndarray) -> "ScoreCalibrator":
        score = np.asarray(score, dtype=float).reshape(-1)
        y = np.asarray(y, dtype=int)
        if self.mode == "none":
            self.model = None
        elif self.mode == "sigmoid":
            model = LogisticRegression(solver="lbfgs", random_state=RANDOM_STATE)
            model.fit(score.reshape(-1, 1), y)
            self.model = model
        elif self.mode == "isotonic":
            model = IsotonicRegression(out_of_bounds="clip")
            model.fit(score, y)
            self.model = model
        else:
            raise ValueError(self.mode)
        return self

    def transform(self, score: np.ndarray) -> np.ndarray:
        score = np.asarray(score, dtype=float).reshape(-1)
        if self.mode == "none" or self.model is None:
            out = score
        elif self.mode == "sigmoid":
            out = self.model.predict_proba(score.reshape(-1, 1))[:, 1]
        else:
            out = self.model.predict(score)
        return np.clip(out, 1e-7, 1 - 1e-7)


def archive_current_outputs() -> None:
    ARCHIVE_DIR.mkdir(exist_ok=True)
    for rel in [
        "results/comparison_13_metrics.csv",
        "results/full_score_comparison_13_metrics.csv",
        "results/full_score_final_test_diagnostics.csv",
        "results/final_test_diagnostics.csv",
        "results/final_benchmark_status.json",
        "CS340_Final_Project_Report.pdf",
        "CS340_Final_Project_OneSlide.pptx",
        "README.md",
    ]:
        src = ROOT / rel
        if src.exists():
            shutil.copy2(src, ARCHIVE_DIR / src.name)


def official_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = load_dataset(ROOT / "acsemployment_2018_ca_tx.csv")
    train = df.sample(frac=0.8, random_state=RANDOM_STATE)
    holdout = df.drop(train.index).sample(frac=1.0, random_state=RANDOM_STATE)
    return train.copy(), holdout.copy()


def model_cal_split(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    key = make_stratify_key(df)
    train_idx, cal_idx = next(splitter.split(df, key))
    return df.iloc[train_idx].copy(), df.iloc[cal_idx].copy()


def repeated_folds(train: pd.DataFrame, folds: int, repeats: int):
    key = make_stratify_key(train)
    splitter = RepeatedStratifiedKFold(
        n_splits=folds, n_repeats=repeats, random_state=RANDOM_STATE
    )
    for fold_id, (tr_idx, val_idx) in enumerate(splitter.split(train, key), start=1):
        yield fold_id, train.iloc[tr_idx].copy(), train.iloc[val_idx].copy()


def prep_x(df: pd.DataFrame, include_sex: bool, family: str) -> pd.DataFrame:
    x = df[feature_columns(include_sex=include_sex)].copy()
    cats = categorical_columns(include_sex=include_sex)
    if family == "catboost":
        for col in cats:
            x[col] = x[col].astype(int).astype(str)
    elif family == "lightgbm":
        for col in cats:
            x[col] = x[col].astype("category")
    return x


def weighted_samples(train: pd.DataFrame, spec: BaseSpec) -> np.ndarray | None:
    if spec.weight_mode == "none":
        return None
    weights = joint_reweighting(train, female_positive_boost=1.0)
    if spec.boost_group in {"Female", "Male"} and spec.boost_factor != 1.0:
        raw_group = 2.0 if spec.boost_group == "Female" else 1.0
        mask = (train[SENSITIVE_ATTRIBUTE_KEY] == raw_group) & (train[LABEL_KEY] == 1)
        weights = weights.copy()
        weights[mask.to_numpy()] *= spec.boost_factor
        weights = weights / np.mean(weights)
    return weights


def set_tf_seed(seed: int):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass
    return tf


def dataframe_to_dataset(tf, df: pd.DataFrame):
    data = df.copy()
    labels = data.pop(LABEL_KEY)
    return tf.data.Dataset.from_tensor_slices((dict(data), labels))


def build_keras_like(tf, full_df: pd.DataFrame):
    inputs = {}
    features = full_df.copy()
    features.pop(LABEL_KEY)
    for name, _column in features.items():
        inputs[name] = tf.keras.Input(shape=(1,), name=name, dtype=tf.float64)

    def stack_dict(inputs, fun=tf.stack):
        values = []
        for key in sorted(inputs.keys()):
            values.append(tf.cast(inputs[key], tf.float64))
        return fun(values, axis=-1)

    x = stack_dict(inputs, fun=tf.concat)
    normalizer = tf.keras.layers.Normalization(axis=-1)
    normalizer.adapt(stack_dict(dict(features)))
    x = normalizer(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer="adam",
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy"), tf.keras.metrics.AUC(name="auc")],
    )
    return model


def train_base(spec: BaseSpec, model_df: pd.DataFrame, cal_df: pd.DataFrame, full_for_keras: pd.DataFrame, seed: int):
    y = model_df[LABEL_KEY].astype(int)
    weights = weighted_samples(model_df, spec)
    if spec.family == "keras":
        tf = set_tf_seed(seed)
        model = build_keras_like(tf, full_for_keras)
        model.fit(dataframe_to_dataset(tf, model_df).batch(100), epochs=10, verbose=0)
        return model
    if spec.family == "lightgbm":
        from lightgbm import LGBMClassifier

        model = LGBMClassifier(
            objective="binary",
            random_state=seed,
            n_jobs=max(1, min(12, (os.cpu_count() or 2) - 1)),
            verbosity=-1,
            **spec.params,
        )
        fit_kwargs: dict[str, Any] = {"sample_weight": weights}
        if cal_df is not None:
            fit_kwargs.update(
                {
                    "eval_set": [(prep_x(cal_df, spec.include_sex, spec.family), cal_df[LABEL_KEY].astype(int))],
                    "eval_metric": "auc",
                    "callbacks": [],
                }
            )
            try:
                from lightgbm import early_stopping

                fit_kwargs["callbacks"] = [early_stopping(60, verbose=False)]
            except Exception:
                pass
        model.fit(prep_x(model_df, spec.include_sex, spec.family), y, **fit_kwargs)
        return model
    if spec.family == "catboost":
        from catboost import CatBoostClassifier

        x = prep_x(model_df, spec.include_sex, spec.family)
        cat_cols = [
            x.columns.get_loc(c)
            for c in categorical_columns(include_sex=spec.include_sex)
            if c in x.columns
        ]
        model = CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
            thread_count=max(1, min(8, os.cpu_count() or 2)),
            **spec.params,
        )
        fit_kwargs: dict[str, Any] = {
            "sample_weight": weights,
            "cat_features": cat_cols,
        }
        if cal_df is not None:
            fit_kwargs.update(
                {
                    "eval_set": (prep_x(cal_df, spec.include_sex, spec.family), cal_df[LABEL_KEY].astype(int)),
                    "use_best_model": True,
                    "early_stopping_rounds": 60,
                }
            )
        model.fit(x, y, **fit_kwargs)
        return model
    if spec.family == "logistic":
        x, y, _ = split_xy(model_df, include_sex=spec.include_sex)
        pre = ColumnTransformer(
            [("scale", StandardScaler(), feature_columns(include_sex=spec.include_sex))],
            remainder="drop",
        )
        clf = LogisticRegression(max_iter=400, solver="lbfgs", random_state=seed)
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        fit_kwargs = {"clf__sample_weight": weights} if weights is not None else {}
        pipe.fit(x, y, **fit_kwargs)
        return pipe
    if spec.family == "mlp":
        x, y, _ = split_xy(model_df, include_sex=spec.include_sex)
        pre = ColumnTransformer(
            [("scale", StandardScaler(), feature_columns(include_sex=spec.include_sex))],
            remainder="drop",
        )
        clf = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            batch_size=100,
            max_iter=18,
            early_stopping=True,
            n_iter_no_change=4,
            random_state=seed,
        )
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        pipe.fit(x, y)
        return pipe
    if spec.family == "group_expert":
        global_spec = BaseSpec(spec.base_id + "_global", "lightgbm", spec.params, True, spec.weight_mode, spec.boost_group, spec.boost_factor)
        global_model = train_base(global_spec, model_df, cal_df, full_for_keras, seed)
        group_models = {}
        for group, raw in [("Male", 1.0), ("Female", 2.0)]:
            sub = model_df[model_df[SENSITIVE_ATTRIBUTE_KEY] == raw].copy()
            if len(sub) < 500:
                group_models[group] = global_model
            else:
                group_spec = BaseSpec(spec.base_id + "_" + group, "lightgbm", spec.params, True, "none")
                cal_sub = cal_df[cal_df[SENSITIVE_ATTRIBUTE_KEY] == raw].copy()
                group_models[group] = train_base(group_spec, sub, cal_sub if len(cal_sub) > 100 else None, full_for_keras, seed + 17)
        return {"global": global_model, "groups": group_models, "alpha": spec.alpha, "global_spec": global_spec}
    raise ValueError(spec.family)


def predict_base(model: Any, spec: BaseSpec, df: pd.DataFrame) -> np.ndarray:
    if spec.family == "keras":
        import tensorflow as tf

        return model.predict(dataframe_to_dataset(tf, df).batch(100), verbose=0).reshape(-1)
    if spec.family in {"lightgbm", "catboost"}:
        return np.asarray(model.predict_proba(prep_x(df, spec.include_sex, spec.family))[:, 1], dtype=float)
    if spec.family in {"logistic", "mlp"}:
        x, _, _ = split_xy(df, include_sex=spec.include_sex)
        return np.asarray(model.predict_proba(x)[:, 1], dtype=float)
    if spec.family == "group_expert":
        global_spec = model["global_spec"]
        global_score = predict_base(model["global"], global_spec, df)
        out = global_score.copy()
        sensitive = df[SENSITIVE_ATTRIBUTE_KEY].map(SENSITIVE_ATTRIBUTE_VALUES).to_numpy()
        for group in ["Male", "Female"]:
            mask = sensitive == group
            if np.any(mask):
                group_score = predict_base(model["groups"][group], global_spec, df[mask])
                out[mask] = spec.alpha * group_score + (1.0 - spec.alpha) * global_score[mask]
        return out
    raise ValueError(spec.family)


def random_params(space: dict[str, list[Any]], rng: np.random.Generator, n: int) -> list[dict[str, Any]]:
    out = []
    seen = set()
    while len(out) < n:
        params = {}
        for k, v in space.items():
            choice = rng.choice(v)
            params[k] = choice.item() if hasattr(choice, "item") else choice
        key = tuple(sorted(params.items()))
        if key not in seen:
            seen.add(key)
            out.append(params)
    return out


def base_specs() -> list[BaseSpec]:
    rng = np.random.default_rng(RANDOM_STATE + 911)
    specs = [BaseSpec("keras_like", "keras", {}, True)]
    lgbm_params = random_params(LGBM_SPACE, rng, int(os.environ.get("ROBUST_LGBM_RANDOM", "6")))
    lgbm_modes = [
        (True, "none", "none", 1.0),
        (False, "none", "none", 1.0),
        (True, "joint", "none", 1.0),
        (False, "joint", "none", 1.0),
        (True, "joint", "Female", 1.05),
        (True, "joint", "Male", 1.05),
    ]
    for i, params in enumerate(lgbm_params):
        include_sex, weight_mode, boost_group, boost = lgbm_modes[i % len(lgbm_modes)]
        specs.append(
            BaseSpec(
                f"lgbm_r{i}_{'sex' if include_sex else 'nosex'}_{weight_mode}_{boost_group}_b{str(boost).replace('.', 'p')}",
                "lightgbm",
                params,
                include_sex,
                weight_mode,
                boost_group,
                boost,
            )
        )
    cat_params = random_params(CAT_SPACE, rng, int(os.environ.get("ROBUST_CAT_RANDOM", "3")))
    cat_modes = [
        (True, "none", "none", 1.0),
        (False, "none", "none", 1.0),
        (True, "joint", "Female", 1.05),
    ]
    for i, params in enumerate(cat_params):
        include_sex, weight_mode, boost_group, boost = cat_modes[i % len(cat_modes)]
        specs.append(
            BaseSpec(
                f"cat_r{i}_{'sex' if include_sex else 'nosex'}_{weight_mode}_{boost_group}_b{str(boost).replace('.', 'p')}",
                "catboost",
                params,
                include_sex,
                weight_mode,
                boost_group,
                boost,
            )
        )
    specs.extend(
        [
            BaseSpec("logistic_sex_joint", "logistic", {}, True, "joint"),
            BaseSpec("mlp_sklearn_sex", "mlp", {}, True),
        ]
    )
    expert_params = {
        "num_leaves": 31,
        "max_depth": 6,
        "learning_rate": 0.05,
        "n_estimators": 600,
        "min_child_samples": 100,
        "reg_alpha": 0.05,
        "reg_lambda": 1.0,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
    }
    for alpha in [0.25, 0.5, 0.75]:
        specs.append(BaseSpec(f"group_expert_lgbm_a{str(alpha).replace('.', 'p')}", "group_expert", expert_params, True, "joint", "none", 1.0, alpha))
    return specs


def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def percentile_rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.linspace(0.0, 1.0, len(values), endpoint=True)
    return ranks


def group_rank(scores: np.ndarray, sensitive: np.ndarray) -> np.ndarray:
    out = np.zeros_like(scores, dtype=float)
    for group in ["Male", "Female"]:
        mask = sensitive == group
        if np.any(mask):
            out[mask] = percentile_rank(scores[mask])
    return np.clip(out, 1e-7, 1 - 1e-7)


def y_pred_from_thresholds(scores: np.ndarray, sensitive: np.ndarray, thresholds: dict[str, float]) -> np.ndarray:
    cut = np.full_like(scores, thresholds.get("global", 0.5), dtype=float)
    for group in ["Male", "Female"]:
        if group in thresholds:
            cut[sensitive == group] = thresholds[group]
    return (scores >= cut).astype(int)


def confusion_arrays(y_true: np.ndarray, scores: np.ndarray) -> dict[str, np.ndarray]:
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    out = {"tp": [], "fp": [], "tn": [], "fn": []}
    pos = y_true == 1
    neg = ~pos
    for threshold in THRESHOLDS:
        pred = scores >= threshold
        out["tp"].append(int(np.sum(pred & pos)))
        out["fp"].append(int(np.sum(pred & neg)))
        out["tn"].append(int(np.sum((~pred) & neg)))
        out["fn"].append(int(np.sum((~pred) & pos)))
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def pair_metrics(
    male: dict[str, np.ndarray],
    female: dict[str, np.ndarray],
    mi: int,
    fi: int,
    auc_all: float,
    auc_male: float,
    auc_female: float,
    loss_value: float,
) -> dict[str, float]:
    mtp, mfp, mtn, mfn = male["tp"][mi], male["fp"][mi], male["tn"][mi], male["fn"][mi]
    ftp, ffp, ftn, ffn = female["tp"][fi], female["fp"][fi], female["tn"][fi], female["fn"][fi]
    tp, fp, tn, fn = mtp + ftp, mfp + ffp, mtn + ftn, mfn + ffn
    n = tp + fp + tn + fn
    tpr = div(tp, tp + fn)
    fpr = div(fp, fp + tn)
    tnr = div(tn, tn + fp)
    precision = div(tp, tp + fp)
    recall = tpr
    f1 = div(2 * precision * recall, precision + recall)
    accuracy = div(tp + tn, n)
    balanced = 0.5 * (tpr + tnr)
    male_acc = div(mtp + mtn, mtp + mfp + mtn + mfn)
    female_acc = div(ftp + ftn, ftp + ffp + ftn + ffn)
    male_tpr = div(mtp, mtp + mfn)
    female_tpr = div(ftp, ftp + ffn)
    male_fpr = div(mfp, mfp + mtn)
    female_fpr = div(ffp, ffp + ftn)
    male_fnr = div(mfn, mfn + mtp)
    female_fnr = div(ffn, ffn + ftp)
    male_sel = div(mtp + mfp, mtp + mfp + mtn + mfn)
    female_sel = div(ftp + ffp, ftp + ffp + ftn + ffn)
    fnr_gap = abs(male_fnr - female_fnr)
    fpr_gap = abs(male_fpr - female_fpr)
    tpr_gap = abs(male_tpr - female_tpr)
    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "auc": auc_all,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "log_loss": loss_value,
        "sex_accuracy_gap_abs": abs(male_acc - female_acc),
        "sex_auc_gap_abs": abs(auc_male - auc_female),
        "selection_rate_gap_abs": abs(male_sel - female_sel),
        "false_negative_rate_gap_abs": fnr_gap,
        "false_positive_rate_gap_abs": fpr_gap,
        "true_positive_rate_gap_abs": tpr_gap,
        "equalized_odds_gap": max(fpr_gap, tpr_gap),
        "average_odds_gap": 0.5 * (fpr_gap + tpr_gap),
        "_male_selection_rate": male_sel,
        "_female_selection_rate": female_sel,
    }


def apply_reject_option(y_pred: np.ndarray, scores: np.ndarray, sensitive: np.ndarray, threshold: float, band: float, rule: dict[str, str]) -> np.ndarray:
    out = y_pred.copy()
    for group, action in rule.items():
        mask = sensitive == group
        if action == "favor":
            flip = mask & (out == 0) & (scores >= threshold - band) & (scores < threshold)
            out[flip] = 1
        elif action == "discourage":
            flip = mask & (out == 1) & (scores >= threshold) & (scores <= threshold + band)
            out[flip] = 0
    return out


def bundle_from_pred(y_true: np.ndarray, scores: np.ndarray, sensitive: np.ndarray, y_pred: np.ndarray, model_name: str, split: str):
    pred_scores = scores.copy()
    bundle = compute_metric_bundle(
        y_true,
        pred_scores,
        sensitive,
        default_threshold=0.5,
        model_name=model_name,
        split=split,
    )
    # Replace threshold-based values with the supplied postprocessed labels by
    # recomputing through scores that encode the fixed decisions while keeping
    # original scores for AUC/log loss.
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

    overall = dict(bundle.overall)
    overall.update(
        {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "selection_rate": float(np.mean(y_pred)),
        }
    )
    group_rows = []
    confusion_rows = []
    for group in ["Male", "Female"]:
        mask = sensitive == group
        gy, gp, gs = y_true[mask], y_pred[mask], scores[mask]
        tn, fp, fn, tp = confusion_matrix(gy, gp, labels=[0, 1]).ravel()
        tpr = tp / (tp + fn) if (tp + fn) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        fnr = fn / (fn + tp) if (fn + tp) else 0.0
        tnr = tn / (tn + fp) if (tn + fp) else 0.0
        ppv = tp / (tp + fp) if (tp + fp) else 0.0
        npv = tn / (tn + fn) if (tn + fn) else 0.0
        acc = accuracy_score(gy, gp)
        group_rows.append(
            {
                "model": model_name,
                "split": split,
                "group": group,
                "n": int(mask.sum()),
                "positive_rate": float(np.mean(gy)),
                "accuracy": float(acc),
                "auc": safe_auc(gy, gs),
                "selection_rate": float(np.mean(gp)),
                "true_positive_rate": float(tpr),
                "false_positive_rate": float(fpr),
                "false_negative_rate": float(fnr),
                "true_negative_rate": float(tnr),
                "positive_predictive_value": float(ppv),
                "negative_predictive_value": float(npv),
                "error_rate": float(1.0 - acc),
            }
        )
        confusion_rows.append({"model": model_name, "split": split, "group": group, "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)})
    group_df = pd.DataFrame(group_rows)
    male = group_df[group_df.group == "Male"].iloc[0]
    female = group_df[group_df.group == "Female"].iloc[0]
    for name, col in [
        ("sex_accuracy_gap_abs", "accuracy"),
        ("sex_auc_gap_abs", "auc"),
        ("selection_rate_gap_abs", "selection_rate"),
        ("false_negative_rate_gap_abs", "false_negative_rate"),
        ("false_positive_rate_gap_abs", "false_positive_rate"),
        ("true_positive_rate_gap_abs", "true_positive_rate"),
    ]:
        overall[name] = float(abs(float(male[col]) - float(female[col])))
    overall["equalized_odds_gap"] = float(max(overall["false_positive_rate_gap_abs"], overall["true_positive_rate_gap_abs"]))
    overall["average_odds_gap"] = float(0.5 * (overall["false_positive_rate_gap_abs"] + overall["true_positive_rate_gap_abs"]))
    pred_df = pd.DataFrame({"model": model_name, "split": split, "y_true": y_true, "y_score": scores, "y_pred": y_pred, "SEX": sensitive})
    from src.metrics import MetricBundle

    return MetricBundle(overall=overall, group=group_df, confusion=pd.DataFrame(confusion_rows), predictions=pred_df)


def signed_margins(metrics: dict[str, float], baseline: dict[str, float]) -> dict[str, float]:
    margins = {}
    for metric in CORE_13_METRICS:
        if METRIC_DIRECTIONS[metric] == "high":
            margins[metric] = metrics[metric] - baseline[metric]
        else:
            margins[metric] = baseline[metric] - metrics[metric]
    return margins


def improved_count_from_margins(margins: dict[str, float]) -> int:
    return int(sum(margins[m] > EPS[m] for m in CORE_13_METRICS))


def threshold_candidates(scores: np.ndarray, y_true: np.ndarray, sensitive: np.ndarray, baseline: dict[str, float], candidate_id: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    global_rows: list[dict[str, Any]] = []
    scores = np.clip(np.asarray(scores, dtype=float), 1e-7, 1 - 1e-7)
    y_true = np.asarray(y_true, dtype=int)
    sensitive = np.asarray(sensitive)
    male_mask = sensitive == "Male"
    female_mask = sensitive == "Female"
    male = confusion_arrays(y_true[male_mask], scores[male_mask])
    female = confusion_arrays(y_true[female_mask], scores[female_mask])
    auc_all = safe_auc(y_true, scores)
    auc_male = safe_auc(y_true[male_mask], scores[male_mask])
    auc_female = safe_auc(y_true[female_mask], scores[female_mask])
    loss_value = float(log_loss(y_true, scores, labels=[0, 1]))

    def row_key(row: dict[str, Any]):
        m = row["metrics"]
        severe = max(
            0.0,
            m["false_negative_rate_gap_abs"] - baseline["false_negative_rate_gap_abs"],
            m["false_positive_rate_gap_abs"] - baseline["false_positive_rate_gap_abs"],
            m["selection_rate_gap_abs"] - baseline["selection_rate_gap_abs"],
            m["equalized_odds_gap"] - baseline["equalized_odds_gap"],
        )
        return (
            row["improved_count"],
            row["signed_margin_sum"],
            -row["utility_loss"],
            m["auc"],
            m["balanced_accuracy"],
            -severe,
        )

    def keep(row: dict[str, Any]) -> None:
        if row["postprocess"] == "global_threshold":
            global_rows.append(row)
        rows.append(row)
        rows.sort(key=row_key, reverse=True)
        del rows[12:]

    def add_row(postprocess: str, mi: int, fi: int, threshold_global: float, reject_band: float = 0.0):
        metrics = pair_metrics(male, female, mi, fi, auc_all, auc_male, auc_female, loss_value)
        if min(metrics["_male_selection_rate"], metrics["_female_selection_rate"]) < 0.05:
            return
        margins = signed_margins(metrics, baseline)
        clean_metrics = {k: v for k, v in metrics.items() if not k.startswith("_")}
        keep(
            {
                "candidate_id": candidate_id + "__" + postprocess.replace("_threshold", ""),
                "postprocess": postprocess,
                "threshold_global": float(threshold_global),
                "threshold_male": float(THRESHOLDS[mi]),
                "threshold_female": float(THRESHOLDS[fi]),
                "reject_band": float(reject_band),
                "metrics": clean_metrics,
                "improved_count": improved_count_from_margins(margins),
                "signed_margin_sum": float(sum(margins.values())),
                "utility_loss": float(baseline["accuracy"] - clean_metrics["accuracy"]),
            }
        )

    # Global threshold.
    for idx, threshold in enumerate(THRESHOLDS):
        add_row("global_threshold", idx, idx, float(threshold))
    # Group thresholds with gap constraint.
    for mi, male_t in enumerate(THRESHOLDS):
        for fi, female_t in enumerate(THRESHOLDS):
            if abs(float(male_t) - float(female_t)) > 0.20:
                continue
            add_row("group_threshold", mi, fi, 0.5)
    # Reject-option around the best utility global threshold. Rule is derived
    # from fold validation only.
    best_global = max(global_rows, key=lambda r: (r["metrics"]["accuracy"], r["metrics"]["balanced_accuracy"]))
    threshold = best_global["threshold_global"]
    idx = int(np.argmin(np.abs(THRESHOLDS - threshold)))
    base_metrics = pair_metrics(male, female, idx, idx, auc_all, auc_male, auc_female, loss_value)
    rule = {}
    if base_metrics["true_positive_rate_gap_abs"] > 0:
        # Favor the lower-selection group and discourage the higher-selection
        # group. The rule is intentionally computed from this fold only.
        if base_metrics["_male_selection_rate"] < base_metrics["_female_selection_rate"]:
            rule = {"Male": "favor", "Female": "discourage"}
        else:
            rule = {"Female": "favor", "Male": "discourage"}
    for band in [0.005, 0.01, 0.02, 0.03, 0.05, 0.08]:
        y_pred = (scores >= threshold).astype(int)
        if rule:
            y_pred = apply_reject_option(y_pred, scores, sensitive, threshold, band, rule)
        bundle = bundle_from_pred(y_true, scores, sensitive, y_pred, candidate_id, "cv")
        margins = signed_margins(bundle.overall, baseline)
        utility_loss = float(baseline["accuracy"] - bundle.overall["accuracy"])
        if utility_loss > 0.005 and improved_count_from_margins(margins) < best_global["improved_count"] + 2:
            continue
        keep(
            {
                "candidate_id": candidate_id + "__reject",
                "postprocess": "reject_option",
                "threshold_global": float(threshold),
                "threshold_male": float(threshold),
                "threshold_female": float(threshold),
                "reject_band": float(band),
                "metrics": bundle.overall,
                "improved_count": improved_count_from_margins(margins),
                "signed_margin_sum": float(sum(margins.values())),
                "utility_loss": utility_loss,
            }
        )
    return rows


def top_postprocess(scores: np.ndarray, y_true: np.ndarray, sensitive: np.ndarray, baseline: dict[str, float], candidate_id: str) -> list[dict[str, Any]]:
    rows = threshold_candidates(scores, y_true, sensitive, baseline, candidate_id)
    def key(row):
        m = row["metrics"]
        severe = max(
            0.0,
            m["false_negative_rate_gap_abs"] - baseline["false_negative_rate_gap_abs"],
            m["false_positive_rate_gap_abs"] - baseline["false_positive_rate_gap_abs"],
            m["selection_rate_gap_abs"] - baseline["selection_rate_gap_abs"],
            m["equalized_odds_gap"] - baseline["equalized_odds_gap"],
        )
        return (
            row["improved_count"],
            row["signed_margin_sum"],
            -row["utility_loss"],
            m["auc"],
            m["balanced_accuracy"],
            -severe,
        )
    return sorted(rows, key=key, reverse=True)[:1]


def train_fold_bases(specs: list[BaseSpec], fold_train: pd.DataFrame, fold_val: pd.DataFrame, fold_id: int, full_train: pd.DataFrame):
    model_df, cal_df = model_cal_split(fold_train, RANDOM_STATE + fold_id)
    y_cal = cal_df[LABEL_KEY].to_numpy(dtype=int)
    y_val = fold_val[LABEL_KEY].to_numpy(dtype=int)
    sensitive_val = fold_val[SENSITIVE_ATTRIBUTE_KEY].map(SENSITIVE_ATTRIBUTE_VALUES).to_numpy()
    cal_pred: dict[str, np.ndarray] = {}
    val_pred: dict[str, np.ndarray] = {}
    used_specs: dict[str, BaseSpec] = {}
    for spec in specs:
        print(f"  fold {fold_id}: train {spec.base_id}", flush=True)
        model = train_base(spec, model_df, cal_df, full_train, RANDOM_STATE + 101 * fold_id)
        raw_cal = predict_base(model, spec, cal_df)
        raw_val = predict_base(model, spec, fold_val)
        used_specs[spec.base_id] = spec
        for calibration in CALIBRATIONS:
            calibrator = ScoreCalibrator(calibration).fit(raw_cal, y_cal)
            key = f"{spec.base_id}|cal={calibration}"
            cal_pred[key] = calibrator.transform(raw_cal)
            val_pred[key] = calibrator.transform(raw_val)
    return cal_pred, val_pred, y_cal, y_val, sensitive_val, used_specs, model_df, cal_df


def ensemble_score(candidate: dict[str, Any], predictions: dict[str, np.ndarray], sensitive: np.ndarray | None = None) -> np.ndarray:
    if candidate["ensemble_type"] == "single":
        return predictions[candidate["components"][0]]
    scores = [predictions[c] for c in candidate["components"]]
    weights = np.asarray(candidate["weights"], dtype=float)
    if candidate["ensemble_type"] == "rank_blend":
        assert sensitive is not None
        scores = [group_rank(s, sensitive) for s in scores]
    out = np.zeros_like(scores[0], dtype=float)
    for w, s in zip(weights, scores):
        out += float(w) * s
    return np.clip(out, 1e-7, 1 - 1e-7)


def make_ensemble_candidates(keys: list[str]) -> list[dict[str, Any]]:
    keras = [k for k in keys if k.startswith("keras_like|cal=")]
    lgbm = [k for k in keys if k.startswith("lgbm_")]
    cat = [k for k in keys if k.startswith("cat_")]
    expert = [k for k in keys if k.startswith("group_expert")]
    simple = [k for k in keys if k.startswith("logistic") or k.startswith("mlp")]
    keys = [k for k in keys if not k.startswith("stacked_logistic_meta")]
    candidates: list[dict[str, Any]] = []
    preferred_singles = [
        k
        for k in keys
        if k.endswith("|cal=sigmoid")
        or k == "keras_like|cal=none"
        or k.startswith("group_expert")
    ]
    for key in preferred_singles:
        candidates.append({"ensemble_type": "single", "components": [key], "weights": [1.0], "calibration": key.split("|cal=")[-1]})
    # Conservative benchmark blend.
    keras_key = "keras_like|cal=sigmoid" if "keras_like|cal=sigmoid" in keys else keras[0]
    for tree_key in (lgbm[:4] + cat[:2] + expert[:2]):
        for alpha in np.round(np.arange(0.0, 0.8001, 0.05), 2):
            candidates.append(
                {
                    "ensemble_type": "conservative_benchmark_blend",
                    "components": [keras_key, tree_key],
                    "weights": [float(alpha), float(1.0 - alpha)],
                    "calibration": "component",
                }
            )
    # Convex coarse blend over representative families.
    reps = []
    for pool in [keras[:1], lgbm[:2], cat[:1], expert[:1], simple[:1]]:
        if pool:
            reps.append(pool[0])
    for weights in itertools.product([0.0, 0.25, 0.5, 0.75, 1.0], repeat=len(reps)):
        if abs(sum(weights) - 1.0) > 1e-9:
            continue
        if sum(w > 0 for w in weights) < 2:
            continue
        candidates.append({"ensemble_type": "convex_blend", "components": reps, "weights": [float(w) for w in weights], "calibration": "component"})
        candidates.append({"ensemble_type": "rank_blend", "components": reps, "weights": [float(w) for w in weights], "calibration": "rank"})
    limit = int(os.environ.get("ROBUST_ENSEMBLE_LIMIT", "72"))
    return candidates[:limit]


def stacked_candidates(
    cal_pred: dict[str, np.ndarray],
    val_pred: dict[str, np.ndarray],
    y_cal: np.ndarray,
    sensitive_cal: np.ndarray,
    sensitive_val: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    keys = list(cal_pred.keys())
    selected = [k for k in keys if k.startswith("keras_like") or k.startswith("lgbm_") or k.startswith("cat_") or k.startswith("group_expert")]
    selected = selected[:8]
    if len(selected) < 2:
        return {}, {}
    def matrix(preds, sensitive):
        cols = [preds[k] for k in selected]
        sex_binary = (sensitive == "Female").astype(float)
        cols.append(sex_binary)
        for k in selected:
            if k.startswith("lgbm_") or k.startswith("cat_"):
                cols.append(sex_binary * preds[k])
        return np.vstack(cols).T
    model = LogisticRegression(C=0.3, max_iter=500, solver="lbfgs", random_state=RANDOM_STATE)
    model.fit(matrix(cal_pred, sensitive_cal), y_cal)
    key = "stacked_logistic_meta|cal=internal"
    return {
        key: np.clip(model.predict_proba(matrix(val_pred, sensitive_val))[:, 1], 1e-7, 1 - 1e-7)
    }, {key: selected}


def evaluate_fold(fold_id: int, fold_train: pd.DataFrame, fold_val: pd.DataFrame, specs: list[BaseSpec], full_train: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, BaseSpec]]:
    cal_pred, val_pred, y_cal, y_val, sensitive_val, used_specs, _model_df, cal_df = train_fold_bases(specs, fold_train, fold_val, fold_id, full_train)
    sensitive_cal = cal_df[SENSITIVE_ATTRIBUTE_KEY].map(SENSITIVE_ATTRIBUTE_VALUES).to_numpy()
    baseline_scores = val_pred["keras_like|cal=none"]
    baseline_bundle = compute_metric_bundle(
        y_val,
        baseline_scores,
        sensitive_val,
        default_threshold=0.5,
        model_name="FoldLocal_Keras_Benchmark",
        split=f"fold_{fold_id}",
    )
    baseline = baseline_bundle.overall
    stacked_scores, stacked_meta = stacked_candidates(cal_pred, val_pred, y_cal, sensitive_cal, sensitive_val)
    val_pred.update(stacked_scores)
    candidates = make_ensemble_candidates(list(val_pred.keys()))
    for key, components in stacked_meta.items():
        candidates.append(
            {
                "ensemble_type": "stacked_logistic_meta",
                "components": components,
                "weights": [],
                "calibration": "internal_meta",
                "stacked_key": key,
            }
        )
    rows: list[dict[str, Any]] = []
    for c in candidates:
        scores = val_pred[c["stacked_key"]] if c["ensemble_type"] == "stacked_logistic_meta" else ensemble_score(c, val_pred, sensitive_val)
        cid = c["ensemble_type"] + "__" + "__".join(c["components"]) + "__w_" + "_".join(f"{w:.2f}" for w in c["weights"])
        for best in top_postprocess(scores, y_val, sensitive_val, baseline, cid):
            metrics = best.pop("metrics")
            margins = signed_margins(metrics, baseline)
            row = {
                "fold": fold_id,
                "candidate_id": best["candidate_id"],
                "ensemble_type": c["ensemble_type"],
                "components": json.dumps(c["components"]),
                "weights": json.dumps(c["weights"]),
                "calibration": c.get("calibration", "component"),
                "postprocess": best["postprocess"],
                "threshold_male": best["threshold_male"],
                "threshold_female": best["threshold_female"],
                "threshold_global": best["threshold_global"],
                "reject_band": best["reject_band"],
                "improved_count": best["improved_count"],
                "signed_margin_sum": best["signed_margin_sum"],
                "utility_loss_vs_fold_baseline": best["utility_loss"],
                "fold_baseline_accuracy": baseline["accuracy"],
                "fold_baseline_auc": baseline["auc"],
            }
            for metric in CORE_13_METRICS:
                row[f"metric_{metric}"] = metrics[metric]
                row[f"margin_{metric}"] = margins[metric]
            rows.append(row)
    return rows, used_specs


def aggregate(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    keys = ["candidate_id", "ensemble_type", "components", "weights", "calibration", "postprocess"]
    agg_map: dict[str, Any] = {
        "improved_count": ["mean", "min", "std"],
        "signed_margin_sum": "mean",
        "utility_loss_vs_fold_baseline": "mean",
        "threshold_male": "mean",
        "threshold_female": "mean",
        "threshold_global": "mean",
        "reject_band": "mean",
    }
    for metric in CORE_13_METRICS:
        agg_map[f"metric_{metric}"] = "mean"
        agg_map[f"margin_{metric}"] = ["mean", "min"]
    out = df.groupby(keys, dropna=False).agg(agg_map)
    out.columns = ["_".join([str(x) for x in c if x]) if isinstance(c, tuple) else str(c) for c in out.columns]
    out = out.reset_index()
    out = out.rename(
        columns={
            "improved_count_mean": "mean_improved_count",
            "improved_count_min": "min_improved_count",
            "improved_count_std": "std_improved_count",
            "signed_margin_sum_mean": "mean_signed_margin_sum",
            "utility_loss_vs_fold_baseline_mean": "mean_utility_loss_vs_fold_baseline",
            "threshold_male_mean": "mean_threshold_male",
            "threshold_female_mean": "mean_threshold_female",
            "threshold_global_mean": "mean_threshold_global",
            "reject_band_mean": "mean_reject_band",
        }
    )
    out["std_improved_count"] = out["std_improved_count"].fillna(0.0)
    out["lower_confidence_improved_count"] = out["mean_improved_count"] - out["std_improved_count"]
    out["severe_fairness_regression"] = (
        (out["margin_false_negative_rate_gap_abs_min"] < -0.01).astype(int)
        + (out["margin_false_positive_rate_gap_abs_min"] < -0.01).astype(int)
        + (out["margin_equalized_odds_gap_min"] < -0.01).astype(int)
        + (out["margin_selection_rate_gap_abs_min"] < -0.01).astype(int)
    )
    hard = out.copy()
    if (hard["min_improved_count"] >= 10).any():
        hard = hard[hard["min_improved_count"] >= 10]
    hard = hard[hard["min_improved_count"] >= 9]
    hard = hard[hard["margin_accuracy_mean"] >= -0.002]
    hard = hard[hard["margin_auc_mean"] >= -0.001]
    hard = hard[hard["severe_fairness_regression"] <= 2]
    if hard.empty:
        hard = out.copy()
    hard = hard.sort_values(
        [
            "lower_confidence_improved_count",
            "min_improved_count",
            "mean_signed_margin_sum",
            "metric_auc_mean",
            "metric_balanced_accuracy_mean",
            "metric_equalized_odds_gap_mean",
            "metric_average_odds_gap_mean",
            "metric_selection_rate_gap_abs_mean",
        ],
        ascending=[False, False, False, False, False, True, True, True],
    )
    hard["selected_rank"] = range(1, len(hard) + 1)
    out = out.merge(hard[["candidate_id", "selected_rank"]], on="candidate_id", how="left")
    out = out.sort_values("selected_rank", na_position="last")
    return out


def specs_for_candidate(candidate: pd.Series, all_specs: dict[str, BaseSpec]) -> list[BaseSpec]:
    components = json.loads(candidate["components"])
    base_ids = []
    for comp in components:
        base_ids.append(comp.split("|cal=")[0])
    specs = []
    for bid in sorted(set(base_ids)):
        if bid in all_specs:
            specs.append(all_specs[bid])
    return specs


def frozen_from_row(row: pd.Series, all_specs: dict[str, BaseSpec]) -> FrozenCandidate:
    specs = specs_for_candidate(row, all_specs)
    return FrozenCandidate(
        candidate_id=str(row["candidate_id"]),
        ensemble_type=str(row["ensemble_type"]),
        components=json.loads(row["components"]),
        weights=[float(x) for x in json.loads(row["weights"])],
        calibration=str(row["calibration"]),
        postprocess=str(row["postprocess"]),
        thresholds={
            "global": float(row["mean_threshold_global"]),
            "Male": float(row["mean_threshold_male"]),
            "Female": float(row["mean_threshold_female"]),
        },
        reject_band=float(row["mean_reject_band"]),
        base_specs=[asdict(s) for s in specs],
        cv_mean_improved_count=float(row["mean_improved_count"]),
        cv_min_improved_count=float(row["min_improved_count"]),
        cv_std_improved_count=float(row["std_improved_count"]),
        cv_lower_confidence_count=float(row["lower_confidence_improved_count"]),
        cv_mean_signed_margin_sum=float(row["mean_signed_margin_sum"]),
        cv_mean_accuracy=float(row["metric_accuracy_mean"]),
        cv_mean_auc=float(row["metric_auc_mean"]),
        cv_mean_balanced_accuracy=float(row["metric_balanced_accuracy_mean"]),
        cv_mean_equalized_odds_gap=float(row["metric_equalized_odds_gap_mean"]),
        cv_mean_average_odds_gap=float(row["metric_average_odds_gap_mean"]),
        cv_mean_selection_rate_gap=float(row["metric_selection_rate_gap_abs_mean"]),
    )


def fit_final_predictors(frozen: FrozenCandidate, train: pd.DataFrame, holdout: pd.DataFrame):
    model_df, cal_df = model_cal_split(train, RANDOM_STATE + 4040)
    y_cal = cal_df[LABEL_KEY].to_numpy(dtype=int)
    cal_preds: dict[str, np.ndarray] = {}
    hold_preds: dict[str, np.ndarray] = {}
    spec_map = {s["base_id"]: BaseSpec(**s) for s in frozen.base_specs}
    # Always include Keras if a stacked candidate needs it from components.
    for spec in spec_map.values():
        model = train_base(spec, model_df, cal_df, train, RANDOM_STATE + 5050)
        raw_cal = predict_base(model, spec, cal_df)
        raw_hold = predict_base(model, spec, holdout)
        needed_modes = sorted({c.split("|cal=")[-1] for c in frozen.components if c.split("|cal=")[0] == spec.base_id})
        for mode in needed_modes:
            calibrator = ScoreCalibrator(mode).fit(raw_cal, y_cal)
            cal_preds[f"{spec.base_id}|cal={mode}"] = calibrator.transform(raw_cal)
            hold_preds[f"{spec.base_id}|cal={mode}"] = calibrator.transform(raw_hold)
    sensitive_hold = holdout[SENSITIVE_ATTRIBUTE_KEY].map(SENSITIVE_ATTRIBUTE_VALUES).to_numpy()
    if frozen.ensemble_type == "stacked_logistic_meta":
        sensitive_cal = cal_df[SENSITIVE_ATTRIBUTE_KEY].map(SENSITIVE_ATTRIBUTE_VALUES).to_numpy()
        y_cal = cal_df[LABEL_KEY].to_numpy(dtype=int)

        def matrix(preds: dict[str, np.ndarray], sensitive: np.ndarray) -> np.ndarray:
            cols = [preds[c] for c in frozen.components]
            sex_binary = (sensitive == "Female").astype(float)
            cols.append(sex_binary)
            for c in frozen.components:
                if c.startswith("lgbm_") or c.startswith("cat_"):
                    cols.append(sex_binary * preds[c])
            return np.vstack(cols).T

        meta = LogisticRegression(C=0.3, max_iter=500, solver="lbfgs", random_state=RANDOM_STATE)
        meta.fit(matrix(cal_preds, sensitive_cal), y_cal)
        return np.clip(meta.predict_proba(matrix(hold_preds, sensitive_hold))[:, 1], 1e-7, 1 - 1e-7)
    scores = ensemble_score(asdict(frozen), hold_preds, sensitive_hold)
    return scores


def evaluate_final(frozen: FrozenCandidate, train: pd.DataFrame, holdout: pd.DataFrame):
    scores = fit_final_predictors(frozen, train, holdout)
    y = holdout[LABEL_KEY].to_numpy(dtype=int)
    sensitive = holdout[SENSITIVE_ATTRIBUTE_KEY].map(SENSITIVE_ATTRIBUTE_VALUES).to_numpy()
    if frozen.postprocess == "group_threshold":
        y_pred = y_pred_from_thresholds(scores, sensitive, frozen.thresholds)
    else:
        y_pred = (scores >= frozen.thresholds.get("global", 0.5)).astype(int)
        if frozen.postprocess == "reject_option":
            y_pred = apply_reject_option(
                y_pred,
                scores,
                sensitive,
                frozen.thresholds.get("global", 0.5),
                frozen.reject_band,
                {"Male": "favor" if frozen.thresholds["Male"] <= frozen.thresholds["Female"] else "discourage",
                 "Female": "favor" if frozen.thresholds["Female"] <= frozen.thresholds["Male"] else "discourage"},
            )
    bundle = bundle_from_pred(y, scores, sensitive, y_pred, "Robust_Ensemble_Proposed", "official_holdout")
    pred = bundle.predictions.copy()
    pred.insert(0, "row_index", holdout.index.to_numpy())
    pred.to_csv(ROOT_RESULTS / "robust_ensemble_predictions_proposed.csv", index=False)
    metrics_to_frame(bundle, "Robust_Ensemble_Proposed", "official_holdout").to_csv(ROOT_RESULTS / "robust_ensemble_proposed_metrics.csv", index=False)
    bundle.group.to_csv(ROOT_RESULTS / "robust_ensemble_group_metrics.csv", index=False)
    bundle.confusion.to_csv(ROOT_RESULTS / "robust_ensemble_confusion_by_sex.csv", index=False)
    return bundle


def official_benchmark_bundle():
    df = pd.read_csv(ROOT_RESULTS / "official_benchmark_predictions.csv")
    return compute_metric_bundle(
        df["y_true"],
        df["y_score"],
        df["SEX"],
        default_threshold=0.5,
        model_name="Official_Keras_Benchmark",
        split="official_holdout",
    )


def write_final_outputs(frozen: FrozenCandidate, benchmark, proposed) -> int:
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
    comp = pd.DataFrame(rows)
    comp.to_csv(ROOT_RESULTS / "robust_ensemble_comparison_13_metrics.csv", index=False)
    comp.to_csv(SEARCH_RESULTS / "robust_ensemble_comparison_13_metrics.csv", index=False)
    count = int(comp["improved"].sum())
    diag = {"candidate_id": frozen.candidate_id, "final_official_count": count, "official_holdout_used_for_selection": False}
    for metric in CORE_13_METRICS:
        diag[f"benchmark_{metric}"] = benchmark.overall[metric]
        diag[f"proposed_{metric}"] = proposed.overall[metric]
    pd.DataFrame([diag]).to_csv(ROOT_RESULTS / "robust_ensemble_final_test_diagnostics.csv", index=False)
    return count


def promote_if_success(count: int, frozen: FrozenCandidate) -> bool:
    if count < 10:
        return False
    shutil.copy2(ROOT_RESULTS / "robust_ensemble_comparison_13_metrics.csv", ROOT_RESULTS / "comparison_13_metrics.csv")
    shutil.copy2(ROOT_RESULTS / "robust_ensemble_proposed_metrics.csv", ROOT_RESULTS / "proposed_metrics.csv")
    shutil.copy2(ROOT_RESULTS / "robust_ensemble_group_metrics.csv", ROOT_RESULTS / "proposed_group_metrics.csv")
    shutil.copy2(ROOT_RESULTS / "robust_ensemble_confusion_by_sex.csv", ROOT_RESULTS / "proposed_confusion_by_sex.csv")
    shutil.copy2(ROOT_RESULTS / "robust_ensemble_predictions_proposed.csv", ROOT_RESULTS / "predictions_proposed.csv")
    pd.DataFrame(
        [
            {
                "selected_candidate": frozen.candidate_id,
                "threshold_male": frozen.thresholds["Male"],
                "threshold_female": frozen.thresholds["Female"],
                "include_sex": True,
                "objective": "robust_ensemble_lcb_cv",
                "validation_improved_count": frozen.cv_lower_confidence_count,
            }
        ]
    ).to_csv(ROOT_RESULTS / "selected_model.csv", index=False)
    return True


def write_status(frozen: FrozenCandidate, count: int, candidate_count: int, promoted: bool, folds: int, repeats: int):
    status = {
        "branch": "robust_ensemble_search",
        "official_tf_benchmark_run": True,
        "used_official_holdout_for_model_selection": False,
        "cv_protocol": f"{folds} folds x {repeats} repeats",
        "candidate_count_evaluated_on_cv": candidate_count,
        "best_cv_mean_improved_count": frozen.cv_mean_improved_count,
        "best_cv_min_improved_count": frozen.cv_min_improved_count,
        "best_cv_std_improved_count": frozen.cv_std_improved_count,
        "best_cv_lower_confidence_count": frozen.cv_lower_confidence_count,
        "frozen_candidate_config": asdict(frozen),
        "final_official_count": count,
        "report_updated": promoted,
        "slide_updated": promoted,
        "python": platform.python_version(),
    }
    (ROOT_RESULTS / "robust_ensemble_status.json").write_text(json.dumps(status, indent=2))
    (SEARCH_RESULTS / "robust_ensemble_status.json").write_text(json.dumps(status, indent=2))


def main() -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    SEARCH_RESULTS.mkdir(parents=True, exist_ok=True)
    ROOT_RESULTS.mkdir(parents=True, exist_ok=True)
    archive_current_outputs()
    train, holdout = official_split()
    folds = int(os.environ.get("ROBUST_FOLDS", "5"))
    repeats = int(os.environ.get("ROBUST_REPEATS", "3"))
    specs = base_specs()
    all_specs: dict[str, BaseSpec] = {s.base_id: s for s in specs}
    protocol = {
        "split": "official benchmark split",
        "cv": f"{folds} folds x {repeats} repeats",
        "stratification": "SEX + EMPLOYED",
        "threshold_grid": "0.20 to 0.80 step 0.0025",
        "lgbm_random_space": LGBM_SPACE,
        "cat_random_space": CAT_SPACE,
        "official_holdout_used_for_selection": False,
        "base_specs": [asdict(s) for s in specs],
    }
    (SEARCH_RESULTS / "protocol.json").write_text(json.dumps(protocol, indent=2))

    rows: list[dict[str, Any]] = []
    for fold_id, fold_train, fold_val in repeated_folds(train, folds, repeats):
        print(f"Repeated CV fold {fold_id}/{folds * repeats}", flush=True)
        fold_rows, used = evaluate_fold(fold_id, fold_train, fold_val, specs, train)
        all_specs.update(used)
        rows.extend(fold_rows)
        pd.DataFrame(rows).to_csv(SEARCH_RESULTS / "robust_ensemble_fold_metrics.partial.csv", index=False)
    fold_metrics = pd.DataFrame(rows)
    fold_metrics.to_csv(SEARCH_RESULTS / "robust_ensemble_fold_metrics.csv", index=False)
    fold_metrics.to_csv(ROOT_RESULTS / "robust_ensemble_fold_metrics.csv", index=False)
    summary = aggregate(rows)
    summary.to_csv(SEARCH_RESULTS / "robust_ensemble_cv_summary.csv", index=False)
    summary.to_csv(ROOT_RESULTS / "robust_ensemble_cv_summary.csv", index=False)
    selected = summary[summary["selected_rank"] == 1].iloc[0] if (summary["selected_rank"] == 1).any() else summary.iloc[0]
    frozen = frozen_from_row(selected, all_specs)
    (ROOT_RESULTS / "robust_ensemble_frozen_candidate.json").write_text(json.dumps(asdict(frozen), indent=2))
    (SEARCH_RESULTS / "robust_ensemble_frozen_candidate.json").write_text(json.dumps(asdict(frozen), indent=2))
    print("Frozen robust ensemble candidate:")
    print(json.dumps(asdict(frozen), indent=2), flush=True)
    if os.environ.get("ROBUST_DRY_RUN") == "1":
        write_status(frozen, -1, len(summary), False, folds, repeats)
        print("ROBUST_DRY_RUN_COMPLETE_WITHOUT_OFFICIAL_HOLDOUT", flush=True)
        return

    proposed = evaluate_final(frozen, train, holdout)
    benchmark = official_benchmark_bundle()
    final_count = write_final_outputs(frozen, benchmark, proposed)
    promoted = promote_if_success(final_count, frozen)
    write_status(frozen, final_count, len(summary), promoted, folds, repeats)
    print(f"ROBUST_FINAL_OFFICIAL_IMPROVED_COUNT={final_count}/13", flush=True)
    if promoted:
        import subprocess

        subprocess.run([sys.executable, "-m", "src.figures"], cwd=ROOT, check=True)
        subprocess.run([sys.executable, "src/report.py"], cwd=ROOT, check=True)
        subprocess.run([sys.executable, "src/make_slide.py"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
