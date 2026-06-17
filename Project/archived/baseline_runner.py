"""Benchmark and MinDiff runner preserving the project notebook structure."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import RANDOM_STATE
from .data import (
    LABEL_KEY,
    SENSITIVE_ATTRIBUTE_KEY,
    SENSITIVE_ATTRIBUTE_VALUES,
    SplitData,
    load_dataset,
    make_splits,
    split_xy,
)
from .metrics import compute_metric_bundle, metrics_to_frame


BATCH_SIZE = 100
EPOCHS = 10
MIN_DIFF_BATCH_SIZE = 50


def _set_tf_env() -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("PYTHONHASHSEED", str(RANDOM_STATE))


def _import_tensorflow_stack() -> tuple[Any | None, Any | None, str | None]:
    """Import TensorFlow and TensorFlow Model Remediation if available."""

    _set_tf_env()
    try:
        import tensorflow as tf
    except Exception as exc:
        return None, None, f"tensorflow import failed: {exc!r}"
    try:
        from tensorflow_model_remediation import min_diff
    except Exception as exc:
        return tf, None, f"tensorflow_model_remediation import failed: {exc!r}"
    return tf, min_diff, None


def dataframe_to_dataset(tf, dataframe: pd.DataFrame):
    dataframe = dataframe.copy()
    labels = dataframe.pop(LABEL_KEY)
    return tf.data.Dataset.from_tensor_slices((dict(dataframe), labels))


def build_base_model(tf, acs_df: pd.DataFrame):
    """Build the exact benchmark Keras model from benchmark.ipynb."""

    inputs = {}
    features = acs_df.copy()
    features.pop(LABEL_KEY)
    for name, _column in features.items():
        if name != LABEL_KEY:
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
    base_model = tf.keras.Model(inputs, outputs)
    metrics = [
        tf.keras.metrics.BinaryAccuracy(name="accuracy"),
        tf.keras.metrics.AUC(name="auc"),
    ]
    base_model.compile(
        optimizer="adam",
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=metrics,
    )
    return base_model, metrics


def run_tensorflow_baseline(
    splits: SplitData,
    *,
    output_dir: str | Path = "results",
    run_mindiff: bool = True,
) -> dict[str, Any]:
    """Run the original Keras benchmark and optional MinDiff training."""

    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    tf, min_diff, import_error = _import_tensorflow_stack()
    if tf is None:
        raise RuntimeError(import_error or "TensorFlow unavailable")

    tf.keras.utils.set_random_seed(RANDOM_STATE)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass

    base_model, metrics = build_base_model(tf, splits.full)
    acs_train_ds = dataframe_to_dataset(tf, splits.train_full)
    acs_train_batches = acs_train_ds.batch(BATCH_SIZE)
    acs_test_ds = dataframe_to_dataset(tf, splits.test)
    acs_test_batches = acs_test_ds.batch(BATCH_SIZE)
    acs_validation_ds = dataframe_to_dataset(tf, splits.validation)
    acs_validation_batches = acs_validation_ds.batch(BATCH_SIZE)

    history = base_model.fit(acs_train_batches, epochs=EPOCHS, verbose=2)
    base_model.evaluate(acs_test_batches, batch_size=BATCH_SIZE, verbose=2)
    base_pred = base_model.predict(acs_test_batches, batch_size=BATCH_SIZE, verbose=0).reshape(-1)
    base_val_pred = base_model.predict(
        acs_validation_batches, batch_size=BATCH_SIZE, verbose=0
    ).reshape(-1)

    y_test = splits.test[LABEL_KEY].to_numpy(dtype=int)
    s_test = splits.test[SENSITIVE_ATTRIBUTE_KEY].map(SENSITIVE_ATTRIBUTE_VALUES).to_numpy()
    y_val = splits.validation[LABEL_KEY].to_numpy(dtype=int)
    s_val = splits.validation[SENSITIVE_ATTRIBUTE_KEY].map(SENSITIVE_ATTRIBUTE_VALUES).to_numpy()
    base_bundle = compute_metric_bundle(
        y_test,
        base_pred,
        s_test,
        default_threshold=0.5,
        model_name="Benchmark",
        split="test",
    )
    base_val_bundle = compute_metric_bundle(
        y_val,
        base_val_pred,
        s_val,
        default_threshold=0.5,
        model_name="Benchmark",
        split="validation",
    )
    metrics_to_frame(base_bundle, "Benchmark", "test").to_csv(
        output_dir / "baseline_metrics.csv", index=False
    )
    metrics_to_frame(base_val_bundle, "Benchmark", "validation").to_csv(
        output_dir / "baseline_metrics_validation.csv", index=False
    )
    base_bundle.group.to_csv(output_dir / "baseline_group_metrics.csv", index=False)
    base_bundle.confusion.to_csv(output_dir / "baseline_confusion_by_sex.csv", index=False)
    base_bundle.predictions.to_csv(output_dir / "predictions_baseline.csv", index=False)

    result: dict[str, Any] = {
        "tensorflow_run": True,
        "mindiff_run": False,
        "baseline_bundle": base_bundle,
        "baseline_validation_bundle": base_val_bundle,
        "history": history.history,
        "import_error": import_error,
    }

    if run_mindiff and min_diff is not None:
        sensitive_group_pos = splits.train_full[
            (splits.train_full[SENSITIVE_ATTRIBUTE_KEY] == 2.0)
            & (splits.train_full[LABEL_KEY] == 1)
        ]
        non_sensitive_group_pos = splits.train_full[
            (splits.train_full[SENSITIVE_ATTRIBUTE_KEY] == 1.0)
            & (splits.train_full[LABEL_KEY] == 1)
        ]
        sensitive_group_batches = dataframe_to_dataset(tf, sensitive_group_pos).batch(
            MIN_DIFF_BATCH_SIZE, drop_remainder=True
        )
        non_sensitive_group_batches = dataframe_to_dataset(tf, non_sensitive_group_pos).batch(
            MIN_DIFF_BATCH_SIZE, drop_remainder=True
        )
        acs_train_min_diff_ds = min_diff.keras.utils.pack_min_diff_data(
            original_dataset=acs_train_batches,
            sensitive_group_dataset=sensitive_group_batches,
            nonsensitive_group_dataset=non_sensitive_group_batches,
        )
        min_diff_model = min_diff.keras.MinDiffModel(
            original_model=base_model,
            loss=min_diff.losses.MMDLoss(),
            loss_weight=1,
        )
        min_diff_model.compile(
            optimizer="adam",
            loss=tf.keras.losses.BinaryCrossentropy(from_logits=False),
            metrics=metrics,
        )
        min_diff_model.fit(acs_train_min_diff_ds, epochs=EPOCHS, verbose=2)
        min_diff_model.evaluate(acs_test_batches, batch_size=BATCH_SIZE, verbose=2)
        mindiff_pred = min_diff_model.predict(
            acs_test_batches, batch_size=BATCH_SIZE, verbose=0
        ).reshape(-1)
        mindiff_val_pred = min_diff_model.predict(
            acs_validation_batches, batch_size=BATCH_SIZE, verbose=0
        ).reshape(-1)
        mindiff_bundle = compute_metric_bundle(
            y_test,
            mindiff_pred,
            s_test,
            default_threshold=0.5,
            model_name="MinDiff",
            split="test",
        )
        mindiff_val_bundle = compute_metric_bundle(
            y_val,
            mindiff_val_pred,
            s_val,
            default_threshold=0.5,
            model_name="MinDiff",
            split="validation",
        )
        metrics_to_frame(mindiff_bundle, "MinDiff", "test").to_csv(
            output_dir / "mindiff_metrics.csv", index=False
        )
        metrics_to_frame(mindiff_val_bundle, "MinDiff", "validation").to_csv(
            output_dir / "mindiff_metrics_validation.csv", index=False
        )
        mindiff_bundle.group.to_csv(output_dir / "mindiff_group_metrics.csv", index=False)
        mindiff_bundle.confusion.to_csv(output_dir / "mindiff_confusion_by_sex.csv", index=False)
        mindiff_bundle.predictions.to_csv(output_dir / "predictions_mindiff.csv", index=False)
        result["mindiff_run"] = True
        result["mindiff_bundle"] = mindiff_bundle
        result["mindiff_validation_bundle"] = mindiff_val_bundle
    elif import_error:
        result["mindiff_error"] = import_error

    with (output_dir / "tensorflow_benchmark_status.json").open("w") as f:
        json.dump(
            {
                "tensorflow_run": result["tensorflow_run"],
                "mindiff_run": result["mindiff_run"],
                "import_error": import_error,
                "python_note": "Full TFMA/Fairness Indicators stack may require x86_64/Linux.",
            },
            f,
            indent=2,
        )
    return result


def run_sklearn_reference_baseline(
    splits: SplitData,
    *,
    output_dir: str | Path = "results",
) -> dict[str, Any]:
    """Fallback baseline only when TensorFlow cannot run.

    This is explicitly labeled as a reference baseline, not the official
    TensorFlow benchmark. It lets downstream scripts render complete artifacts
    while the README/report preserve the reproducibility caveat.
    """

    from sklearn.compose import ColumnTransformer
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    from .data import categorical_columns, feature_columns

    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    x_train, y_train, _ = split_xy(splits.train_full, include_sex=True)
    x_test, y_test, s_test = split_xy(splits.test, include_sex=True)
    x_val, y_val, s_val = split_xy(splits.validation, include_sex=True)
    pre = ColumnTransformer(
        [("scale", StandardScaler(), feature_columns(include_sex=True))],
        remainder="drop",
    )
    model = Pipeline(
        [
            ("preprocess", pre),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    solver="adam",
                    batch_size=BATCH_SIZE,
                    max_iter=25,
                    random_state=RANDOM_STATE,
                    early_stopping=True,
                    n_iter_no_change=5,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    pred = model.predict_proba(x_test)[:, 1]
    val_pred = model.predict_proba(x_val)[:, 1]
    bundle = compute_metric_bundle(
        y_test,
        pred,
        s_test,
        default_threshold=0.5,
        model_name="Reference_MLP_Baseline",
        split="test",
    )
    val_bundle = compute_metric_bundle(
        y_val,
        val_pred,
        s_val,
        default_threshold=0.5,
        model_name="Reference_MLP_Baseline",
        split="validation",
    )
    metrics_to_frame(bundle, "Reference_MLP_Baseline", "test").to_csv(
        output_dir / "baseline_metrics.csv", index=False
    )
    metrics_to_frame(val_bundle, "Reference_MLP_Baseline", "validation").to_csv(
        output_dir / "baseline_metrics_validation.csv", index=False
    )
    bundle.group.to_csv(output_dir / "baseline_group_metrics.csv", index=False)
    bundle.confusion.to_csv(output_dir / "baseline_confusion_by_sex.csv", index=False)
    bundle.predictions.to_csv(output_dir / "predictions_baseline.csv", index=False)
    with (output_dir / "tensorflow_benchmark_status.json").open("w") as f:
        json.dump(
            {
                "tensorflow_run": False,
                "mindiff_run": False,
                "import_error": "TensorFlow benchmark unavailable; generated Reference_MLP_Baseline for local metric plumbing only.",
                "is_official_benchmark": False,
            },
            f,
            indent=2,
        )
    return {
        "tensorflow_run": False,
        "mindiff_run": False,
        "baseline_bundle": bundle,
        "baseline_validation_bundle": val_bundle,
    }


def load_overall_metrics(path: str | Path) -> dict[str, float]:
    df = pd.read_csv(path)
    if {"metric", "value"}.issubset(df.columns):
        return dict(zip(df["metric"], df["value"]))
    return df.iloc[0].to_dict()


def main() -> None:
    df = load_dataset()
    splits = make_splits(df)
    try:
        run_tensorflow_baseline(splits)
    except Exception as exc:
        print(f"TensorFlow benchmark failed: {exc!r}")
        run_sklearn_reference_baseline(splits)


if __name__ == "__main__":
    main()
