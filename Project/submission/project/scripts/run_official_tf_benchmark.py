"""Official TensorFlow benchmark."""

from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import LABEL_KEY, SENSITIVE_ATTRIBUTE_KEY, SENSITIVE_ATTRIBUTE_VALUES  # noqa: E402
from src.metrics import compute_metric_bundle, metrics_to_frame  # noqa: E402


RANDOM_STATE = 200
BATCH_SIZE = 100
EPOCHS = 10
PREDICTION_KEY = "PRED"
STATUS_PATH = ROOT / "results" / "official_benchmark_status.json"


def _write_status(**kwargs) -> None:
    # run status
    status = {
        "official_tf_benchmark_run": False,
        "official_benchmark_predictions_exported": False,
        "tfma_widget_run": False,
        "tfma_analyze_raw_data_run": False,
        "mindiff_run": False,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    status.update(kwargs)
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.write_text(json.dumps(status, indent=2, sort_keys=True))


def dataframe_to_dataset(tf, dataframe: pd.DataFrame):
    # pandas to tf.data
    dataframe = dataframe.copy()
    labels = dataframe.pop(LABEL_KEY)
    return tf.data.Dataset.from_tensor_slices((dict(dataframe), labels))


def build_official_base_model(tf, acs_df: pd.DataFrame):
    # official Keras inputs
    inputs = {}
    features = acs_df.copy()
    features.pop(LABEL_KEY)

    for name, _column in features.items():
        if name != LABEL_KEY:
            inputs[name] = tf.keras.Input(shape=(1,), name=name, dtype=tf.float64)

    def stack_dict(inputs, fun=tf.stack):
        # stable feature order
        values = []
        for key in sorted(inputs.keys()):
            values.append(tf.cast(inputs[key], tf.float64))
        return fun(values, axis=-1)

    # dense benchmark model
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
    return base_model


def try_tfma_analysis(test_df: pd.DataFrame, predictions) -> dict:
    # optional TFMA audit
    try:
        import tensorflow_model_analysis as tfma
        from google.protobuf import text_format
    except Exception as exc:
        return {
            "tfma_widget_run": False,
            "tfma_analyze_raw_data_run": False,
            "tfma_error": f"import failed: {exc!r}",
        }

    try:
        # Fairness Indicators config
        analysis = test_df.copy()
        analysis[SENSITIVE_ATTRIBUTE_KEY] = analysis[SENSITIVE_ATTRIBUTE_KEY].replace(
            SENSITIVE_ATTRIBUTE_VALUES
        )
        analysis[PREDICTION_KEY] = predictions
        eval_config_pbtxt = """
          model_specs {
            prediction_key: "%s"
            label_key: "%s" }
          metrics_specs {
            metrics { class_name: "ExampleCount" }
            metrics { class_name: "BinaryAccuracy" }
            metrics { class_name: "AUC" }
            metrics { class_name: "ConfusionMatrixPlot" }
            metrics {
              class_name: "FairnessIndicators"
              config: '{"thresholds": [0.50]}'
            }
          }
          slicing_specs {
            feature_keys: "%s"
          }
          slicing_specs {}
        """ % (PREDICTION_KEY, LABEL_KEY, SENSITIVE_ATTRIBUTE_KEY)
        eval_config = text_format.Parse(eval_config_pbtxt, tfma.EvalConfig())
        tfma.analyze_raw_data(analysis, eval_config)
        return {
            "tfma_analyze_raw_data_run": True,
            "tfma_widget_run": False,
            "tfma_error": "",
        }
    except Exception as exc:
        return {
            "tfma_widget_run": False,
            "tfma_analyze_raw_data_run": False,
            "tfma_error": f"analysis failed: {exc!r}",
        }


def main() -> None:
    # tensorflow setup
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    try:
        import numpy as np
        import tensorflow as tf
    except Exception as exc:
        _write_status(error=f"TensorFlow import failed: {exc!r}")
        raise

    tf.keras.utils.set_random_seed(RANDOM_STATE)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass

    acs_df = pd.read_csv(ROOT / "acsemployment_2018_ca_tx.csv")
    acs_df[LABEL_KEY] = acs_df[LABEL_KEY].astype(int)

    # benchmark training
    base_model = build_official_base_model(tf, acs_df)

    acs_train_df = acs_df.sample(frac=0.8, random_state=RANDOM_STATE)
    acs_train_ds = dataframe_to_dataset(tf, acs_train_df)
    acs_train_batches = acs_train_ds.batch(BATCH_SIZE)
    base_model.fit(acs_train_batches, epochs=EPOCHS, verbose=2)

    # benchmark holdout
    acs_test_df = acs_df.drop(acs_train_df.index).sample(frac=1.0)
    acs_test_ds = dataframe_to_dataset(tf, acs_test_df)
    acs_test_batches = acs_test_ds.batch(BATCH_SIZE)
    base_model.evaluate(acs_test_batches, batch_size=BATCH_SIZE, verbose=2)
    predictions = base_model.predict(acs_test_batches, batch_size=BATCH_SIZE, verbose=0).reshape(-1)

    # metric bundle
    sensitive = acs_test_df[SENSITIVE_ATTRIBUTE_KEY].map(SENSITIVE_ATTRIBUTE_VALUES)
    bundle = compute_metric_bundle(
        acs_test_df[LABEL_KEY].to_numpy(dtype=int),
        predictions,
        sensitive.to_numpy(),
        default_threshold=0.5,
        model_name="Official_Keras_Benchmark",
        split="test",
    )

    # prediction export
    pred_df = pd.DataFrame(
        {
            "row_index": acs_test_df.index,
            "model": "Official_Keras_Benchmark",
            "split": "test",
            "y_true": acs_test_df[LABEL_KEY].to_numpy(dtype=int),
            "y_score": predictions,
            "y_pred": bundle.predictions["y_pred"].to_numpy(dtype=int),
            "SEX": sensitive.to_numpy(),
            "threshold_Male": 0.5,
            "threshold_Female": 0.5,
        }
    )
    pred_df.to_csv(results_dir / "official_benchmark_predictions.csv", index=False)
    metrics_to_frame(bundle, "Official_Keras_Benchmark", "test").to_csv(
        results_dir / "official_benchmark_metrics.csv", index=False
    )
    bundle.group.to_csv(results_dir / "official_benchmark_group_metrics.csv", index=False)
    bundle.confusion.to_csv(results_dir / "official_benchmark_confusion_by_sex.csv", index=False)

    # status export
    tfma_status = try_tfma_analysis(acs_test_df, predictions)
    _write_status(
        official_tf_benchmark_run=True,
        official_benchmark_predictions_exported=True,
        tensorflow=getattr(tf, "__version__", "installed"),
        numpy=getattr(np, "__version__", "installed"),
        **tfma_status,
    )
    print("Official Keras benchmark predictions exported.")
    print(f"TFMA widget run: {tfma_status.get('tfma_widget_run', False)}")
    print(results_dir / "official_benchmark_predictions.csv")


if __name__ == "__main__":
    main()
