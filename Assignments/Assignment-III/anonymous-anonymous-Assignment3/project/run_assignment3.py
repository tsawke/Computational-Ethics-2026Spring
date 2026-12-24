from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# Limit thread pools before sklearn is imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from baseline_model import predict_wage, train_baseline_model
from bias_evaluation import dataset_group_summary, evaluate_model_bias, regression_metrics
from config import (
    EVAL_SENSITIVE_COLS,
    FIGURES_DIR,
    HIGH_WAGE_QUANTILE,
    MODELS_DIR,
    RANDOM_STATE,
    RESULTS_DIR,
    SAMPLE_SUBMISSION_PATH,
    TEST_PATH,
    TOP_LEVEL_SUBMISSION_PATH,
    TRAIN_PATH,
)
from mitigated_model import train_mitigated_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CS340 Assignment 3 bias mitigation pipeline.")
    parser.add_argument("--train-path", type=Path, default=TRAIN_PATH)
    parser.add_argument("--test-path", type=Path, default=TEST_PATH)
    parser.add_argument("--sample-submission-path", type=Path, default=SAMPLE_SUBMISSION_PATH)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--submission-path", type=Path, default=TOP_LEVEL_SUBMISSION_PATH)
    parser.add_argument("--skip-final-refit", action="store_true")
    return parser.parse_args()


def ensure_dirs(*paths: Path) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def save_sensitive_plots(train_df: pd.DataFrame, threshold: float, figures_dir: Path) -> None:
    plt.style.use("default")
    for attr in ["gender", "race"]:
        order = train_df[attr].value_counts().index.tolist()

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        train_df[attr].value_counts().loc[order].plot(kind="bar", ax=axes[0], color="#4c78a8")
        axes[0].set_title(f"{attr} count")
        axes[0].set_xlabel(attr)
        axes[0].set_ylabel("count")

        grouped = train_df.groupby(attr)["incwage"].agg(["mean", "median"]).loc[order]
        grouped.plot(kind="bar", ax=axes[1], color=["#f58518", "#54a24b"])
        axes[1].axhline(threshold, color="#b279a2", linestyle="--", linewidth=1.4, label="high-wage threshold")
        axes[1].set_title(f"{attr} and wage")
        axes[1].set_xlabel(attr)
        axes[1].set_ylabel("wage income")
        axes[1].legend()

        for ax in axes:
            ax.tick_params(axis="x", rotation=25)
            ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(figures_dir / f"dataset_{attr}_bias.png", dpi=180)
        plt.close(fig)


def save_before_after_plot(summary: pd.DataFrame, figures_dir: Path) -> None:
    metrics = [
        "demographic_parity_gap",
        "equal_opportunity_gap",
        "predicted_mean_wage_gap",
    ]
    for attr in ["gender", "race"]:
        sub = summary[summary["attribute"] == attr].set_index("model")
        fig, axes = plt.subplots(1, len(metrics), figsize=(13.2, 3.8))
        for ax, metric in zip(axes, metrics):
            sub.loc[["baseline_biased", "mitigated"], metric].plot(
                kind="bar",
                ax=ax,
                color=["#e45756", "#54a24b"],
            )
            ax.set_title(metric.replace("_", " "))
            ax.set_xlabel("")
            ax.grid(axis="y", alpha=0.25)
            ax.tick_params(axis="x", rotation=20)
        fig.suptitle(f"Bias before and after mitigation: {attr}", y=1.02)
        fig.tight_layout()
        fig.savefig(figures_dir / f"before_after_{attr}_bias.png", dpi=180, bbox_inches="tight")
        plt.close(fig)


def write_submission(
    predictions: np.ndarray,
    test_df: pd.DataFrame,
    path: Path,
    sample_submission_path: Path | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    prediction_table = pd.DataFrame(
        {
            "id": test_df["id"].astype(int),
            "incwage": np.rint(predictions).astype(int),
        }
    )

    if sample_submission_path is not None and sample_submission_path.exists():
        sample_submission = pd.read_csv(sample_submission_path)
        if "id" not in sample_submission.columns:
            raise ValueError(f"Sample submission {sample_submission_path} does not contain an id column.")
        submission = sample_submission[["id"]].merge(
            prediction_table,
            on="id",
            how="left",
            validate="one_to_one",
        )
        if submission["incwage"].isna().any():
            raise ValueError("Some sample-submission ids are missing from the test predictions.")
        submission["incwage"] = submission["incwage"].astype(int)
    else:
        submission = prediction_table

    submission.to_csv(path, index=False)


def main() -> int:
    args = parse_args()
    ensure_dirs(args.results_dir, args.figures_dir, args.models_dir)

    train_df = pd.read_csv(args.train_path)
    test_df = pd.read_csv(args.test_path)
    wage_threshold = float(train_df["incwage"].quantile(HIGH_WAGE_QUANTILE))
    y = train_df["incwage"].copy()

    # First look at the data itself, before blaming the model.
    dataset_summary = dataset_group_summary(train_df, wage_threshold, EVAL_SENSITIVE_COLS)
    dataset_summary.to_csv(args.results_dir / "dataset_sensitive_summary.csv", index=False)
    save_sensitive_plots(train_df, wage_threshold, args.figures_dir)

    stratify = (y >= wage_threshold).astype(int)
    train_part, valid_part = train_test_split(
        train_df,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=stratify,
    )

    baseline_model = train_baseline_model(train_part, train_part["incwage"])
    baseline_pred = predict_wage(
        baseline_model,
        valid_part,
        upper=float(train_part["incwage"].max()),
    )

    # Train the mitigation on exactly the same split for a fair before/after check.
    mitigated_model = train_mitigated_model(train_part, train_part["incwage"])
    mitigated_pred = mitigated_model.predict(valid_part)

    baseline_group, baseline_summary = evaluate_model_bias(
        valid_part,
        valid_part["incwage"],
        baseline_pred,
        wage_threshold,
        EVAL_SENSITIVE_COLS,
        "baseline_biased",
    )
    mitigated_group, mitigated_summary = evaluate_model_bias(
        valid_part,
        valid_part["incwage"],
        mitigated_pred,
        wage_threshold,
        EVAL_SENSITIVE_COLS,
        "mitigated",
    )

    group_tables = pd.concat([baseline_group, mitigated_group], ignore_index=True)
    summary_tables = pd.concat([baseline_summary, mitigated_summary], ignore_index=True)

    group_tables.to_csv(args.results_dir / "bias_group_metrics_before_after.csv", index=False)
    summary_tables.to_csv(args.results_dir / "bias_summary_before_after.csv", index=False)

    validation_metrics = pd.DataFrame(
        [
            {"model": "baseline_biased", **regression_metrics(valid_part["incwage"], baseline_pred)},
            {"model": "mitigated", **regression_metrics(valid_part["incwage"], mitigated_pred)},
        ]
    )
    validation_metrics.to_csv(args.results_dir / "validation_model_performance.csv", index=False)

    pd.DataFrame(
        {
            "id": valid_part["id"].to_numpy(),
            "actual_incwage": valid_part["incwage"].to_numpy(),
            "baseline_pred_incwage": baseline_pred,
            "mitigated_pred_incwage": mitigated_pred,
            "gender": valid_part["gender"].to_numpy(),
            "race": valid_part["race"].to_numpy(),
        }
    ).to_csv(args.results_dir / "validation_predictions_before_after.csv", index=False)

    save_before_after_plot(summary_tables, args.figures_dir)

    if args.skip_final_refit:
        final_baseline_model = baseline_model
        final_mitigated_model = mitigated_model
    else:
        final_baseline_model = train_baseline_model(train_df, y)
        final_mitigated_model = train_mitigated_model(train_df, y)

    joblib.dump(final_baseline_model, args.models_dir / "baseline_biased_model.joblib")
    joblib.dump(final_mitigated_model, args.models_dir / "mitigated_model.joblib")

    baseline_test_pred = predict_wage(final_baseline_model, test_df, upper=float(y.max()))
    mitigated_test_pred = final_mitigated_model.predict(test_df)
    write_submission(
        mitigated_test_pred,
        test_df,
        args.results_dir / "submission.csv",
        args.sample_submission_path,
    )
    write_submission(mitigated_test_pred, test_df, args.submission_path, args.sample_submission_path)

    pd.DataFrame(
        {
            "id": test_df["id"].astype(int),
            "baseline_pred_incwage": np.rint(baseline_test_pred).astype(int),
            "mitigated_pred_incwage": np.rint(mitigated_test_pred).astype(int),
            "gender": test_df["gender"].to_numpy(),
            "race": test_df["race"].to_numpy(),
        }
    ).to_csv(args.results_dir / "test_predictions_before_after.csv", index=False)

    summary = {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "high_wage_quantile": HIGH_WAGE_QUANTILE,
        "high_wage_threshold": wage_threshold,
        "validation_metrics": validation_metrics.to_dict(orient="records"),
        "bias_summary": summary_tables.to_dict(orient="records"),
    }
    (args.results_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Validation model performance")
    print(validation_metrics.round(4).to_string(index=False))
    print()
    print("Bias summary before and after mitigation")
    print(summary_tables.round(4).to_string(index=False))
    print()
    print(f"Wrote test submission to {args.results_dir / 'submission.csv'}")
    print(f"Synchronized top-level submission to {args.submission_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
