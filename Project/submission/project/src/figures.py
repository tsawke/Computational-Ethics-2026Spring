"""Figure utilities."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import RocCurveDisplay


# report gap bars
GAP_METRICS = [
    "sex_accuracy_gap_abs",
    "sex_auc_gap_abs",
    "selection_rate_gap_abs",
    "false_negative_rate_gap_abs",
    "false_positive_rate_gap_abs",
    "equalized_odds_gap",
]

# scorecard labels
SLICED_LABELS = {
    "example_count": "example count",
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced accuracy",
    "auc": "AUC",
    "f1": "F1",
    "precision": "precision",
    "recall": "recall",
    "false_negative_rate": "false negative rate",
    "false_positive_rate": "false positive rate",
    "true_negative_rate": "true negative rate",
    "true_positive_rate": "true positive rate",
    "negative_predictive_value": "negative predictive value",
    "error_rate": "error rate",
}


def _read_metrics(path: Path) -> dict[str, float]:
    # metric csv reader
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    if {"metric", "value"}.issubset(df.columns):
        return dict(zip(df["metric"], df["value"]))
    return df.iloc[0].to_dict()


def make_fairness_gap_comparison(
    results_dir: str | Path = "results",
    figures_dir: str | Path = "figures",
) -> Path:
    results_dir = Path(results_dir)
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(exist_ok=True, parents=True)

    # benchmark fallback
    benchmark_path = (
        results_dir / "official_benchmark_metrics.csv"
        if (results_dir / "official_benchmark_metrics.csv").exists()
        else results_dir / "baseline_metrics.csv"
    )

    # model rows
    models = {
        "Benchmark": _read_metrics(benchmark_path),
        "MinDiff": _read_metrics(results_dir / "mindiff_metrics.csv"),
        "Proposed": _read_metrics(results_dir / "proposed_metrics.csv"),
    }
    rows = []
    for model, metrics in models.items():
        if not metrics:
            continue
        for metric in GAP_METRICS:
            rows.append({"model": model, "metric": metric, "value": metrics.get(metric, np.nan)})
    df = pd.DataFrame(rows)
    if df.empty:
        return figures_dir / "fairness_gap_comparison.png"

    # grouped bar chart
    fig, ax = plt.subplots(figsize=(11, 5.8))
    pivot = df.pivot(index="metric", columns="model", values="value").reindex(GAP_METRICS)
    colors = {"Benchmark": "#5B677A", "MinDiff": "#8AA2C8", "Proposed": "#1F9D8A"}
    pivot.plot(kind="bar", ax=ax, color=[colors.get(c, "#888888") for c in pivot.columns], width=0.78)
    ax.set_title("Fairness Gap Comparison by SEX", fontsize=14, weight="bold")
    ax.set_ylabel("Absolute gap (lower is better)")
    ax.set_xlabel("")
    ax.set_xticklabels([m.replace("_gap_abs", "").replace("_", " ") for m in GAP_METRICS], rotation=25, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=len(pivot.columns), loc="upper right")
    fig.tight_layout()
    out = figures_dir / "fairness_gap_comparison.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def make_confusion_by_sex(
    results_dir: str | Path = "results",
    figures_dir: str | Path = "figures",
) -> Path:
    results_dir = Path(results_dir)
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(exist_ok=True, parents=True)

    # proposed confusion
    path = results_dir / "proposed_confusion_by_sex.csv"
    if not path.exists():
        path = results_dir / "baseline_confusion_by_sex.csv"
    df = pd.read_csv(path)

    # 2x2 matrices
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True, constrained_layout=True)
    for ax, group in zip(axes, ["Male", "Female"]):
        row = df[df["group"] == group].iloc[0]
        matrix = np.array([[row["TN"], row["FP"]], [row["FN"], row["TP"]]], dtype=float)
        im = ax.imshow(matrix, cmap="YlGnBu")
        ax.set_title(group, weight="bold")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["True 0", "True 1"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{int(matrix[i, j]):,}", ha="center", va="center", fontsize=10)
    fig.suptitle("Proposed Model Confusion Matrix by SEX", fontsize=14, weight="bold")
    fig.colorbar(im, ax=axes, fraction=0.035, pad=0.03)
    out = figures_dir / "confusion_by_sex.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def make_roc_by_sex(
    results_dir: str | Path = "results",
    figures_dir: str | Path = "figures",
) -> Path:
    results_dir = Path(results_dir)
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(exist_ok=True, parents=True)

    # proposed scores
    path = results_dir / "predictions_proposed.csv"
    if not path.exists():
        path = results_dir / "predictions_baseline.csv"
    df = pd.read_csv(path)

    # ROC by group
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    for group, color in [("Male", "#2F6BFF"), ("Female", "#C43C83")]:
        sub = df[df["SEX"] == group]
        if sub["y_true"].nunique() > 1:
            RocCurveDisplay.from_predictions(
                sub["y_true"], sub["y_score"], name=group, ax=ax, color=color
            )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1)
    ax.set_title("ROC Curves by SEX (Proposed)", fontsize=14, weight="bold")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out = figures_dir / "roc_by_sex.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def make_threshold_tradeoff(
    results_dir: str | Path = "results",
    figures_dir: str | Path = "figures",
) -> Path:
    results_dir = Path(results_dir)
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(exist_ok=True, parents=True)

    # selection log
    path = results_dir / "model_selection_log.csv"
    if not path.exists():
        return figures_dir / "threshold_tradeoff.png"
    df = pd.read_csv(path)
    df = df.dropna(subset=["validation_accuracy", "validation_equalized_odds_gap"], how="any")
    if df.empty:
        return figures_dir / "threshold_tradeoff.png"

    # accuracy-fairness scatter
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    sc = ax.scatter(
        df["validation_equalized_odds_gap"],
        df["validation_accuracy"],
        c=df.get("validation_improved_count", pd.Series(np.zeros(len(df)))),
        cmap="viridis",
        s=35,
        alpha=0.75,
    )
    top = df.sort_values(["validation_improved_count", "validation_accuracy"], ascending=False).head(1)
    if not top.empty:
        # selected candidate
        ax.scatter(
            top["validation_equalized_odds_gap"],
            top["validation_accuracy"],
            marker="*",
            s=260,
            color="#D63F2F",
            label="selected",
            edgecolor="white",
            linewidth=0.7,
        )
    ax.set_title("Validation Threshold Trade-off", fontsize=14, weight="bold")
    ax.set_xlabel("Equalized odds gap (lower is better)")
    ax.set_ylabel("Accuracy")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("13-metric improved count")
    fig.tight_layout()
    out = figures_dir / "threshold_tradeoff.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def _signed_delta(row: pd.Series, group: str) -> float:
    # direction-normalized delta
    direction = row["direction"]
    bench = float(row[f"benchmark_{group}"])
    proposed = float(row[f"proposed_{group}"])
    if direction == "equal":
        return 0.0
    if direction == "high":
        return proposed - bench
    return bench - proposed


def make_sliced_13_metric_scorecard(
    results_dir: str | Path = "results",
    figures_dir: str | Path = "figures",
) -> Path:
    results_dir = Path(results_dir)
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(exist_ok=True, parents=True)

    # sliced input
    path = results_dir / "sliced_13_metrics.csv"
    out = figures_dir / "sliced_13_metric_scorecard.png"
    if not path.exists():
        return out

    df = pd.read_csv(path)
    n = len(df)
    fig, ax = plt.subplots(figsize=(12.2, 7.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, n + 1.4)
    ax.axis("off")

    # layout anchors
    x_metric, x_male, x_female, x_rule = 0.03, 0.46, 0.64, 0.84
    header_y = n + 0.78
    ax.text(x_metric, header_y, "Metric", weight="bold", fontsize=12)
    ax.text(x_male, header_y, "Male change", weight="bold", fontsize=12, ha="center")
    ax.text(x_female, header_y, "Female change", weight="bold", fontsize=12, ha="center")
    ax.text(x_rule, header_y, "Sliced rule", weight="bold", fontsize=12, ha="center")
    ax.text(
        0.03,
        n + 1.18,
        "All 13 sliced metrics; positive change means improvement after metric direction is normalized.",
        fontsize=11,
        color="#334155",
    )

    pass_color = "#DCFCE7"
    fail_color = "#FEE2E2"
    neutral_color = "#E0F2FE"
    text_green = "#166534"
    text_red = "#991B1B"
    row_line = "#E2E8F0"

    for idx, row in df.iterrows():
        # pass/fail row
        y = n - idx
        is_pass = bool(row["improved"])
        bg = pass_color if is_pass else fail_color
        ax.add_patch(plt.Rectangle((0.015, y - 0.38), 0.97, 0.72, color=bg, alpha=0.68, lw=0))
        ax.plot([0.015, 0.985], [y - 0.42, y - 0.42], color=row_line, lw=0.6)

        metric = str(row["metric"])
        label = SLICED_LABELS.get(metric, metric.replace("_", " "))
        ax.text(x_metric, y, label, fontsize=10.5, va="center", color="#0F172A")

        # group deltas
        if row["direction"] == "equal":
            male_text = "same"
            female_text = "same"
            male_color = female_color = "#075985"
        else:
            male_delta = _signed_delta(row, "male") * 100.0
            female_delta = _signed_delta(row, "female") * 100.0
            male_text = f"{male_delta:+.2f} pp"
            female_text = f"{female_delta:+.2f} pp"
            male_color = text_green if bool(row["improved_male"]) else text_red
            female_color = text_green if bool(row["improved_female"]) else text_red

        ax.text(x_male, y, male_text, fontsize=10.5, va="center", ha="center", color=male_color)
        ax.text(x_female, y, female_text, fontsize=10.5, va="center", ha="center", color=female_color)
        ax.text(
            x_rule,
            y,
            "PASS" if is_pass else "FAIL",
            fontsize=10.5,
            va="center",
            ha="center",
            color=text_green if is_pass else text_red,
            weight="bold",
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor=neutral_color if row["direction"] == "equal" else "white",
                edgecolor="none",
                alpha=0.92,
            ),
        )

    fig.tight_layout(pad=0.4)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def make_all_figures(
    results_dir: str | Path = "results",
    figures_dir: str | Path = "figures",
) -> list[Path]:
    # report figures
    return [
        make_fairness_gap_comparison(results_dir, figures_dir),
        make_confusion_by_sex(results_dir, figures_dir),
        make_roc_by_sex(results_dir, figures_dir),
        make_threshold_tradeoff(results_dir, figures_dir),
        make_sliced_13_metric_scorecard(results_dir, figures_dir),
    ]


if __name__ == "__main__":
    for path in make_all_figures():
        print(path)
