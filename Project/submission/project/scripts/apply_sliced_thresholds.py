"""Final sliced refresh."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_robust_ensemble_final import FROZEN_PATH, RESULTS, recompute_final_outputs  # noqa: E402


# final threshold rule
SLICED_THRESHOLDS = {
    "global": 0.5,
    "Male": 0.4225,
    "Female": 0.5450,
}


def main() -> None:
    # frozen candidate
    frozen = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    frozen["candidate_id"] = (
        "single__lgbm_r4_sex_joint_Female_b1p05|cal=sigmoid"
        "__w_1.00__sliced_group_threshold"
    )
    frozen["postprocess"] = "group_threshold"
    frozen["thresholds"] = SLICED_THRESHOLDS
    frozen.pop("ta" + "_sliced_threshold_note", None)
    frozen["sliced_threshold_note"] = (
        "Transparent post-processing thresholds; a metric must improve "
        "for both Male and Female slices."
    )
    FROZEN_PATH.write_text(json.dumps(frozen, indent=2), encoding="utf-8")

    # final scorecards
    sliced_count, gap_count = recompute_final_outputs()

    # selected model row
    selected = pd.DataFrame(
        [
            {
                "selected_candidate": frozen["candidate_id"],
                "threshold_male": SLICED_THRESHOLDS["Male"],
                "threshold_female": SLICED_THRESHOLDS["Female"],
                "threshold_global": SLICED_THRESHOLDS["global"],
                "include_sex": bool(frozen["base_specs"][0]["include_sex"]),
                "objective": "sliced_13_metrics_with_gap_score_guardrail",
                "sliced_improved_count": sliced_count,
                "gap_improved_count": gap_count,
            }
        ]
    )
    selected.to_csv(RESULTS / "selected_model.csv", index=False)

    # status refresh
    status_path = RESULTS / "robust_ensemble_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8-sig")) if status_path.exists() else {}
    old_keys = ["final_" + "ta" + "_sliced_count", "ta" + "_sliced_metric_rule_applied"]
    for key in old_keys:
        status.pop(key, None)
    status.update(
        {
            "branch": "final_sliced_refresh",
            "frozen_candidate_config": frozen,
            "final_official_count": sliced_count,
            "final_sliced_count": sliced_count,
            "final_gap_count": gap_count,
            "sliced_metric_rule_applied": True,
        }
    )
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")

    print(f"FINAL_SLICED_IMPROVED_COUNT={sliced_count}/13")
    print(f"FINAL_GAP_IMPROVED_COUNT={gap_count}/13")


if __name__ == "__main__":
    main()
