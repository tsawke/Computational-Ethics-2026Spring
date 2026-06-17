from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np
import pandas as pd
from sklearn.base import clone

from baseline_model import build_wage_model, prepare_features
from config import RANDOM_STATE, SENSITIVE_COLS


def counterfactual_sensitive_augmentation(
    frame: pd.DataFrame,
    target: pd.Series,
    gender_values: list[str] | None = None,
    race_values: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    X = prepare_features(frame)
    y = pd.Series(target).reset_index(drop=True)

    if gender_values is None:
        gender_values = sorted(X["gender"].astype(str).unique().tolist())
    if race_values is None:
        race_values = sorted(X["race"].astype(str).unique().tolist())

    # Same person, same wage, different sensitive-attribute setting.
    blocks = []
    labels = []
    for gender, race in product(gender_values, race_values):
        block = X.copy()
        block["gender"] = gender
        block["race"] = race
        blocks.append(block)
        labels.append(y)

    return pd.concat(blocks, ignore_index=True), pd.concat(labels, ignore_index=True)


@dataclass
class CounterfactualFairWageRegressor:
    base_model: object | None = None
    sensitive_cols: tuple[str, ...] = tuple(SENSITIVE_COLS)
    shift_strength: float = 0.45
    prediction_floor: float = 0.0
    prediction_ceiling: float | None = None
    random_state: int = RANDOM_STATE
    group_shifts_: dict[tuple[str, str], float] = field(default_factory=dict, init=False)
    global_prediction_mean_: float = field(default=0.0, init=False)
    model_: object | None = field(default=None, init=False)

    def fit(self, frame: pd.DataFrame, target: pd.Series):
        X_original = prepare_features(frame)
        X_aug, y_aug = counterfactual_sensitive_augmentation(X_original, target)

        self.model_ = clone(self.base_model) if self.base_model is not None else build_wage_model(self.random_state)
        self.model_.fit(X_aug, y_aug)

        raw_pred = np.asarray(self.model_.predict(X_original), dtype=float)
        self.global_prediction_mean_ = float(np.mean(raw_pred))
        self.group_shifts_.clear()

        # Store average group offsets from the model's own training predictions.
        for col in self.sensitive_cols:
            groups = X_original[col].astype(str)
            for group_value in sorted(groups.unique()):
                mask = groups == group_value
                group_mean = float(np.mean(raw_pred[mask]))
                self.group_shifts_[(col, group_value)] = group_mean - self.global_prediction_mean_

        if self.prediction_ceiling is None:
            self.prediction_ceiling = float(np.max(target))
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("CounterfactualFairWageRegressor must be fitted before prediction.")

        X = prepare_features(frame)
        raw_pred = np.asarray(self.model_.predict(X), dtype=float)
        adjustment = np.zeros(len(X), dtype=float)

        for col in self.sensitive_cols:
            values = X[col].astype(str)
            shifts = values.map(lambda value: self.group_shifts_.get((col, value), 0.0)).to_numpy(dtype=float)
            adjustment += shifts / max(len(self.sensitive_cols), 1)

        # Only use part of the offset; full correction was too blunt here.
        debiased = raw_pred - self.shift_strength * adjustment
        return np.clip(debiased, self.prediction_floor, self.prediction_ceiling)


def train_mitigated_model(frame: pd.DataFrame, target: pd.Series):
    model = CounterfactualFairWageRegressor()
    model.fit(frame, target)
    return model
