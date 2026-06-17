from __future__ import annotations

import numpy as np
import pandas as pd

# Keep this import before sklearn so the thread limits in config take effect.
from config import CATEGORICAL_COLS, FEATURE_COLS, NUMERIC_COLS, RANDOM_STATE
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    X = frame.loc[:, FEATURE_COLS].copy()

    # occ and ind are code-like fields, so I keep them with the categories.
    for col in CATEGORICAL_COLS:
        X[col] = X[col].astype(str)
    for col in NUMERIC_COLS:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    return X


def build_wage_model(random_state: int = RANDOM_STATE) -> TransformedTargetRegressor:
    # Target encoding keeps the feature table compact for the large code columns.
    preprocess = ColumnTransformer(
        transformers=[
            (
                "categorical",
                TargetEncoder(
                    target_type="continuous",
                    smooth=20,
                    cv=3,
                    shuffle=True,
                    random_state=random_state,
                ),
                CATEGORICAL_COLS,
            ),
            ("numeric", StandardScaler(), NUMERIC_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    regressor = HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.06,
        max_iter=180,
        max_leaf_nodes=31,
        min_samples_leaf=35,
        l2_regularization=0.05,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=12,
        random_state=random_state,
    )

    # The wage target is very skewed, so I fit the model in log-wage space.
    return TransformedTargetRegressor(
        regressor=Pipeline(
            steps=[
                ("preprocess", preprocess),
                ("model", regressor),
            ]
        ),
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    )


def train_baseline_model(frame: pd.DataFrame, target: pd.Series):
    model = build_wage_model()
    model.fit(prepare_features(frame), target)
    return model


def predict_wage(model, frame: pd.DataFrame, lower: float = 0.0, upper: float | None = None) -> np.ndarray:
    pred = np.asarray(model.predict(prepare_features(frame)), dtype=float)
    if upper is None:
        return np.clip(pred, lower, None)
    return np.clip(pred, lower, upper)
