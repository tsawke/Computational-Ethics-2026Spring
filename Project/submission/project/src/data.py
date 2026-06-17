"""Data utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import RANDOM_STATE


# schema keys
LABEL_KEY = "EMPLOYED"
SENSITIVE_ATTRIBUTE_KEY = "SEX"
SENSITIVE_ATTRIBUTE_VALUES = {1.0: "Male", 2.0: "Female"}

# numeric feature
CONTINUOUS_COLUMNS = ["AGEP"]


@dataclass(frozen=True)
class SplitData:
    # split bundle
    full: pd.DataFrame
    train_full: pd.DataFrame
    train_core: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def load_dataset(csv_path: str | Path = "acsemployment_2018_ca_tx.csv") -> pd.DataFrame:
    # load csv
    df = pd.read_csv(csv_path)

    # stable dtypes
    df[LABEL_KEY] = df[LABEL_KEY].astype(int)
    df[SENSITIVE_ATTRIBUTE_KEY] = df[SENSITIVE_ATTRIBUTE_KEY].astype(float)
    return df


def add_sex_name(df: pd.DataFrame) -> pd.DataFrame:
    # readable group labels
    out = df.copy()
    out["SEX_NAME"] = out[SENSITIVE_ATTRIBUTE_KEY].map(SENSITIVE_ATTRIBUTE_VALUES)
    return out


def make_splits(
    df: pd.DataFrame,
    random_state: int = RANDOM_STATE,
    train_frac: float = 0.8,
    validation_frac_within_train: float = 0.2,
) -> SplitData:
    # official holdout split
    train_full = df.sample(frac=train_frac, random_state=random_state)
    test = df.drop(train_full.index)

    # SEX-label stratify
    stratify_key = (
        train_full[SENSITIVE_ATTRIBUTE_KEY].astype(str)
        + "_"
        + train_full[LABEL_KEY].astype(str)
    )
    train_core, validation = train_test_split(
        train_full,
        test_size=validation_frac_within_train,
        random_state=random_state,
        stratify=stratify_key,
    )

    return SplitData(
        full=df.copy(),
        train_full=train_full.copy(),
        train_core=train_core.copy(),
        validation=validation.copy(),
        test=test.copy(),
    )


def feature_columns(include_sex: bool = True) -> list[str]:
    # benchmark feature order
    columns = [
        "AGEP",
        "SCHL",
        "MAR",
        "RELP",
        "DIS",
        "ESP",
        "CIT",
        "MIG",
        "MIL",
        "ANC",
        "NATIVITY",
        "DEAR",
        "DEYE",
        "DREM",
        "SEX",
        "RAC1P",
    ]
    if not include_sex:
        columns.remove(SENSITIVE_ATTRIBUTE_KEY)
    return columns


def categorical_columns(include_sex: bool = True) -> list[str]:
    # non-continuous columns
    return [c for c in feature_columns(include_sex=include_sex) if c not in CONTINUOUS_COLUMNS]


def split_xy(
    df: pd.DataFrame,
    include_sex: bool = True,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    # model inputs
    x = df[feature_columns(include_sex=include_sex)].copy()

    # label and sensitive slice
    y = df[LABEL_KEY].astype(int).copy()
    sensitive = df[SENSITIVE_ATTRIBUTE_KEY].map(SENSITIVE_ATTRIBUTE_VALUES).copy()
    return x, y, sensitive


def make_stratify_key(df: pd.DataFrame) -> pd.Series:
    # SEX x label
    return df[SENSITIVE_ATTRIBUTE_KEY].astype(str) + "_" + df[LABEL_KEY].astype(str)
