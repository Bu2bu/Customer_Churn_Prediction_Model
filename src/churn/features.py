"""Feature engineering: churn label + numeric derived features."""

from __future__ import annotations

import pandas as pd

from .config import INTERNET_SERVICES

# Sentinel in EndDate meaning "contract still active".
_ACTIVE_MARKER = "No"
# Data extract cutoff — used to compute duration for still-active contracts.
_DATA_CUTOFF = "2020-02-01"


def add_churn_status(df: pd.DataFrame) -> pd.DataFrame:
    """Add binary target `status`: 1 if the contract has ended, else 0."""
    df = df.copy()
    df["status"] = (df["EndDate"] != _ACTIVE_MARKER).astype(int)
    return df


def add_contract_duration(df: pd.DataFrame) -> pd.DataFrame:
    """Add `days_difference` = days between BeginDate and effective end."""
    df = df.copy()
    begin = pd.to_datetime(df["BeginDate"])
    end = pd.to_datetime(df["EndDate"].replace(_ACTIVE_MARKER, _DATA_CUTOFF))
    df["days_difference"] = (end - begin).dt.days
    return df


def add_internet_count(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse the seven per-service columns into a single 'Yes'-count feature.

    The individual internet-service columns are highly collinear (users tend to
    subscribe to multiple services together); a count feature preserves the
    signal without the multicollinearity.
    """
    df = df.copy()
    df["internet_count"] = df[INTERNET_SERVICES].apply(lambda row: (row == "Yes").sum(), axis=1)
    return df


def _build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic feature construction shared by training and prediction."""
    df = add_contract_duration(df)
    df = add_internet_count(df)
    return df.drop(columns=["BeginDate", "EndDate", *INTERNET_SERVICES])


def prepare_for_training(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) ready for the sklearn pipeline. Requires EndDate for the label."""
    df = add_churn_status(df)
    y = df["status"]
    X = _build_features(df.drop(columns=["status"]))
    return X, y


def prepare_for_prediction(df: pd.DataFrame) -> pd.DataFrame:
    """Return X for scoring new customers. No target created."""
    return _build_features(df)
