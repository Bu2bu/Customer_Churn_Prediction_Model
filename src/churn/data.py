"""Load the four raw CSVs, merge into a single DataFrame, apply source-level cleaning."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import NO_PACKAGE_FILL, settings


def load_raw(data_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """Load contract / personal / internet / phone CSVs from `data_dir`.

    The customerID column becomes the index; BeginDate is parsed to datetime.
    EndDate stays as string because it uses the sentinel value ``"No"`` for
    active contracts, which downstream feature code handles.
    """
    d = Path(data_dir) if data_dir else settings.raw_data_dir
    contract = pd.read_csv(
        d / settings.contract_file,
        parse_dates=["BeginDate"],
        index_col=settings.id_column,
    )
    personal = pd.read_csv(d / settings.personal_file, index_col=settings.id_column)
    internet = pd.read_csv(d / settings.internet_file, index_col=settings.id_column)
    phone = pd.read_csv(d / settings.phone_file, index_col=settings.id_column)
    return {"contract": contract, "personal": personal, "internet": internet, "phone": phone}


def merge(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Left-join contract with the three service tables on customerID."""
    df = dfs["contract"].join(dfs["personal"])
    df = df.join(dfs["internet"])
    df = df.join(dfs["phone"])
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply source-level cleaning that is invariant across train/predict."""
    df = df.copy()
    # TotalCharges arrives as blank strings for day-0 contracts → coerce and fill with 0.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    # A customer with no internet/phone package legitimately has NaN across service columns.
    # Fill with a distinct sentinel so it becomes its own category downstream.
    for col in NO_PACKAGE_FILL:
        if col in df.columns:
            df[col] = df[col].fillna("No package")
    # SeniorCitizen is 0/1 in the source but semantically categorical.
    if "SeniorCitizen" in df.columns:
        df["SeniorCitizen"] = df["SeniorCitizen"].astype("object")
    return df
