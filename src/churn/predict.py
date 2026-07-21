"""Batch scoring on a merged customer CSV."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from .config import settings
from .data import clean
from .features import prepare_for_prediction


def batch_predict(
    input_csv: Path,
    output_csv: Path,
    model_path: Path | None = None,
) -> int:
    """Score churn probability for each row in `input_csv`; write to `output_csv`.

    The input must be a *merged* CSV in the same shape as the training data
    (contract + personal + internet + phone joined on customerID). Returns
    the number of rows scored.
    """
    d = Path(model_path) if model_path else settings.models_dir
    model = joblib.load(d / "best_model.joblib")

    df = pd.read_csv(input_csv, index_col=settings.id_column)
    df = clean(df)
    X = prepare_for_prediction(df)
    proba = model.predict_proba(X)[:, 1]

    out = pd.DataFrame({settings.id_column: X.index, "churn_probability": proba})
    out.to_csv(output_csv, index=False)
    return len(out)
