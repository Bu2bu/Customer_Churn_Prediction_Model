"""Evaluate a persisted model against the persisted holdout split."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score

from .config import settings


def evaluate(model_path: Path | None = None, threshold: float = 0.5) -> dict:
    """Load the saved model + holdout split, return metrics as a dict.

    Confusion matrix rows are true labels, columns are predictions at `threshold`:
    ``[[TN, FP], [FN, TP]]``.
    """
    d = Path(model_path) if model_path else settings.models_dir
    model = joblib.load(d / "best_model.joblib")
    hold = joblib.load(d / "holdout.joblib")
    X_test, y_test = hold["X_test"], hold["y_test"]

    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= threshold).astype(int)

    return {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
        "n": int(len(y_test)),
        "positive_rate": float(np.mean(y_test)),
        "threshold": threshold,
    }
