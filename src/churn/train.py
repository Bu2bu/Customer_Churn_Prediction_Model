"""Train both model families and persist the best."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
from sklearn.model_selection import train_test_split

from .config import settings
from .data import clean, load_raw, merge
from .features import prepare_for_training
from .pipelines import (
    linear_pipeline,
    linear_search_space,
    run_search,
    tree_pipeline,
    tree_search_space,
)


def train(
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    n_iter: int | None = None,
) -> dict:
    """End-to-end training: load → clean → features → split → CV search → persist.

    Returns a metadata dict (also written to ``metadata.json`` in output_dir).
    """
    out = Path(output_dir) if output_dir else settings.models_dir
    out.mkdir(parents=True, exist_ok=True)

    dfs = load_raw(data_dir)
    df = clean(merge(dfs))
    X, y = prepare_for_training(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=settings.test_size,
        random_state=settings.random_state,
        stratify=y,
    )

    linear = run_search(linear_pipeline(), linear_search_space(), X_train, y_train, n_iter=n_iter)
    tree = run_search(tree_pipeline(), tree_search_space(), X_train, y_train, n_iter=n_iter)

    if linear.best_score_ >= tree.best_score_:
        best, family = linear, "linear"
    else:
        best, family = tree, "tree"

    joblib.dump(best.best_estimator_, out / "best_model.joblib")
    joblib.dump({"X_test": X_test, "y_test": y_test}, out / "holdout.joblib")

    metadata = {
        "family": family,
        "cv_roc_auc": float(best.best_score_),
        "linear_cv_roc_auc": float(linear.best_score_),
        "tree_cv_roc_auc": float(tree.best_score_),
        "best_params": {k: str(v) for k, v in best.best_params_.items()},
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "positive_rate_train": float(y_train.mean()),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return metadata
