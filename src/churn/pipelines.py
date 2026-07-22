"""sklearn Pipeline definitions and hyperparameter search spaces.

Two model families are tried:
- linear: KNN / SVC / LogisticRegression on OHE + scalable numeric features
- tree:   DecisionTree / RandomForest / CatBoost on ordinal-encoded features

`run_search` fits a RandomizedSearchCV on either family; `train.py` picks the
best across families by cross-validated ROC-AUC.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import CATEGORICAL_OHE, NUMERICAL, settings


def _ohe_leg() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(missing_values=np.nan, strategy="most_frequent")),
            ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
        ]
    )


def _ordinal_leg() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(missing_values=np.nan, strategy="most_frequent")),
            ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]
    )


def linear_preprocessor() -> ColumnTransformer:
    """OHE for categoricals, scalable numeric transformer (default MinMax)."""
    return ColumnTransformer(
        [("ohe", _ohe_leg(), CATEGORICAL_OHE), ("num", MinMaxScaler(), NUMERICAL)],
        remainder="passthrough",
    )


def tree_preprocessor() -> ColumnTransformer:
    """Ordinal-encode categoricals; leave numeric untouched (trees handle scale)."""
    return ColumnTransformer(
        [("ord", _ordinal_leg(), CATEGORICAL_OHE)],
        remainder="passthrough",
    )


def linear_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", linear_preprocessor()),
            ("model", LogisticRegression(random_state=settings.random_state, max_iter=1000)),
        ]
    )


def tree_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", tree_preprocessor()),
            ("model", DecisionTreeClassifier(random_state=settings.random_state)),
        ]
    )


def linear_search_space() -> list[dict[str, Any]]:
    return [
        {
            "model": [KNeighborsClassifier()],
            "model__n_neighbors": list(range(3, 20)),
            "preprocessor__num": [StandardScaler(), MinMaxScaler(), RobustScaler()],
        },
        {
            "model": [SVC(random_state=settings.random_state, probability=True)],
            "model__C": [0.5, 1, 2, 5, 10],
            "model__kernel": ["rbf", "linear"],
            "model__class_weight": [None, "balanced"],
            "preprocessor__num": [StandardScaler(), MinMaxScaler(), RobustScaler()],
        },
        {
            "model": [LogisticRegression(random_state=settings.random_state, max_iter=1000)],
            "model__C": [0.1, 0.5, 1, 2, 5, 10],
            "model__class_weight": [None, "balanced"],
            "preprocessor__num": [StandardScaler(), MinMaxScaler(), RobustScaler(), "passthrough"],
        },
    ]


def tree_search_space() -> list[dict[str, Any]]:
    return [
        {
            "model": [DecisionTreeClassifier(random_state=settings.random_state)],
            "model__max_depth": list(range(3, 15)),
            "model__min_samples_leaf": [1, 3, 5, 10],
            "model__class_weight": [None, "balanced"],
        },
        {
            "model": [RandomForestClassifier(random_state=settings.random_state, n_jobs=-1)],
            "model__n_estimators": [100, 200, 300],
            # 'auto' was removed in sklearn 1.3+; only valid options here.
            "model__max_features": ["sqrt", "log2", None],
            "model__max_depth": [None, 10, 20],
            "model__class_weight": [None, "balanced"],
        },
        {
            "model": [CatBoostClassifier(random_state=settings.random_state, verbose=0)],
            "model__iterations": [200, 500, 1000],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__depth": [4, 6, 8],
            # CatBoost's equivalent of sklearn's class_weight='balanced'.
            "model__auto_class_weights": [None, "Balanced"],
        },
    ]


def run_search(
    pipe: Pipeline,
    space: list[dict[str, Any]],
    X,
    y,
    n_iter: int | None = None,
) -> RandomizedSearchCV:
    """Fit a RandomizedSearchCV over `space` and return the fitted search."""
    search = RandomizedSearchCV(
        pipe,
        space,
        n_iter=n_iter or settings.n_iter_search,
        scoring="roc_auc",
        cv=settings.cv_folds,
        random_state=settings.random_state,
        n_jobs=-1,
    )
    search.fit(X, y)
    return search
