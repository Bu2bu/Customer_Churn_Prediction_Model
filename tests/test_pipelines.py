import numpy as np

from churn.data import clean, load_raw, merge
from churn.features import prepare_for_training
from churn.pipelines import linear_pipeline, tree_pipeline


def test_linear_pipeline_fits_and_produces_proba(synthetic_data_dir):
    df = clean(merge(load_raw(synthetic_data_dir)))
    X, y = prepare_for_training(df)
    pipe = linear_pipeline()
    pipe.fit(X, y)
    proba = pipe.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.all((proba >= 0) & (proba <= 1))


def test_tree_pipeline_fits_and_produces_proba(synthetic_data_dir):
    df = clean(merge(load_raw(synthetic_data_dir)))
    X, y = prepare_for_training(df)
    pipe = tree_pipeline()
    pipe.fit(X, y)
    proba = pipe.predict_proba(X)
    assert proba.shape == (len(X), 2)
