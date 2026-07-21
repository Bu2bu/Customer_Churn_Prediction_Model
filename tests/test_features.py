from churn.data import clean, load_raw, merge
from churn.features import prepare_for_prediction, prepare_for_training


def test_prepare_yields_binary_target(synthetic_data_dir):
    df = clean(merge(load_raw(synthetic_data_dir)))
    _, y = prepare_for_training(df)
    assert set(y.unique()) <= {0, 1}
    assert 0.05 <= y.mean() <= 0.35


def test_prepare_drops_dates_and_service_columns(synthetic_data_dir):
    df = clean(merge(load_raw(synthetic_data_dir)))
    X, _ = prepare_for_training(df)
    for col in ("BeginDate", "EndDate", "InternetService", "StreamingTV"):
        assert col not in X.columns
    assert "internet_count" in X.columns
    assert "days_difference" in X.columns


def test_days_difference_non_negative(synthetic_data_dir):
    df = clean(merge(load_raw(synthetic_data_dir)))
    X, _ = prepare_for_training(df)
    assert (X["days_difference"] >= 0).all()


def test_internet_count_range(synthetic_data_dir):
    df = clean(merge(load_raw(synthetic_data_dir)))
    X, _ = prepare_for_training(df)
    assert X["internet_count"].between(0, 7).all()


def test_prepare_for_prediction_has_same_feature_columns(synthetic_data_dir):
    df = clean(merge(load_raw(synthetic_data_dir)))
    X_train, _ = prepare_for_training(df)
    X_pred = prepare_for_prediction(df)
    assert set(X_pred.columns) == set(X_train.columns)
