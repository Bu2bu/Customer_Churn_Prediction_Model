from churn.data import clean, load_raw, merge


def test_load_raw_returns_four_dataframes(synthetic_data_dir):
    dfs = load_raw(synthetic_data_dir)
    assert set(dfs.keys()) == {"contract", "personal", "internet", "phone"}
    assert len(dfs["contract"]) == 300


def test_merge_preserves_contract_row_count(synthetic_data_dir):
    dfs = load_raw(synthetic_data_dir)
    merged = merge(dfs)
    assert len(merged) == len(dfs["contract"])


def test_clean_fills_no_package_sentinel(synthetic_data_dir):
    dfs = load_raw(synthetic_data_dir)
    df = clean(merge(dfs))
    assert (df["InternetService"] == "No package").sum() > 0
    assert df["TotalCharges"].dtype.kind in "if"
    assert df["TotalCharges"].isna().sum() == 0
