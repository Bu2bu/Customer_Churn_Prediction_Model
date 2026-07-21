from churn.data import clean, load_raw, merge
from churn.evaluate import evaluate
from churn.predict import batch_predict
from churn.train import train


def test_train_evaluate_predict_roundtrip(synthetic_data_dir, tmp_path):
    out = tmp_path / "models"

    # Small n_iter keeps the smoke test fast.
    metadata = train(data_dir=synthetic_data_dir, output_dir=out, n_iter=3)

    assert metadata["family"] in {"linear", "tree"}
    assert 0.0 <= metadata["cv_roc_auc"] <= 1.0
    assert (out / "best_model.joblib").exists()
    assert (out / "holdout.joblib").exists()
    assert (out / "metadata.json").exists()

    metrics = evaluate(model_path=out)
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert len(metrics["confusion_matrix"]) == 2
    assert len(metrics["confusion_matrix"][0]) == 2

    # Batch predict on a merged CSV of the same customers.
    dfs = load_raw(synthetic_data_dir)
    merged = clean(merge(dfs))
    merged_csv = tmp_path / "merged.csv"
    merged.reset_index().to_csv(merged_csv, index=False)
    out_csv = tmp_path / "predictions.csv"
    n = batch_predict(merged_csv, out_csv, model_path=out)
    assert n == len(merged)
    assert out_csv.exists()
