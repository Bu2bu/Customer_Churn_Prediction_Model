"""Command-line interface: ``churn train | evaluate | predict | synth``."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from .config import settings
from .evaluate import evaluate as evaluate_
from .predict import batch_predict
from .synthetic import generate as generate_
from .train import train as train_

app = typer.Typer(help="Telecom customer churn — train, evaluate, predict.", add_completion=False)


@app.command()
def train(
    data_dir: Path = typer.Option(settings.raw_data_dir, help="Directory with the 4 raw CSVs."),
    output_dir: Path = typer.Option(
        settings.models_dir, help="Where to write the model + metadata."
    ),
    n_iter: int = typer.Option(
        settings.n_iter_search, help="RandomizedSearchCV iterations per family."
    ),
) -> None:
    """Train both model families, pick the best by CV ROC-AUC, persist."""
    metadata = train_(data_dir=data_dir, output_dir=output_dir, n_iter=n_iter)
    typer.echo(json.dumps(metadata, indent=2))


@app.command()
def evaluate(
    model_path: Path = typer.Option(
        settings.models_dir, help="Directory containing best_model.joblib."
    ),
    threshold: float = typer.Option(0.5, help="Decision threshold for confusion matrix."),
) -> None:
    """Score the saved model on the persisted holdout split."""
    metrics = evaluate_(model_path=model_path, threshold=threshold)
    typer.echo(json.dumps(metrics, indent=2))


@app.command()
def predict(
    input_csv: Path = typer.Argument(..., help="Merged customer CSV."),
    output_csv: Path = typer.Argument(..., help="Output CSV: customerID + churn_probability."),
    model_path: Path = typer.Option(settings.models_dir, help="Model directory."),
) -> None:
    """Batch-score a merged customer CSV."""
    n = batch_predict(input_csv, output_csv, model_path=model_path)
    typer.echo(f"wrote {n} predictions to {output_csv}")


@app.command()
def synth(
    out_dir: Path = typer.Argument(..., help="Directory to write synthetic CSVs into."),
    n_rows: int = typer.Option(500, help="Number of synthetic customers."),
    seed: int = typer.Option(42),
) -> None:
    """Generate synthetic CSVs matching the real schema, for local smoke runs."""
    generate_(out_dir, n_rows=n_rows, seed=seed)
    typer.echo(f"wrote {n_rows} rows to {out_dir}")


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", help="Bind host."),
    port: int = typer.Option(8000, help="Bind port."),
    reload: bool = typer.Option(False, help="Reload on code changes (dev only)."),
) -> None:
    """Start the FastAPI service (uvicorn under the hood)."""
    import uvicorn

    uvicorn.run("churn.serve:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()
