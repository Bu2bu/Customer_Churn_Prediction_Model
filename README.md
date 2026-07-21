# Customer Churn Prediction — Telecom

Binary churn classifier for a telecom operator. Predicts, for each subscriber,
the probability that they will terminate the contract. Trained on the
IBM Telco Customer Churn dataset (7 043 rows split across four CSVs:
contract / personal / internet / phone).

## Pipeline

```
raw CSVs           ──▶ src/churn/data.py       load + merge + clean
                       src/churn/features.py   churn label, contract duration,
                                               internet_count, dedup services
                       src/churn/pipelines.py  linear family (KNN / SVC / LogReg)
                                               tree family   (DT / RF / CatBoost)
                                               ColumnTransformer + RandomizedSearchCV
                       src/churn/train.py      CV both families, pick best by ROC-AUC,
                                               persist model + holdout + metadata
                       src/churn/evaluate.py   metrics on the persisted holdout
                       src/churn/predict.py    batch scoring on a merged CSV
                       src/churn/cli.py        Typer entry point: `churn <command>`
                       src/churn/synthetic.py  schema-matching synthetic data
                                               (for tests + local smoke runs)
```

## Setup

```bash
python3.11 -m venv venv_churn
source venv_churn/bin/activate
pip install -e ".[dev]"
```

## Quickstart on synthetic data (no download needed)

```bash
# 1. Generate 500 synthetic customers with the real schema
churn synth data/raw --n-rows 500

# 2. Train both model families with a small search budget
churn train --n-iter 5

# 3. Evaluate on the persisted holdout
churn evaluate

# 4. Batch predict
churn predict data/raw/contract_new.csv /tmp/preds.csv  # (or any merged CSV)
```

Synthetic data has no real signal — ROC-AUC lands around 0.55–0.60. Substitute
the real IBM Telco CSVs to get the ~0.85–0.90 range this pipeline is designed
for (see next section).

## Real data

The four CSVs the notebook was written against come from the
[IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
(publicly available). Drop `contract_new.csv`, `personal_new.csv`,
`internet_new.csv`, `phone_new.csv` into `data/raw/` and re-run `churn train`
— no code changes needed.

If you only have the single-file Kaggle version, split it by column groups
into the four files described in `src/churn/config.py`.

## Testing

```bash
pytest
```

11 tests over four modules run in ~2 s on synthetic fixtures:

| Layer     | What is verified                                              |
| ---       | ---                                                           |
| data      | Load returns 4 DataFrames; merge preserves rows; clean fills  |
|           | `No package` sentinel and numeric-casts `TotalCharges`.       |
| features  | Target is binary with plausible rate; date columns and raw    |
|           | service columns are dropped; `days_difference ≥ 0`;           |
|           | `internet_count ∈ [0, 7]`; train/predict feature columns match|
| pipelines | Both linear and tree pipelines fit and produce valid          |
|           | probabilities in `[0, 1]`.                                    |
| train     | End-to-end train → evaluate → predict round-trips; model,     |
|           | holdout, and metadata are persisted correctly.                |

## Code quality

- `ruff check src tests` — clean
- `black --check src tests` — clean
- `mypy` config in `pyproject.toml` (informational, not enforced)

Config lives in [`pyproject.toml`](pyproject.toml) — no separate
`.ruff.toml` / `setup.cfg`.

## Layout

```
Customer_Churn_Prediction_Model/
├── pyproject.toml             deps, packaging, ruff/black/pytest config
├── src/churn/                 the package
│   ├── config.py              settings (env-driven via CHURN_* vars)
│   ├── data.py                load + merge + clean
│   ├── features.py            feature engineering (train + predict variants)
│   ├── pipelines.py           sklearn Pipelines + search spaces
│   ├── train.py               CV over both families, persist best
│   ├── evaluate.py            metrics on holdout
│   ├── predict.py             batch scoring
│   ├── cli.py                 Typer entry point
│   └── synthetic.py           schema-matching synthetic data
├── tests/                     11 tests on synthetic fixtures
├── data/                      raw CSVs, processed artefacts, models (gitignored)
└── notebooks/
    └── original_exploration.ipynb   the original single-notebook version
```

## Notable design decisions

- **`src/` layout with `pip install -e .`** — package `churn` is importable from
  tests, CLI, and future service code without `sys.path` hacks.
- **Feature engineering split into `prepare_for_training` and
  `prepare_for_prediction`.** Training builds the target from `EndDate`;
  prediction skips that. Both share `_build_features` so the feature space
  is guaranteed identical.
- **Two pipeline families with separate preprocessors.** Trees use ordinal
  encoding (no dummy explosion), linear models use one-hot + scalable numeric.
  A single top-level `RandomizedSearchCV` per family + a final "best across
  families" selection keeps the search tractable and interpretable.
- **Deterministic synthetic data generator.** The pipeline (and CI) run to
  completion without needing to distribute the real dataset — but the schema
  is identical, so `churn train` on real data is a drop-in.

## Roadmap

- **HTTP serving.** A FastAPI `/predict` endpoint (Pydantic-validated input,
  returns probability + class), plus a Docker image for deployment.
- **CI.** GitHub Actions workflow running ruff + black + pytest on every push.
- **Pre-commit hooks.** ruff + black configured in `.pre-commit-config.yaml`.
- **Diagnose the original "metric was quite small" complaint.** Confirmed
  suspects: stratified CV is now enabled (was not in the notebook);
  `class_weight='balanced'` and calibrated thresholds are worth trying;
  `predict(y_test)` bug in the notebook's Dummy baseline is fixed here by
  using `predict_proba`.
- **Experiment tracking (MLflow or W&B).** Currently `train` writes a single
  `metadata.json` alongside the model — enough for a portfolio, thin for
  production comparisons.
