# Customer Churn Prediction — Telecom

[![CI](https://github.com/Bu2bu/Customer_Churn_Prediction_Model/actions/workflows/ci.yml/badge.svg)](https://github.com/Bu2bu/Customer_Churn_Prediction_Model/actions/workflows/ci.yml)

Binary churn classifier for a telecom operator. Predicts, for each subscriber,
the probability that they will terminate the contract. Ships as a Typer CLI,
a FastAPI service, and a Docker image.

> **Scope of this repo.** An engineering reference implementation of a churn
> pipeline: how to structure the code, wire the API, containerize it, test
> it, and CI it. Trained and evaluated on the **public IBM Telco Customer
> Churn dataset** (7 043 rows), where the current model reaches
> **CV ROC-AUC = 0.849, holdout ROC-AUC = 0.827** — see [Results](#results).
> Domain-specific numbers on private commercial datasets are separate work
> and are not represented by the metrics in this README.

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

The pipeline was trained and evaluated against the
[IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
(publicly available, 7 043 rows). Kaggle distributes it as a single CSV;
this repo expects the four-file layout described in `src/churn/config.py`
(contract / personal / internet / phone). To reproduce end-to-end:

```bash
# 1. Download the single-file Kaggle CSV somewhere (e.g. /tmp/telco.csv).
# 2. Split it into the 4 files this pipeline expects:
python scripts/kaggle_to_split.py --input /tmp/telco.csv --out-dir data/raw

# 3. Train.
churn train
```

The split script synthesizes `BeginDate` / `EndDate` from Kaggle's `tenure`
column (see the script docstring for how). Everything else is a
1-to-1 column mapping.

## Results

Trained with `churn train --n-iter 15` on IBM Telco (5 282 train / 1 761
holdout, stratified; 26.5 % positive class), evaluated at threshold 0.5:

| Metric                                  | Score           |
| ---                                     | ---             |
| CV ROC-AUC (best across both families)  | **0.849**       |
| Holdout ROC-AUC                         | **0.827**       |
| Precision (churn class)                 | 0.60            |
| Recall (churn class)                    | 0.51            |
| Accuracy                                | 0.78            |

Winning model: `LogisticRegression(C=10, class_weight=None)` on
one-hot-encoded categoricals + `RobustScaler` numeric features. Tree
family (CatBoost / RandomForest / DecisionTree with `class_weight='balanced'`
also in the search) peaked at CV ROC-AUC = 0.841 — close, but linear won.
For IBM Telco this is a well-known outcome; the features are clean and the
signal is largely linear.

Confusion matrix at threshold 0.5 (rows = true, columns = predicted):

|                  | pred: not churn | pred: churn |
| ---              | ---             | ---         |
| **true: not churn** | 1 136           | 158         |
| **true: churn**     | 227             | 240         |

Full run metadata (best params, per-family CV scores, split sizes) is
persisted at `data/models/metadata.json` after every train run.

## Serving

Start the FastAPI service (loads the persisted model lazily on first request):

```bash
churn serve                  # localhost:8000
# or, without CLI:
uvicorn churn.serve:app --reload
```

Score a single customer:

```bash
curl -X POST http://localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{
    "customerID": "TEST0001",
    "BeginDate": "2019-01-15",
    "EndDate": "No",
    "Type": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 65.0,
    "TotalCharges": 780.0,
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "MultipleLines": "No"
  }'
```

Response:

```json
{
  "customerID": "TEST0001",
  "churn_probability": 0.42,
  "predicted_class": 0,
  "threshold": 0.5
}
```

`GET /health` returns `{"status": "ok"}`. Interactive OpenAPI docs at
`http://localhost:8000/docs`. Pass `?threshold=0.3` to `/predict` to shift
the decision cutoff without retraining.

## Docker

```bash
# 1. Train locally so a model exists to mount into the container.
churn synth data/raw --n-rows 500 && churn train

# 2. Build the image (no data, no model inside — service-only).
docker build -t churn-api .

# 3. Run it, mounting the trained model at /models.
docker run --rm -p 8000:8000 -v "$(pwd)/data/models:/models" churn-api
```

The image is multi-stage and slim — service only, no training deps footprint
beyond what sklearn / catboost require. Model is expected at
`$CHURN_MODELS_DIR/best_model.joblib` (defaults to `/models` inside the
container).

## Testing

```bash
pytest
```

16 tests over five modules run in ~3 s on synthetic fixtures — no external
data or network required:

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
| serve     | `/health` returns 200 ok; `/predict` returns a probability in |
|           | `[0, 1]`; malformed payload → 422; missing model → 503;       |
|           | custom threshold flips the predicted class in expected ways.  |

## Code quality

- `ruff check src tests` — clean
- `black --check src tests` — clean
- `mypy` config in `pyproject.toml` (informational, not enforced)
- Pre-commit hooks in [`.pre-commit-config.yaml`](.pre-commit-config.yaml):
  `pre-commit install` once, then every commit runs ruff + black + basic hygiene.
- GitHub Actions CI runs the same three gates on every push/PR to `main`
  (see [`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

Config lives in [`pyproject.toml`](pyproject.toml) — no separate
`.ruff.toml` / `setup.cfg`.

## Layout

```
Customer_Churn_Prediction_Model/
├── pyproject.toml             deps, packaging, ruff/black/pytest config
├── LICENSE                    MIT
├── Dockerfile                 multi-stage build, service-only runtime
├── .dockerignore
├── .pre-commit-config.yaml    ruff + black + basic hygiene hooks
├── .github/workflows/ci.yml   lint + format + tests on every push
├── src/churn/                 the package
│   ├── config.py              settings (env-driven via CHURN_* vars)
│   ├── schemas.py             Pydantic request/response models
│   ├── data.py                load + merge + clean
│   ├── features.py            feature engineering (train + predict variants)
│   ├── pipelines.py           sklearn Pipelines + search spaces
│   ├── train.py               CV over both families, persist best
│   ├── evaluate.py            metrics on holdout
│   ├── predict.py             batch scoring
│   ├── serve.py               FastAPI service (/predict, /health)
│   ├── cli.py                 Typer entry point (train/eval/predict/synth/serve)
│   └── synthetic.py           schema-matching synthetic data
├── scripts/
│   └── kaggle_to_split.py     single-file Kaggle CSV → 4-file layout
├── tests/                     16 tests on synthetic fixtures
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

- **Threshold tuning against a business cost matrix.** Current numbers use
  threshold 0.5; a retention team cares about the recall of the churn class
  and the cost of intervention. `evaluate --threshold X` already supports
  ad-hoc exploration; automating the optimal threshold given a cost matrix
  is a small next step.
- **Model calibration.** `CalibratedClassifierCV` on the winning model
  would make the probabilities themselves interpretable, not just their
  ordering.
- **Experiment tracking (MLflow or W&B).** `train` writes a single
  `metadata.json` next to the model — enough for a portfolio, thin for
  cross-run comparisons.
- **Batch API endpoint.** `/predict` scores one customer per call;
  `/predict/batch` would take a list and return a list — what a live
  business system will actually want.
- **Migrate SVC probability estimation.** sklearn 1.11 removes
  `SVC(probability=True)`; move to
  `CalibratedClassifierCV(SVC(), ensemble=False)` when bumping the
  sklearn floor.
