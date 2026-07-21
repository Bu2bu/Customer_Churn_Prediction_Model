"""Central settings + column groups used across the pipeline."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    project_root: Path = _PROJECT_ROOT

    raw_data_dir: Path = _PROJECT_ROOT / "data" / "raw"
    processed_dir: Path = _PROJECT_ROOT / "data" / "processed"
    models_dir: Path = _PROJECT_ROOT / "data" / "models"

    contract_file: str = "contract_new.csv"
    personal_file: str = "personal_new.csv"
    internet_file: str = "internet_new.csv"
    phone_file: str = "phone_new.csv"

    random_state: int = 160924
    test_size: float = 0.25
    cv_folds: int = 5
    n_iter_search: int = 20

    target_column: str = "status"
    id_column: str = "customerID"

    model_config = SettingsConfigDict(env_file=".env", env_prefix="CHURN_", extra="ignore")


settings = Settings()

# Feature column groups (structural, not env-configurable).
CATEGORICAL_OHE: list[str] = [
    "Type",
    "PaperlessBilling",
    "PaymentMethod",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "MultipleLines",
]
NUMERICAL: list[str] = [
    "MonthlyCharges",
    "TotalCharges",
    "days_difference",
    "internet_count",
]
INTERNET_SERVICES: list[str] = [
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]
PHONE_SERVICES: list[str] = ["MultipleLines"]
NO_PACKAGE_FILL: list[str] = INTERNET_SERVICES + PHONE_SERVICES
