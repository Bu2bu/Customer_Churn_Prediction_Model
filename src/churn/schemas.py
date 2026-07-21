"""Pydantic request/response schemas for the HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CustomerFeatures(BaseModel):
    """Raw customer row in the same shape as the merged CSV."""

    model_config = ConfigDict(str_strip_whitespace=True)

    customerID: str = Field(..., description="Stable customer identifier — echoed in the response.")
    BeginDate: str = Field(..., description='Contract start (ISO date, e.g. "2019-06-01").')
    EndDate: str = Field(default="No", description='Contract end date or "No" if still active.')
    Type: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: str = Field(
        ...,
        description=(
            "One of: Electronic check, Mailed check, Bank transfer (automatic), "
            "Credit card (automatic)."
        ),
    )
    MonthlyCharges: float
    # Source data ships blank strings for day-0 contracts; accept float or empty string.
    TotalCharges: float | str = 0.0

    gender: Literal["Male", "Female"]
    SeniorCitizen: int = Field(..., ge=0, le=1)
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]

    # Service columns default to "No package" — the sentinel for customers not
    # subscribed to that service. Any Yes/No value is accepted.
    InternetService: str = "No package"
    OnlineSecurity: str = "No package"
    OnlineBackup: str = "No package"
    DeviceProtection: str = "No package"
    TechSupport: str = "No package"
    StreamingTV: str = "No package"
    StreamingMovies: str = "No package"
    MultipleLines: str = "No package"


class PredictionResponse(BaseModel):
    customerID: str
    churn_probability: float = Field(..., ge=0.0, le=1.0)
    predicted_class: int = Field(..., ge=0, le=1)
    threshold: float
