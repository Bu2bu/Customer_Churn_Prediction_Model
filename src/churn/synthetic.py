"""Generate synthetic CSVs with the real schema, for tests and local smoke runs.

Real IBM Telco Customer Churn is 7043 rows; this generator produces a
smaller, deterministic slice with the same columns and value distributions
so the pipeline can be exercised without downloading the real dataset.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate(out_dir: Path, n_rows: int = 500, seed: int = 42) -> None:
    """Write contract_new.csv, personal_new.csv, internet_new.csv, phone_new.csv."""
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ids = [f"C{i:05d}" for i in range(n_rows)]
    begin = pd.to_datetime("2018-01-01") + pd.to_timedelta(rng.integers(0, 730, n_rows), unit="D")
    # ~85 % active, ~15 % churned with an EndDate after BeginDate.
    is_active = rng.random(n_rows) > 0.15
    churn_lifespan = rng.integers(30, 700, n_rows)
    end = np.where(
        is_active,
        "No",
        (begin + pd.to_timedelta(churn_lifespan, unit="D")).astype(str),
    )
    monthly = rng.uniform(18.0, 120.0, n_rows).round(2)
    duration_days = np.where(
        is_active,
        (pd.Timestamp("2020-02-01") - begin).days,
        churn_lifespan,
    )
    total = (monthly * duration_days / 30).round(2).astype(object)
    # Simulate blank TotalCharges for a few day-0 contracts (real quirk).
    for i in rng.choice(n_rows, size=max(1, n_rows // 100), replace=False):
        total[i] = " "

    contract = pd.DataFrame(
        {
            "customerID": ids,
            "BeginDate": begin,
            "EndDate": end,
            "Type": rng.choice(["Month-to-month", "One year", "Two year"], n_rows),
            "PaperlessBilling": rng.choice(["Yes", "No"], n_rows),
            "PaymentMethod": rng.choice(
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
                n_rows,
            ),
            "MonthlyCharges": monthly,
            "TotalCharges": total,
        }
    )
    contract.to_csv(out_dir / "contract_new.csv", index=False)

    personal = pd.DataFrame(
        {
            "customerID": ids,
            "gender": rng.choice(["Male", "Female"], n_rows),
            "SeniorCitizen": rng.integers(0, 2, n_rows),
            "Partner": rng.choice(["Yes", "No"], n_rows),
            "Dependents": rng.choice(["Yes", "No"], n_rows),
        }
    )
    personal.to_csv(out_dir / "personal_new.csv", index=False)

    # 78 % have internet, 22 % don't (matches the EDA in the original notebook).
    has_internet = rng.random(n_rows) < 0.78
    inet_ids = [ids[i] for i in range(n_rows) if has_internet[i]]
    n_inet = len(inet_ids)
    internet = pd.DataFrame(
        {
            "customerID": inet_ids,
            "InternetService": rng.choice(["DSL", "Fiber optic"], n_inet),
            "OnlineSecurity": rng.choice(["Yes", "No"], n_inet),
            "OnlineBackup": rng.choice(["Yes", "No"], n_inet),
            "DeviceProtection": rng.choice(["Yes", "No"], n_inet),
            "TechSupport": rng.choice(["Yes", "No"], n_inet),
            "StreamingTV": rng.choice(["Yes", "No"], n_inet),
            "StreamingMovies": rng.choice(["Yes", "No"], n_inet),
        }
    )
    internet.to_csv(out_dir / "internet_new.csv", index=False)

    has_phone = rng.random(n_rows) < 0.90
    phone_ids = [ids[i] for i in range(n_rows) if has_phone[i]]
    phone = pd.DataFrame(
        {
            "customerID": phone_ids,
            "MultipleLines": rng.choice(["Yes", "No"], len(phone_ids)),
        }
    )
    phone.to_csv(out_dir / "phone_new.csv", index=False)


if __name__ == "__main__":  # pragma: no cover
    import argparse

    p = argparse.ArgumentParser(description="Generate synthetic churn CSVs.")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    generate(args.out, n_rows=args.n, seed=args.seed)
    print(f"wrote {args.n} rows to {args.out}")
