"""Convert the single-file Kaggle IBM Telco CSV into the 4-file layout this
pipeline expects (contract / personal / internet / phone).

The Kaggle file has `tenure` (months) and `Churn` (Yes/No); the pipeline
expects `BeginDate` / `EndDate` and derives `status` from EndDate. We
therefore synthesize dates from tenure:

    cutoff        = 2020-02-01 (matches the "data cutoff" in features.py)
    BeginDate     = cutoff - tenure * 30 days
    EndDate       = "No" if Churn == "No" else cutoff
                    (churn is assumed to have happened at end of tenure)

`days_difference` computed downstream ≈ tenure * 30 for both classes; the
churn signal lives in `status` (derived from EndDate).

Only customers with `InternetService != "No"` end up in internet_new.csv;
only `PhoneService == "Yes"` end up in phone_new.csv — matching the raw-
data assumption baked into `data.py` (missing service rows are filled with
the "No package" sentinel during merge).

Usage:
    python scripts/kaggle_to_split.py \\
        --input /tmp/telco.csv --out-dir data/raw
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

CUTOFF = pd.Timestamp("2020-02-01")


def split(input_csv: Path, out_dir: Path) -> dict[str, int]:
    df = pd.read_csv(input_csv)

    tenure_days = df["tenure"].astype(int) * 30
    begin = CUTOFF - pd.to_timedelta(tenure_days, unit="D")
    end = df["Churn"].map({"No": "No", "Yes": CUTOFF.strftime("%Y-%m-%d")})

    out_dir.mkdir(parents=True, exist_ok=True)

    contract = pd.DataFrame(
        {
            "customerID": df["customerID"],
            "BeginDate": begin.dt.strftime("%Y-%m-%d"),
            "EndDate": end,
            "Type": df["Contract"],
            "PaperlessBilling": df["PaperlessBilling"],
            "PaymentMethod": df["PaymentMethod"],
            "MonthlyCharges": df["MonthlyCharges"],
            "TotalCharges": df["TotalCharges"],
        }
    )
    contract.to_csv(out_dir / "contract_new.csv", index=False)

    personal = df[["customerID", "gender", "SeniorCitizen", "Partner", "Dependents"]].copy()
    personal.to_csv(out_dir / "personal_new.csv", index=False)

    has_internet = df["InternetService"] != "No"
    internet = df.loc[
        has_internet,
        [
            "customerID",
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        ],
    ].copy()
    internet.to_csv(out_dir / "internet_new.csv", index=False)

    has_phone = df["PhoneService"] == "Yes"
    phone = df.loc[has_phone, ["customerID", "MultipleLines"]].copy()
    phone.to_csv(out_dir / "phone_new.csv", index=False)

    return {
        "contract": len(contract),
        "personal": len(personal),
        "internet": len(internet),
        "phone": len(phone),
        "churn_rate": float((df["Churn"] == "Yes").mean()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input", type=Path, required=True, help="Single-file Kaggle CSV.")
    p.add_argument("--out-dir", type=Path, required=True, help="Where to write the 4 CSVs.")
    args = p.parse_args()

    stats = split(args.input, args.out_dir)
    print(f"wrote to {args.out_dir}: {stats}")
