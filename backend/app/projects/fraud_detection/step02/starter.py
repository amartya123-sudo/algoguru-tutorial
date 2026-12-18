import csv
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split


def resolve_data_dir() -> Path:
    for candidate in (
        Path("app/project_data/fraud_detection"),
        Path("tutorials/fraud_detection/data"),
        Path("data"),
    ):
        if (candidate / "transactions.csv").exists():
            return candidate
    if "__file__" in globals():
        here = Path(__file__).resolve()
        for parent in (
            here.parent.parent / "data",
            here.parents[3] / "project_data" / "fraud_detection",
        ):
            if (parent / "transactions.csv").exists():
                return parent
    return Path("/app/app/project_data/fraud_detection")


DATA_DIR = resolve_data_dir()

NUMERIC_FEATURES = [
    "amount",
    "hour_of_day",
    "tx_count_24h",
    "distance_from_home_km",
    "account_age_days",
]
CATEGORICAL_FEATURES = ["merchant_category", "channel"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
LEAKAGE_COLUMNS = ["transaction_id", "chargeback_status"]
TARGET_COLUMN = "is_fraud"


def load_transactions(csv_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load transactions.csv into typed row dictionaries."""
    target = Path(csv_path) if csv_path is not None else DATA_DIR / "transactions.csv"
    rows: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "transaction_id": row["transaction_id"],
                    "amount": float(row["amount"]),
                    "hour_of_day": int(row["hour_of_day"]),
                    "tx_count_24h": int(row["tx_count_24h"]),
                    "distance_from_home_km": float(row["distance_from_home_km"]),
                    "account_age_days": int(row["account_age_days"]),
                    "merchant_category": row["merchant_category"],
                    "channel": row["channel"],
                    "chargeback_status": row["chargeback_status"],
                    "is_fraud": int(row["is_fraud"]),
                }
            )
    return rows


def split_transactions(
    rows: list[dict[str, Any]],
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict[str, Any]:
    """Drop ID/leakage columns and create a stratified train/test split."""
    # TODO: Validate rows is non-empty and 0 < test_size < 1.
    # Extract X using ONLY FEATURE_COLUMNS (dropping transaction_id, chargeback_status, is_fraud),
    # convert X to a 2D numpy array (dtype=object) and y to int array,
    # run train_test_split(..., stratify=y, random_state=random_state), and return:
    # {
    #   "X_train": X_train, "X_test": X_test,
    #   "y_train": y_train, "y_test": y_test,
    #   "feature_names": list(FEATURE_COLUMNS),
    #   "dropped_columns": list(LEAKAGE_COLUMNS),
    # }
    raise NotImplementedError("Implement split_transactions")


if __name__ == "__main__":
    rows = load_transactions()
    splits = split_transactions(rows)
    print("Train shape:", splits["X_train"].shape, "Test fraud rate:", float(splits["y_test"].mean()))
