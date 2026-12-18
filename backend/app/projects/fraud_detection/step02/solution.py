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
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a non-empty list of transactions")
    if not (0.0 < float(test_size) < 1.0):
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}")

    X = np.array(
        [[row[col] for col in FEATURE_COLUMNS] for row in rows],
        dtype=object,
    )
    y = np.array([int(row[TARGET_COLUMN]) for row in rows], dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": list(FEATURE_COLUMNS),
        "dropped_columns": list(LEAKAGE_COLUMNS),
    }


if __name__ == "__main__":
    rows = load_transactions()
    splits = split_transactions(rows)

    assert splits["X_train"].shape == (900, 7)
    assert splits["X_test"].shape == (300, 7)
    assert "chargeback_status" not in splits["feature_names"]
    assert "transaction_id" not in splits["feature_names"]
    assert abs(float(splits["y_train"].mean()) - float(splits["y_test"].mean())) < 0.005
    print("Train shape:", splits["X_train"].shape, "Test fraud rate:", float(splits["y_test"].mean()))
