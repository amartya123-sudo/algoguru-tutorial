import csv
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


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
NUMERIC_INDICES = [0, 1, 2, 3, 4]
CATEGORICAL_INDICES = [5, 6]


def load_transactions(csv_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load transactions.csv into typed row dictionaries."""
    target = Path(csv_path) if csv_path is not None else DATA_DIR / "transactions.csv"
    rows: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "amount": float(row["amount"]),
                    "hour_of_day": int(row["hour_of_day"]),
                    "tx_count_24h": int(row["tx_count_24h"]),
                    "distance_from_home_km": float(row["distance_from_home_km"]),
                    "account_age_days": int(row["account_age_days"]),
                    "merchant_category": row["merchant_category"],
                    "channel": row["channel"],
                    "is_fraud": int(row["is_fraud"]),
                }
            )
    return rows


def split_transactions(
    rows: list[dict[str, Any]],
    test_size: float = 0.25,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build leakage-free feature matrix and return stratified splits."""
    X = np.array([[row[col] for col in FEATURE_COLUMNS] for row in rows], dtype=object)
    y = np.array([int(row["is_fraud"]) for row in rows], dtype=int)
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def build_preprocessor(
    numeric_indices: list[int] | None = None,
    categorical_indices: list[int] | None = None,
) -> ColumnTransformer:
    """Create a ColumnTransformer with StandardScaler and OneHotEncoder(handle_unknown='ignore')."""
    num_cols = NUMERIC_INDICES if numeric_indices is None else list(numeric_indices)
    cat_cols = CATEGORICAL_INDICES if categorical_indices is None else list(categorical_indices)
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )


def fit_transform_splits(
    preprocessor: ColumnTransformer,
    X_train: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, ColumnTransformer]:
    """Fit preprocessor strictly on X_train and transform both X_train and X_test."""
    X_train_t = np.asarray(preprocessor.fit_transform(X_train), dtype=float)
    X_test_t = np.asarray(preprocessor.transform(X_test), dtype=float)
    return X_train_t, X_test_t, preprocessor


if __name__ == "__main__":
    rows = load_transactions()
    X_train, X_test, y_train, y_test = split_transactions(rows)
    pre = build_preprocessor()
    X_train_t, X_test_t, fitted_pre = fit_transform_splits(pre, X_train, X_test)

    assert X_train_t.shape == (900, 16)
    assert X_test_t.shape == (300, 16)
    assert np.allclose(X_train_t[:, :5].mean(axis=0), 0.0, atol=1e-6)
    print("Transformed shapes:", X_train_t.shape, X_test_t.shape)
