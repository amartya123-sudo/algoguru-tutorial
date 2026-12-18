import csv
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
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
FEATURE_COLUMNS = [
    "amount",
    "hour_of_day",
    "tx_count_24h",
    "distance_from_home_km",
    "account_age_days",
    "merchant_category",
    "channel",
]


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


def build_preprocessor() -> ColumnTransformer:
    """Create standard numeric + one-hot categorical ColumnTransformer."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), [0, 1, 2, 3, 4]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [5, 6]),
        ]
    )


def train_baseline_pipeline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train a baseline sklearn Pipeline with LogisticRegression and return predictions."""
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]
    )
    pipeline.fit(X_train, y_train)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = pipeline.predict(X_test)
    return {
        "pipeline": pipeline,
        "y_prob": y_prob,
        "y_pred": y_pred,
    }


if __name__ == "__main__":
    rows = load_transactions()
    X_train, X_test, y_train, y_test = split_transactions(rows)
    out = train_baseline_pipeline(X_train, y_train, X_test)

    assert out["y_prob"].shape == (300,)
    assert np.all((out["y_prob"] >= 0.0) & (out["y_prob"] <= 1.0))
    assert set(np.unique(out["y_pred"])).issubset({0, 1})
    print("Predicted fraud count:", int(out["y_pred"].sum()), "Max prob:", round(float(out["y_prob"].max()), 4))
