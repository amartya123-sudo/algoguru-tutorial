import csv
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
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


def train_baseline_pipeline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    random_state: int = 42,
) -> np.ndarray:
    """Fit baseline LogisticRegression pipeline and return test probabilities."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), [0, 1, 2, 3, 4]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [5, 6]),
        ]
    )
    pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]
    )
    pipe.fit(X_train, y_train)
    return pipe.predict_proba(X_test)[:, 1]


def evaluate_fraud_predictions(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute PR-AUC, precision, recall, F1, accuracy, and confusion matrix counts."""
    # TODO: Validate matching non-empty arrays and 0.0 <= threshold <= 1.0.
    # Convert y_prob to binary y_pred using >= threshold, compute confusion_matrix(..., labels=[0, 1]).ravel(),
    # compute average_precision_score, precision_score(..., zero_division=0),
    # recall_score(..., zero_division=0), f1_score(..., zero_division=0), and accuracy_score, returning:
    # {
    #   "pr_auc": ..., "precision": ..., "recall": ..., "f1": ..., "accuracy": ...,
    #   "tp": ..., "fp": ..., "fn": ..., "tn": ...
    # }
    raise NotImplementedError("Implement evaluate_fraud_predictions")


if __name__ == "__main__":
    rows = load_transactions()
    X_train, X_test, y_train, y_test = split_transactions(rows)
    y_prob = train_baseline_pipeline(X_train, y_train, X_test)
    metrics = evaluate_fraud_predictions(y_test, y_prob, threshold=0.5)
    print("Baseline Evaluation:", metrics)
