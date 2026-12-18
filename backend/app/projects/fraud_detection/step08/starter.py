import csv
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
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


def train_random_forest_probs(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    random_state: int = 42,
) -> np.ndarray:
    """Train RandomForest fraud pipeline and return test probabilities."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), [0, 1, 2, 3, 4]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [5, 6]),
        ]
    )
    pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=120,
                    max_depth=8,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train)
    return pipe.predict_proba(X_test)[:, 1]


def find_optimal_threshold(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    review_cost: float = 15.0,
    fraud_loss: float = 250.0,
    thresholds: list[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Scan probability thresholds to minimize fp * review_cost + fn * fraud_loss."""
    # TODO: Validate non-empty matching arrays and non-negative review_cost / fraud_loss.
    # Scan candidate thresholds (default: [round(float(t), 2) for t in np.linspace(0.05, 0.95, 19)]),
    # compute tn, fp, fn, tp and total_cost = fp * review_cost + fn * fraud_loss at each threshold,
    # compare against default_cost at threshold=0.5, and return:
    # {
    #   "optimal_threshold": ..., "min_cost": ..., "default_cost": ...,
    #   "cost_savings": ..., "metrics_at_optimal": {...}, "scan": [...]
    # }
    raise NotImplementedError("Implement find_optimal_threshold")


if __name__ == "__main__":
    rows = load_transactions()
    X_train, X_test, y_train, y_test = split_transactions(rows)
    probs = train_random_forest_probs(X_train, y_train, X_test)
    result = find_optimal_threshold(y_test, probs, review_cost=15.0, fraud_loss=250.0)
    print(
        f"Optimal threshold: {result['optimal_threshold']} | "
        f"Min cost: ${result['min_cost']:.2f} vs Default(0.5): ${result['default_cost']:.2f}"
    )
