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


def _evaluate_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    review_cost: float,
    fraud_loss: float,
) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = float(fp * review_cost + fn * fraud_loss)
    return {
        "threshold": round(float(threshold), 4),
        "total_cost": round(total_cost, 2),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


def find_optimal_threshold(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    review_cost: float = 15.0,
    fraud_loss: float = 250.0,
    thresholds: list[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Scan probability thresholds to minimize fp * review_cost + fn * fraud_loss."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    if y_true_arr.size == 0 or y_true_arr.shape != y_prob_arr.shape:
        raise ValueError("y_true and y_prob must be non-empty arrays with matching shapes")
    if review_cost < 0 or fraud_loss < 0:
        raise ValueError("review_cost and fraud_loss must be non-negative")

    grid = (
        [round(float(t), 2) for t in np.linspace(0.05, 0.95, 19)]
        if thresholds is None
        else [float(t) for t in thresholds]
    )
    if not grid:
        raise ValueError("thresholds must not be empty")

    scan = [
        _evaluate_at_threshold(y_true_arr, y_prob_arr, thr, float(review_cost), float(fraud_loss))
        for thr in grid
    ]
    best = min(scan, key=lambda rec: (rec["total_cost"], -rec["f1"], -rec["recall"]))
    default_eval = _evaluate_at_threshold(
        y_true_arr, y_prob_arr, 0.5, float(review_cost), float(fraud_loss)
    )

    return {
        "optimal_threshold": float(best["threshold"]),
        "min_cost": float(best["total_cost"]),
        "default_cost": float(default_eval["total_cost"]),
        "cost_savings": round(float(default_eval["total_cost"] - best["total_cost"]), 2),
        "metrics_at_optimal": best,
        "scan": scan,
    }


if __name__ == "__main__":
    rows = load_transactions()
    X_train, X_test, y_train, y_test = split_transactions(rows)
    probs = train_random_forest_probs(X_train, y_train, X_test)
    result = find_optimal_threshold(y_test, probs, review_cost=15.0, fraud_loss=250.0)

    assert result["min_cost"] < result["default_cost"]
    assert result["optimal_threshold"] < 0.5
    print(
        f"Optimal threshold: {result['optimal_threshold']} | "
        f"Min cost: ${result['min_cost']:.2f} vs Default(0.5): ${result['default_cost']:.2f}"
    )
