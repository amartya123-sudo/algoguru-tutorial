import csv
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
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


def build_preprocessor() -> ColumnTransformer:
    """Create standard numeric + one-hot categorical ColumnTransformer."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), [0, 1, 2, 3, 4]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [5, 6]),
        ]
    )


def evaluate_fraud_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute PR-AUC, precision, recall, F1, and confusion counts."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def train_and_compare_ensembles(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train LogisticRegression(balanced), RandomForest, and HistGradientBoosting and rank by PR-AUC."""
    candidates = {
        "logistic_balanced": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=random_state
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=120, max_depth=8, class_weight="balanced", random_state=random_state
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=80, max_depth=4, min_samples_leaf=8, learning_rate=0.08, random_state=random_state
        ),
    }

    pipelines: dict[str, Pipeline] = {}
    ranked_models: list[dict[str, Any]] = []

    for name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        metrics = evaluate_fraud_predictions(y_test, probs, threshold=0.5)
        pipelines[name] = pipe
        ranked_models.append({"model": name, **metrics})

    ranked_models.sort(key=lambda item: (item["pr_auc"], item["f1"]), reverse=True)
    best_name = ranked_models[0]["model"]

    return {
        "ranked_models": ranked_models,
        "best_model_name": best_name,
        "best_pipeline": pipelines[best_name],
        "pipelines": pipelines,
    }


if __name__ == "__main__":
    rows = load_transactions()
    X_train, X_test, y_train, y_test = split_transactions(rows)
    summary = train_and_compare_ensembles(X_train, y_train, X_test, y_test)

    assert summary["best_model_name"] in {"random_forest", "hist_gradient_boosting"}
    assert summary["ranked_models"][0]["pr_auc"] >= 0.80
    print("Best model:", summary["best_model_name"])
    for item in summary["ranked_models"]:
        print(item)
