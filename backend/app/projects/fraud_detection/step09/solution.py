import csv
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_score, recall_score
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


def train_fraud_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
) -> Pipeline:
    """Fit a RandomForest fraud detection pipeline."""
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
    return pipe


def audit_model_signals(
    pipeline: Pipeline,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str] | None = None,
    threshold: float = 0.20,
    n_repeats: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute permutation feature importance (PR-AUC) and per-channel recall audit."""
    names = list(FEATURE_COLUMNS if feature_names is None else feature_names)
    if len(names) != X_test.shape[1]:
        raise ValueError("feature_names length must match X_test column count")

    perm = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=n_repeats,
        random_state=random_state,
    )
    feature_importances = [
        {
            "feature": name,
            "importance_mean": round(float(mean), 4),
            "importance_std": round(float(std), 4),
        }
        for name, mean, std in zip(names, perm.importances_mean, perm.importances_std)
    ]
    feature_importances.sort(key=lambda item: item["importance_mean"], reverse=True)

    probs = pipeline.predict_proba(X_test)[:, 1]
    preds = (probs >= float(threshold)).astype(int)
    channel_idx = names.index("channel")
    channels = sorted({str(val) for val in X_test[:, channel_idx]})

    channel_audit: dict[str, dict[str, Any]] = {}
    for ch in channels:
        mask = np.array([str(val) == ch for val in X_test[:, channel_idx]], dtype=bool)
        y_seg = y_test[mask]
        p_seg = preds[mask]
        fraud_count = int(y_seg.sum())
        channel_audit[ch] = {
            "total": int(mask.sum()),
            "fraud_count": fraud_count,
            "recall": round(float(recall_score(y_seg, p_seg, zero_division=0)), 4) if fraud_count > 0 else 0.0,
            "precision": round(float(precision_score(y_seg, p_seg, zero_division=0)), 4),
        }

    return {
        "top_features": [item["feature"] for item in feature_importances[:3]],
        "feature_importances": feature_importances,
        "channel_audit": channel_audit,
    }


if __name__ == "__main__":
    rows = load_transactions()
    X_train, X_test, y_train, y_test = split_transactions(rows)
    model = train_fraud_model(X_train, y_train)
    audit = audit_model_signals(model, X_test, y_test, FEATURE_COLUMNS, threshold=0.20)

    assert len(audit["feature_importances"]) == 7
    assert audit["feature_importances"][0]["importance_mean"] > 0.05
    assert set(audit["channel_audit"].keys()) == {"atm", "mobile", "online", "pos"}
    print("Top features:", audit["top_features"])
    print("Channel audit:", audit["channel_audit"])
