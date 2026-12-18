import csv
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score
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


class FraudDetector:
    """End-to-end production fraud scorer combining pipeline training, thresholding, and inference."""

    def __init__(
        self,
        threshold: float | None = None,
        review_cost: float = 15.0,
        fraud_loss: float = 250.0,
        random_state: int = 42,
    ) -> None:
        if review_cost < 0 or fraud_loss < 0:
            raise ValueError("review_cost and fraud_loss must be non-negative")
        if threshold is not None and not (0.0 <= float(threshold) <= 1.0):
            raise ValueError("threshold must lie in [0, 1]")
        self.threshold = None if threshold is None else float(threshold)
        self.review_cost = float(review_cost)
        self.fraud_loss = float(fraud_loss)
        self.random_state = int(random_state)
        self.pipeline: Pipeline | None = None

    def fit(self, rows: list[dict[str, Any]]) -> "FraudDetector":
        """Train leakage-free pipeline and calibrate decision threshold on held-out validation split."""
        if not isinstance(rows, list) or not rows:
            raise ValueError("rows must be a non-empty list of transaction dictionaries")

        X = np.array([[row[col] for col in FEATURE_COLUMNS] for row in rows], dtype=object)
        y = np.array([int(row["is_fraud"]) for row in rows], dtype=int)

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=self.random_state
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), [0, 1, 2, 3, 4]),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [5, 6]),
            ]
        )
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=120,
                        max_depth=8,
                        class_weight="balanced",
                        random_state=self.random_state,
                    ),
                ),
            ]
        )
        pipeline.fit(X_train, y_train)
        self.pipeline = pipeline

        if self.threshold is None:
            val_probs = pipeline.predict_proba(X_val)[:, 1]
            best_key = None
            best_thr = 0.5
            for thr in np.linspace(0.05, 0.95, 19):
                t = round(float(thr), 2)
                preds = (val_probs >= t).astype(int)
                tn, fp, fn, tp = confusion_matrix(y_val, preds, labels=[0, 1]).ravel()
                cost = float(fp * self.review_cost + fn * self.fraud_loss)
                f1 = float(f1_score(y_val, preds, zero_division=0))
                key = (cost, -f1)
                if best_key is None or key < best_key:
                    best_key = key
                    best_thr = t
            self.threshold = best_thr

        return self

    def score_transaction(self, tx_dict: dict[str, Any]) -> dict[str, Any]:
        """Score a single transaction dict deterministically, ignoring any extra/leakage keys."""
        if self.pipeline is None or self.threshold is None:
            raise RuntimeError("FraudDetector must be fitted before calling score_transaction")
        if not isinstance(tx_dict, dict):
            raise ValueError("tx_dict must be a dictionary")

        missing = [col for col in FEATURE_COLUMNS if col not in tx_dict or tx_dict[col] is None]
        if missing:
            raise ValueError(f"Missing required transaction fields: {missing}")

        row = np.array(
            [
                [
                    float(tx_dict["amount"]),
                    int(tx_dict["hour_of_day"]),
                    int(tx_dict["tx_count_24h"]),
                    float(tx_dict["distance_from_home_km"]),
                    int(tx_dict["account_age_days"]),
                    str(tx_dict["merchant_category"]),
                    str(tx_dict["channel"]),
                ]
            ],
            dtype=object,
        )
        prob = float(self.pipeline.predict_proba(row)[0, 1])
        decision = int(prob >= self.threshold)

        if decision == 0:
            risk_tier = "low"
        elif prob >= max(0.70, self.threshold):
            risk_tier = "high"
        else:
            risk_tier = "medium"

        return {
            "fraud_probability": round(prob, 4),
            "decision": decision,
            "risk_tier": risk_tier,
        }


if __name__ == "__main__":
    detector = FraudDetector().fit(load_transactions())
    sample_risky = {
        "amount": 420.0,
        "hour_of_day": 2,
        "tx_count_24h": 10,
        "distance_from_home_km": 240.0,
        "account_age_days": 45,
        "merchant_category": "electronics",
        "channel": "online",
    }
    sample_safe = {
        "amount": 28.5,
        "hour_of_day": 14,
        "tx_count_24h": 1,
        "distance_from_home_km": 2.3,
        "account_age_days": 950,
        "merchant_category": "grocery",
        "channel": "pos",
    }

    risky_out = detector.score_transaction(sample_risky)
    safe_out = detector.score_transaction(sample_safe)
    assert risky_out["decision"] == 1
    assert risky_out["risk_tier"] in {"medium", "high"}
    assert safe_out["decision"] == 0
    assert safe_out["risk_tier"] == "low"
    print("Threshold:", detector.threshold)
    print("Risky:", risky_out)
    print("Safe:", safe_out)
