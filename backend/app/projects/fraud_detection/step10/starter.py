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
        self.threshold = threshold
        self.review_cost = float(review_cost)
        self.fraud_loss = float(fraud_loss)
        self.random_state = int(random_state)
        self.pipeline: Pipeline | None = None

    def fit(self, rows: list[dict[str, Any]]) -> "FraudDetector":
        """Train leakage-free pipeline and calibrate decision threshold on held-out validation split."""
        # TODO: Extract X (using ONLY FEATURE_COLUMNS) and y ("is_fraud"),
        # split stratified 75/25 into train/val, fit a Pipeline(ColumnTransformer + RandomForestClassifier),
        # and if self.threshold is None, scan thresholds [0.05..0.95] on val to minimize
        # fp * self.review_cost + fn * self.fraud_loss. Store self.pipeline and self.threshold, and return self.
        raise NotImplementedError("Implement FraudDetector.fit")

    def score_transaction(self, tx_dict: dict[str, Any]) -> dict[str, Any]:
        """Score a single transaction dict deterministically, ignoring any extra/leakage keys."""
        # TODO: Ensure model is fitted (raise RuntimeError otherwise), validate all FEATURE_COLUMNS
        # exist in tx_dict (raise ValueError if missing), build a 1-row array strictly from FEATURE_COLUMNS,
        # predict fraud_probability, compute decision (1 if prob >= self.threshold else 0),
        # and map risk_tier ('low' if decision == 0, 'high' if prob >= max(0.70, self.threshold), else 'medium').
        # Return {"fraud_probability": round(prob, 4), "decision": decision, "risk_tier": risk_tier}.
        raise NotImplementedError("Implement FraudDetector.score_transaction")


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
    print("Threshold:", detector.threshold)
    print("Risky:", detector.score_transaction(sample_risky))
    print("Safe:", detector.score_transaction(sample_safe))
