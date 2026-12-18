import csv
from pathlib import Path
from typing import Any
import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def resolve_data_dir() -> Path:
    candidates = [
        Path("app/project_data/churn_prediction"),
        Path("tutorials/churn_prediction/data"),
        Path("data"),
    ]
    if "__file__" in globals():
        candidates.append(Path(__file__).resolve().parent.parent / "data")
    candidates.append(Path("/app/app/project_data/churn_prediction"))
    for candidate in candidates:
        if (candidate / "churn_snapshots.csv").exists():
            return candidate
    raise FileNotFoundError("Could not locate churn_prediction data directory.")


DATA_DIR = resolve_data_dir()
TIER_ORDINAL = {"starter": 0.0, "pro": 1.0, "enterprise": 2.0}


def load_snapshots(filename: str = "churn_snapshots.csv") -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with (DATA_DIR / filename).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            parsed: dict[str, Any] = {
                "customer_id": row["customer_id"],
                "snapshot_month": row["snapshot_month"],
                "plan_tier": row["plan_tier"],
                "tenure_months": int(row["tenure_months"]),
                "days_since_last_login": int(row["days_since_last_login"]),
                "spend_30d": float(row["spend_30d"]),
                "spend_prev_30d": float(row["spend_prev_30d"]),
                "support_tickets_30d": int(row["support_tickets_30d"]),
                "support_tickets_90d": int(row["support_tickets_90d"]),
            }
            if "churned" in row and row["churned"] != "":
                parsed["churned"] = int(row["churned"])
            records.append(parsed)
    return records


def build_feature_matrix(records: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    features, targets = [], []
    for row in records:
        spend_30d = float(row["spend_30d"])
        spend_prev = float(row["spend_prev_30d"])
        t30 = float(row["support_tickets_30d"])
        t90 = float(row["support_tickets_90d"])
        days = float(row["days_since_last_login"])
        tenure = float(row["tenure_months"])
        features.append(
            [
                TIER_ORDINAL.get(row["plan_tier"], 0.0),
                tenure,
                days,
                spend_30d,
                spend_prev,
                t30,
                t90,
                (spend_30d - spend_prev) / max(spend_prev, 1.0),
                (t30 + 1.0) / ((t90 / 3.0) + 1.0),
                days / (tenure + 1.0),
            ]
        )
        targets.append(int(row["churned"]))
    return np.asarray(features, dtype=float), np.asarray(targets, dtype=int)


def calibrate_probabilities(
    base_estimator: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    method: str = "isotonic",
    cv: int = 3,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compare uncalibrated vs CalibratedClassifierCV probabilities using Brier score."""
    if method not in ("isotonic", "sigmoid"):
        raise ValueError(f"Unsupported calibration method '{method}'; expected 'isotonic' or 'sigmoid'.")

    X_tr = np.asarray(X_train, dtype=float)
    y_tr = np.asarray(y_train, dtype=int)
    X_va = np.asarray(X_val, dtype=float)
    y_va = np.asarray(y_val, dtype=int)

    uncalibrated = clone(base_estimator)
    uncalibrated.fit(X_tr, y_tr)
    uncal_probs = uncalibrated.predict_proba(X_va)[:, 1]
    uncal_brier = float(brier_score_loss(y_va, uncal_probs))

    cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    calibrated = CalibratedClassifierCV(
        estimator=clone(base_estimator),
        method=method,
        cv=cv_splitter,
    )
    calibrated.fit(X_tr, y_tr)
    cal_probs = calibrated.predict_proba(X_va)[:, 1]
    cal_brier = float(brier_score_loss(y_va, cal_probs))

    return {
        "method": method,
        "calibrated_model": calibrated,
        "uncalibrated_brier": round(uncal_brier, 6),
        "calibrated_brier": round(cal_brier, 6),
        "brier_improvement": round(uncal_brier - cal_brier, 6),
        "uncalibrated_probs": uncal_probs,
        "calibrated_probs": cal_probs,
    }


if __name__ == "__main__":
    rows = load_snapshots()
    train_rows = [r for r in rows if r["snapshot_month"] < "2026-08"]
    val_rows = [r for r in rows if r["snapshot_month"] >= "2026-08"]
    X_tr, y_tr = build_feature_matrix(train_rows)
    X_va, y_va = build_feature_matrix(val_rows)
    base = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )
    report = calibrate_probabilities(base, X_tr, y_tr, X_va, y_va, method="isotonic")
    assert report["calibrated_brier"] < report["uncalibrated_brier"]
    print("Uncalibrated Brier:", report["uncalibrated_brier"], "Calibrated Brier:", report["calibrated_brier"])
