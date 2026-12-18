import csv
from pathlib import Path
from typing import Any
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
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
    features = []
    targets = []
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


def run_stratified_cv(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run StratifiedKFold CV with in-fold scaling and return ROC-AUC and log-loss summaries."""
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=int)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    fold_roc_auc: list[float] = []
    fold_log_loss: list[float] = []
    fold_pos_rate: list[float] = []

    for train_idx, val_idx in skf.split(X_arr, y_arr):
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
            ]
        )
        pipe.fit(X_arr[train_idx], y_arr[train_idx])
        probs = pipe.predict_proba(X_arr[val_idx])[:, 1]
        fold_roc_auc.append(round(float(roc_auc_score(y_arr[val_idx], probs)), 6))
        fold_log_loss.append(round(float(log_loss(y_arr[val_idx], probs)), 6))
        fold_pos_rate.append(round(float(np.mean(y_arr[val_idx])), 6))

    return {
        "fold_roc_auc": fold_roc_auc,
        "fold_log_loss": fold_log_loss,
        "fold_pos_rate": fold_pos_rate,
        "mean_roc_auc": round(float(np.mean(fold_roc_auc)), 6),
        "std_roc_auc": round(float(np.std(fold_roc_auc)), 6),
        "mean_log_loss": round(float(np.mean(fold_log_loss)), 6),
    }


if __name__ == "__main__":
    train_rows = [r for r in load_snapshots() if r["snapshot_month"] < "2026-08"]
    X_train, y_train = build_feature_matrix(train_rows)
    report = run_stratified_cv(X_train, y_train, n_splits=5)
    assert report["mean_roc_auc"] > 0.75
    print("Stratified CV:", report)
