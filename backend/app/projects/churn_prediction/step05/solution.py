import csv
from pathlib import Path
from typing import Any
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold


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


def tune_churn_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_splits: int = 3,
    random_state: int = 42,
) -> dict[str, Any]:
    """Tune a balanced RandomForestClassifier deterministically using RandomizedSearchCV."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    base = RandomForestClassifier(
        class_weight="balanced",
        random_state=random_state,
        n_jobs=1,
    )
    param_distributions = {
        "n_estimators": [40, 80, 120],
        "max_depth": [4, 6, 8],
        "min_samples_leaf": [2, 5, 10],
    }
    search = RandomizedSearchCV(
        estimator=base,
        param_distributions=param_distributions,
        n_iter=8,
        scoring="roc_auc",
        cv=cv,
        random_state=random_state,
        n_jobs=1,
    )
    search.fit(np.asarray(X_train, dtype=float), np.asarray(y_train, dtype=int))
    return {
        "best_estimator": search.best_estimator_,
        "best_params": dict(search.best_params_),
        "best_cv_roc_auc": round(float(search.best_score_), 6),
        "cv_results_count": len(search.cv_results_["mean_test_score"]),
    }


if __name__ == "__main__":
    all_rows = load_snapshots()
    train_rows = [r for r in all_rows if r["snapshot_month"] < "2026-08"]
    test_rows = [r for r in all_rows if r["snapshot_month"] >= "2026-08"]
    X_tr, y_tr = build_feature_matrix(train_rows)
    X_te, y_te = build_feature_matrix(test_rows)
    res = tune_churn_model(X_tr, y_tr)
    test_auc = roc_auc_score(y_te, res["best_estimator"].predict_proba(X_te)[:, 1])
    assert res["best_cv_roc_auc"] > 0.72
    assert test_auc > 0.72
    print("Best Params:", res["best_params"], "CV AUC:", res["best_cv_roc_auc"], "Test AUC:", round(test_auc, 4))
