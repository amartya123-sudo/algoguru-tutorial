import csv
from pathlib import Path
from typing import Any
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, precision_score, recall_score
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


def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 5) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(y_true)
    if total == 0:
        return 0.0
    ece = 0.0
    for idx in range(n_bins):
        low, high = bins[idx], bins[idx + 1]
        if idx == n_bins - 1:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob >= low) & (y_prob < high)
        count = int(np.sum(mask))
        if count > 0:
            avg_prob = float(np.mean(y_prob[mask]))
            avg_true = float(np.mean(y_true[mask]))
            ece += (count / total) * abs(avg_prob - avg_true)
    return float(ece)


def audit_tier_performance(
    records: list[dict[str, Any]],
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    threshold: float = 0.35,
    n_bins: int = 5,
    min_recall: float = 0.25,
    max_ece: float = 0.15,
) -> dict[str, Any]:
    """Audit recall, precision, Brier score, calibration gap, and ECE across plan_tier segments."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    if len(records) != len(y_arr) or len(records) != len(p_arr):
        raise ValueError("records, y_true, and y_prob must have identical lengths.")
    if not records:
        raise ValueError("records must not be empty.")

    grouped: dict[str, list[int]] = {}
    for idx, row in enumerate(records):
        tier = str(row["plan_tier"])
        grouped.setdefault(tier, []).append(idx)

    ordered_tiers = [t for t in ("starter", "pro", "enterprise") if t in grouped]
    ordered_tiers.extend(sorted(t for t in grouped if t not in ordered_tiers))

    segments: dict[str, dict[str, Any]] = {}
    for tier in ordered_tiers:
        indices = grouped[tier]
        seg_y = y_arr[indices]
        seg_p = p_arr[indices]
        seg_pred = (seg_p >= threshold).astype(int)

        actual_rate = float(np.mean(seg_y))
        pred_mean = float(np.mean(seg_p))
        cal_gap = abs(pred_mean - actual_rate)
        ece = _compute_ece(seg_y, seg_p, n_bins=n_bins)
        rec = float(recall_score(seg_y, seg_pred, zero_division=0.0))
        prec = float(precision_score(seg_y, seg_pred, zero_division=0.0))
        brier = float(brier_score_loss(seg_y, seg_p))

        segments[tier] = {
            "count": len(indices),
            "positives": int(np.sum(seg_y)),
            "actual_churn_rate": round(actual_rate, 6),
            "mean_predicted_prob": round(pred_mean, 6),
            "calibration_gap": round(cal_gap, 6),
            "ece": round(ece, 6),
            "recall": round(rec, 6),
            "precision": round(prec, 6),
            "brier_score": round(brier, 6),
        }

    recalls = [s["recall"] for s in segments.values()]
    eces = [s["ece"] for s in segments.values()]
    audit_passed = all(
        s["recall"] >= min_recall and s["ece"] <= max_ece for s in segments.values()
    )

    return {
        "segments": segments,
        "max_recall_gap": round(max(recalls) - min(recalls), 6),
        "max_calibration_error": round(max(eces), 6),
        "audit_passed": bool(audit_passed),
    }


if __name__ == "__main__":
    rows = load_snapshots()
    tr = [r for r in rows if r["snapshot_month"] < "2026-08"]
    va = [r for r in rows if r["snapshot_month"] >= "2026-08"]
    X_tr, y_tr = build_feature_matrix(tr)
    X_va, y_va = build_feature_matrix(va)
    base = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )
    cal = CalibratedClassifierCV(base, method="isotonic", cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42))
    cal.fit(X_tr, y_tr)
    probs = cal.predict_proba(X_va)[:, 1]
    report = audit_tier_performance(va, y_va, probs)
    assert set(report["segments"].keys()) == {"starter", "pro", "enterprise"}
    print("Tier Audit:", report)
