import csv
from pathlib import Path
from typing import Any
import numpy as np
from scipy.stats import ks_2samp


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
DEFAULT_DRIFT_FEATURES = [
    "tenure_months",
    "days_since_last_login",
    "spend_30d",
    "spend_prev_30d",
    "support_tickets_30d",
    "support_tickets_90d",
]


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


def _compute_psi(ref_vals: np.ndarray, prod_vals: np.ndarray, n_bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref_vals, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref_vals, bins=edges)
    prod_counts, _ = np.histogram(prod_vals, bins=edges)
    ref_pct = np.clip(ref_counts / len(ref_vals), 1e-6, None)
    prod_pct = np.clip(prod_counts / len(prod_vals), 1e-6, None)
    ref_pct = ref_pct / ref_pct.sum()
    prod_pct = prod_pct / prod_pct.sum()
    return float(np.sum((prod_pct - ref_pct) * np.log(prod_pct / ref_pct)))


def detect_feature_drift(
    reference_records: list[dict[str, Any]],
    prod_records: list[dict[str, Any]],
    features: list[str] | None = None,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute PSI and two-sample KS drift statistics comparing prod_records to reference_records."""
    if not reference_records or not prod_records:
        raise ValueError("reference_records and prod_records must both be non-empty.")

    monitored = features or DEFAULT_DRIFT_FEATURES
    feature_reports: dict[str, dict[str, Any]] = {}
    drifted_features: list[str] = []
    has_moderate = False

    for feat in monitored:
        ref_vals = np.asarray([float(r[feat]) for r in reference_records], dtype=float)
        prod_vals = np.asarray([float(r[feat]) for r in prod_records], dtype=float)
        psi = _compute_psi(ref_vals, prod_vals, n_bins=n_bins)
        ks_res = ks_2samp(ref_vals, prod_vals)
        ks_stat = float(ks_res.statistic)
        ks_pval = float(ks_res.pvalue)

        if psi >= 0.25 or ks_stat >= 0.25:
            status = "significant_drift"
            drifted_features.append(feat)
        elif psi >= 0.10 or ks_stat >= 0.15:
            status = "moderate_drift"
            has_moderate = True
        else:
            status = "stable"

        feature_reports[feat] = {
            "psi": round(psi, 6),
            "ks_stat": round(ks_stat, 6),
            "ks_pvalue": round(ks_pval, 6),
            "status": status,
        }

    if drifted_features:
        overall_status = "drift_detected"
    elif has_moderate:
        overall_status = "warning"
    else:
        overall_status = "stable"

    return {
        "features": feature_reports,
        "drifted_features": drifted_features,
        "overall_status": overall_status,
    }


if __name__ == "__main__":
    ref_rows = load_snapshots("churn_snapshots.csv")
    prod_rows = load_snapshots("prod_batch.csv")
    report = detect_feature_drift(ref_rows, prod_rows)
    assert report["overall_status"] == "drift_detected"
    assert "days_since_last_login" in report["drifted_features"]
    print("Overall Drift Status:", report["overall_status"])
    print("Drifted Features:", report["drifted_features"])
