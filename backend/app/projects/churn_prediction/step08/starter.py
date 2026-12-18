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


def detect_feature_drift(
    reference_records: list[dict[str, Any]],
    prod_records: list[dict[str, Any]],
    features: list[str] | None = None,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute PSI and two-sample KS drift statistics comparing prod_records to reference_records."""
    # TODO: For each feature in (features or DEFAULT_DRIFT_FEATURES), compute:
    # - quantile-binned PSI using reference quantile edges bounded by [-inf, +inf]
    # - ks_2samp(ref_vals, prod_vals) statistic and pvalue
    # - status: 'significant_drift' (psi >= 0.25 or ks_stat >= 0.25),
    #           'moderate_drift' (psi >= 0.10 or ks_stat >= 0.15), else 'stable'
    # Return {'features': ..., 'drifted_features': ..., 'overall_status': ...}.
    raise NotImplementedError("Implement detect_feature_drift")


if __name__ == "__main__":
    ref_rows = load_snapshots("churn_snapshots.csv")
    prod_rows = load_snapshots("prod_batch.csv")
    report = detect_feature_drift(ref_rows, prod_rows)
    print("Overall Drift Status:", report["overall_status"])
    print("Drifted Features:", report["drifted_features"])
