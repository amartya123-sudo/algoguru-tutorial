import csv
from pathlib import Path
from typing import Any
import numpy as np
from scipy.stats import ks_2samp
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, precision_score, recall_score, roc_auc_score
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


class ChurnMonitorPipeline:
    """End-to-end churn prediction, probability calibration, offer ROI, and drift pipeline."""

    def __init__(
        self,
        cutoff_month: str = "2026-08",
        calibration_method: str = "isotonic",
        smoothing: float = 10.0,
        random_state: int = 42,
    ) -> None:
        self.cutoff_month = cutoff_month
        self.calibration_method = calibration_method
        self.smoothing = smoothing
        self.random_state = random_state
        self.model: Any = None
        self.tier_encoding_map: dict[str, float] = {}
        self.tier_global_mean: float = 0.0
        self.reference_records: list[dict[str, Any]] = []

    def fit(self, snapshots: list[dict[str, Any]]) -> dict[str, Any]:
        """Temporally split snapshots, engineer features, calibrate model, and audit holdout."""
        # TODO: Split snapshots at cutoff_month, engineer RFM features, fit smoothed target
        # encoding on train split only, fit CalibratedClassifierCV, store reference_records,
        # and return train_size, val_size, val_roc_auc, val_brier_score, and tier_audit.
        raise NotImplementedError("Implement ChurnMonitorPipeline.fit")

    def score_and_monitor(
        self,
        prod_records: list[dict[str, Any]],
        offer_budget: float = 1500.0,
        save_rate: float = 0.35,
        offer_cost: float = 25.0,
    ) -> dict[str, Any]:
        """Score prod_records with calibrated churn probabilities, allocate offers, and detect drift."""
        # TODO: Transform prod_records using fitted encodings, predict calibrated probabilities,
        # run budget-constrained offer allocation and PSI/KS drift checks vs reference_records,
        # and return scored_count, mean_predicted_churn, offer_plan, drift_report,
        # drift_status, and retrain_recommended.
        raise NotImplementedError("Implement ChurnMonitorPipeline.score_and_monitor")


if __name__ == "__main__":
    snapshots = load_snapshots("churn_snapshots.csv")
    prod_batch = load_snapshots("prod_batch.csv")
    pipeline = ChurnMonitorPipeline()
    fit_summary = pipeline.fit(snapshots)
    prod_summary = pipeline.score_and_monitor(prod_batch, offer_budget=1500.0)
    print("Fit Summary:", {k: v for k, v in fit_summary.items() if k != "tier_audit"})
    print("Prod Drift Status:", prod_summary["drift_status"], "Targeted:", prod_summary["offer_plan"]["targeted_count"])
