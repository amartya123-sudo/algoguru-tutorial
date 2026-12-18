import csv
from pathlib import Path
from typing import Any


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
    """Load churn snapshot CSV rows and cast numeric fields to int/float."""
    # TODO: Read DATA_DIR / filename via csv.DictReader, cast tenure_months,
    # days_since_last_login, support_tickets_30d, support_tickets_90d (and churned if present)
    # to int, and spend_30d, spend_prev_30d to float.
    raise NotImplementedError("Implement load_snapshots")


def temporal_split(
    records: list[dict[str, Any]],
    cutoff_month: str = "2026-08",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split cohort snapshots chronologically into train (< cutoff_month) and test (>= cutoff_month)."""
    # TODO: Separate records into train and test by snapshot_month, sort each by
    # (snapshot_month, customer_id), validate non-empty splits, and assert temporal order.
    raise NotImplementedError("Implement temporal_split")


if __name__ == "__main__":
    rows = load_snapshots()
    train_rows, test_rows = temporal_split(rows, cutoff_month="2026-08")
    print(f"Loaded={len(rows)}, Train={len(train_rows)}, Test={len(test_rows)}")
