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
    path = DATA_DIR / filename
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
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


def temporal_split(
    records: list[dict[str, Any]],
    cutoff_month: str = "2026-08",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split cohort snapshots chronologically into train (< cutoff_month) and test (>= cutoff_month)."""
    if not records:
        raise ValueError("records must not be empty.")

    train = [dict(r) for r in records if r["snapshot_month"] < cutoff_month]
    test = [dict(r) for r in records if r["snapshot_month"] >= cutoff_month]

    if not train or not test:
        raise ValueError(
            f"cutoff_month='{cutoff_month}' produced an empty split "
            f"(train={len(train)}, test={len(test)})."
        )

    train.sort(key=lambda r: (r["snapshot_month"], r["customer_id"]))
    test.sort(key=lambda r: (r["snapshot_month"], r["customer_id"]))

    max_train_month = max(r["snapshot_month"] for r in train)
    min_test_month = min(r["snapshot_month"] for r in test)
    if max_train_month >= min_test_month:
        raise ValueError(
            f"Temporal leakage detected: max train {max_train_month} >= min test {min_test_month}."
        )

    return train, test


if __name__ == "__main__":
    rows = load_snapshots()
    train_rows, test_rows = temporal_split(rows, cutoff_month="2026-08")
    assert len(train_rows) > 0 and len(test_rows) > 0
    assert max(r["snapshot_month"] for r in train_rows) < "2026-08"
    assert min(r["snapshot_month"] for r in test_rows) >= "2026-08"
    print(f"Loaded={len(rows)}, Train={len(train_rows)}, Test={len(test_rows)}")
