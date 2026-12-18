import csv
from pathlib import Path
from typing import Any
from sklearn.model_selection import StratifiedKFold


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


def temporal_split(
    records: list[dict[str, Any]],
    cutoff_month: str = "2026-08",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train = sorted(
        [dict(r) for r in records if r["snapshot_month"] < cutoff_month],
        key=lambda r: (r["snapshot_month"], r["customer_id"]),
    )
    test = sorted(
        [dict(r) for r in records if r["snapshot_month"] >= cutoff_month],
        key=lambda r: (r["snapshot_month"], r["customer_id"]),
    )
    return train, test


def _fit_smoothed_mapping(
    records: list[dict[str, Any]],
    indices: list[int],
    col: str,
    target_col: str,
    smoothing: float,
) -> tuple[dict[Any, float], float]:
    total = sum(float(records[i][target_col]) for i in indices)
    global_mean = total / len(indices)
    sums: dict[Any, float] = {}
    counts: dict[Any, int] = {}
    for i in indices:
        key = records[i][col]
        sums[key] = sums.get(key, 0.0) + float(records[i][target_col])
        counts[key] = counts.get(key, 0) + 1
    mapping = {
        key: (sums[key] + smoothing * global_mean) / (counts[key] + smoothing)
        for key in counts
    }
    return mapping, global_mean


def oof_target_encode(
    train_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    col: str = "plan_tier",
    target_col: str = "churned",
    n_splits: int = 5,
    smoothing: float = 10.0,
    random_state: int = 42,
) -> tuple[list[float], list[float]]:
    """Compute leakage-free smoothed out-of-fold target encoding for train and test records."""
    if not train_records:
        raise ValueError("train_records must not be empty.")

    y_train = [int(r[target_col]) for r in train_records]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    train_encoded = [0.0] * len(train_records)

    for fit_idx, val_idx in skf.split(train_records, y_train):
        mapping, global_mean = _fit_smoothed_mapping(
            train_records, list(fit_idx), col, target_col, smoothing
        )
        for i in val_idx:
            val_key = train_records[i][col]
            train_encoded[i] = round(mapping.get(val_key, global_mean), 6)

    full_mapping, full_mean = _fit_smoothed_mapping(
        train_records, list(range(len(train_records))), col, target_col, smoothing
    )
    test_encoded = [
        round(full_mapping.get(r[col], full_mean), 6) for r in test_records
    ]
    return train_encoded, test_encoded


if __name__ == "__main__":
    rows = load_snapshots()
    train_rows, test_rows = temporal_split(rows)
    tr_enc, te_enc = oof_target_encode(train_rows, test_rows)
    assert len(tr_enc) == len(train_rows)
    assert len(te_enc) == len(test_rows)
    print(f"Train encoded={len(tr_enc)}, Test encoded={len(te_enc)}, Sample={te_enc[:3]}")
