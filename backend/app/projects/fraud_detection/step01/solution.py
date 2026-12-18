import csv
import math
from pathlib import Path
from typing import Any


def resolve_data_dir() -> Path:
    for candidate in (
        Path("app/project_data/fraud_detection"),
        Path("tutorials/fraud_detection/data"),
        Path("data"),
    ):
        if (candidate / "transactions.csv").exists():
            return candidate
    if "__file__" in globals():
        here = Path(__file__).resolve()
        for parent in (
            here.parent.parent / "data",
            here.parents[3] / "project_data" / "fraud_detection",
        ):
            if (parent / "transactions.csv").exists():
                return parent
    return Path("/app/app/project_data/fraud_detection")


DATA_DIR = resolve_data_dir()

_FLOAT_COLUMNS = {"amount", "distance_from_home_km"}
_INT_COLUMNS = {"hour_of_day", "tx_count_24h", "account_age_days", "is_fraud"}
_NULL_TOKENS = {"", "null", "na", "nan"}


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and value.strip().lower() in _NULL_TOKENS:
        return True
    return False


def load_transactions(csv_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load transactions.csv into typed row dictionaries."""
    target = Path(csv_path) if csv_path is not None else DATA_DIR / "transactions.csv"
    rows: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw_row in reader:
            parsed: dict[str, Any] = {}
            for key, raw_val in raw_row.items():
                if _is_missing(raw_val):
                    parsed[key] = None
                elif key in _FLOAT_COLUMNS:
                    parsed[key] = float(raw_val)
                elif key in _INT_COLUMNS:
                    parsed[key] = int(float(raw_val))
                else:
                    parsed[key] = str(raw_val).strip()
            rows.append(parsed)
    return rows


def audit_imbalance(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Profile class imbalance, null counts, and the naive accuracy trap."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a non-empty list of transaction dictionaries")

    columns = list(rows[0].keys())
    null_counts = {col: 0 for col in columns}
    fraud_count = 0
    legit_count = 0

    for row in rows:
        for col in columns:
            if col not in row or _is_missing(row.get(col)):
                null_counts[col] = null_counts.get(col, 0) + 1
        label = row.get("is_fraud")
        if label == 1:
            fraud_count += 1
        elif label == 0:
            legit_count += 1
        else:
            raise ValueError(f"Invalid or missing is_fraud label: {label!r}")

    total_rows = len(rows)
    majority_count = max(legit_count, fraud_count)
    naive_accuracy = majority_count / total_rows
    naive_fraud_recall = 1.0 if fraud_count > legit_count else 0.0

    return {
        "total_rows": total_rows,
        "columns": columns,
        "fraud_count": fraud_count,
        "legit_count": legit_count,
        "fraud_rate": round(fraud_count / total_rows, 6),
        "null_counts": null_counts,
        "total_nulls": sum(null_counts.values()),
        "naive_accuracy": round(naive_accuracy, 6),
        "naive_fraud_recall": naive_fraud_recall,
    }


if __name__ == "__main__":
    transactions = load_transactions()
    report = audit_imbalance(transactions)

    assert report["total_rows"] == 1200
    assert report["fraud_count"] == 42
    assert report["legit_count"] == 1158
    assert abs(report["fraud_rate"] - 0.035) < 1e-4
    assert report["total_nulls"] == 0
    assert abs(report["naive_accuracy"] - 0.965) < 1e-4
    assert report["naive_fraud_recall"] == 0.0
    print("Imbalance Audit:", report)
