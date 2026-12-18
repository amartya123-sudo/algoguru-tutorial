import csv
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


def load_transactions(csv_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load transactions.csv into typed row dictionaries."""
    # TODO: Open csv_path (default: DATA_DIR / "transactions.csv") with csv.DictReader,
    # parse numeric fields (float for amount and distance_from_home_km;
    # int for hour_of_day, tx_count_24h, account_age_days, is_fraud),
    # preserve empty/null markers ('', 'null', 'na', 'nan') as None (note: chargeback_status='none' is valid!), and return the list of dicts.
    raise NotImplementedError("Implement load_transactions")


def audit_imbalance(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Profile class imbalance, null counts, and the naive accuracy trap."""
    # TODO: Validate rows is non-empty, count fraud vs legit transactions,
    # compute per-column null_counts and total_nulls, compute naive_accuracy
    # (predicting the majority class everywhere) and naive_fraud_recall, and return:
    # {
    #   "total_rows": ..., "columns": [...], "fraud_count": ...,
    #   "legit_count": ..., "fraud_rate": ..., "null_counts": {...},
    #   "total_nulls": ..., "naive_accuracy": ..., "naive_fraud_recall": ...
    # }
    raise NotImplementedError("Implement audit_imbalance")


if __name__ == "__main__":
    transactions = load_transactions()
    report = audit_imbalance(transactions)
    print("Imbalance Audit:", report)
