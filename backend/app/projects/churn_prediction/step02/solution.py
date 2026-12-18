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


def engineer_rfm_features(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Enrich snapshot records with spend_delta_ratio, ticket_velocity, and recency_risk."""
    enriched: list[dict[str, Any]] = []
    for row in records:
        out = dict(row)
        spend_30d = float(row["spend_30d"])
        spend_prev = float(row["spend_prev_30d"])
        tickets_30d = float(row["support_tickets_30d"])
        tickets_90d = float(row["support_tickets_90d"])
        days_login = float(row["days_since_last_login"])
        tenure = float(row["tenure_months"])

        spend_delta_ratio = (spend_30d - spend_prev) / max(spend_prev, 1.0)
        ticket_velocity = (tickets_30d + 1.0) / ((tickets_90d / 3.0) + 1.0)
        recency_risk = days_login / (tenure + 1.0)

        out["spend_delta_ratio"] = round(spend_delta_ratio, 6)
        out["ticket_velocity"] = round(ticket_velocity, 6)
        out["recency_risk"] = round(recency_risk, 6)
        enriched.append(out)
    return enriched


if __name__ == "__main__":
    rows = load_snapshots()
    enriched = engineer_rfm_features(rows[:5])
    assert "spend_delta_ratio" in enriched[0]
    assert "ticket_velocity" in enriched[0]
    assert "recency_risk" in enriched[0]
    print("Sample engineered row:", enriched[0])
