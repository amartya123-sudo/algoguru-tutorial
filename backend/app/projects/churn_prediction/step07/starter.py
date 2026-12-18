from typing import Any


def allocate_retention_offers(
    customers: list[dict[str, Any]],
    budget: float,
    save_rate: float = 0.35,
    offer_cost: float = 25.0,
    ltv_months: float = 6.0,
) -> dict[str, Any]:
    """Select positive-EV retention offer recipients maximizing expected retained revenue within budget."""
    # TODO: Compute expected_net_value = p_churn * save_rate * ltv - offer_cost
    # (using customer['ltv'] if provided else customer['spend_30d'] * ltv_months),
    # keep only expected_net_value > 0, rank by ROI (expected_net_value / offer_cost),
    # and select within budget.
    raise NotImplementedError("Implement allocate_retention_offers")


if __name__ == "__main__":
    sample_customers = [
        {"customer_id": "C1", "p_churn": 0.70, "ltv": 600.0},
        {"customer_id": "C2", "p_churn": 0.80, "ltv": 60.0},
        {"customer_id": "C3", "p_churn": 0.45, "ltv": 1200.0},
    ]
    plan = allocate_retention_offers(sample_customers, budget=50.0, save_rate=0.35, offer_cost=25.0)
    print("Offer Plan:", plan)
