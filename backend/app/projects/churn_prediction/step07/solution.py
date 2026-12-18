from typing import Any


def allocate_retention_offers(
    customers: list[dict[str, Any]],
    budget: float,
    save_rate: float = 0.35,
    offer_cost: float = 25.0,
    ltv_months: float = 6.0,
) -> dict[str, Any]:
    """Select positive-EV retention offer recipients maximizing expected retained revenue within budget."""
    if budget < 0:
        raise ValueError("budget must be non-negative.")

    candidates: list[dict[str, Any]] = []
    for cust in customers:
        p_churn = float(cust["p_churn"])
        ltv = (
            float(cust["ltv"])
            if "ltv" in cust and cust["ltv"] is not None
            else float(cust["spend_30d"]) * ltv_months
        )
        c_save = float(cust.get("save_rate", save_rate))
        c_cost = float(cust.get("offer_cost", offer_cost))
        if c_cost <= 0.0:
            continue
        ev = p_churn * c_save * ltv - c_cost
        if ev > 0.0:
            candidates.append(
                {
                    "customer_id": cust["customer_id"],
                    "p_churn": round(p_churn, 6),
                    "ltv": round(ltv, 2),
                    "offer_cost": round(c_cost, 2),
                    "expected_net_value": round(ev, 4),
                    "_roi": ev / c_cost,
                }
            )

    candidates.sort(
        key=lambda item: (item["_roi"], item["expected_net_value"], item["customer_id"]),
        reverse=True,
    )

    selected: list[dict[str, Any]] = []
    spent = 0.0
    total_ev = 0.0
    for item in candidates:
        if spent + item["offer_cost"] <= budget + 1e-9:
            spent += item["offer_cost"]
            total_ev += item["expected_net_value"]
            clean = {k: v for k, v in item.items() if k != "_roi"}
            selected.append(clean)

    return {
        "selected_customer_ids": [c["customer_id"] for c in selected],
        "selected_customers": selected,
        "targeted_count": len(selected),
        "total_cost": round(spent, 2),
        "total_expected_net_value": round(total_ev, 2),
        "roi": round(total_ev / spent, 4) if spent > 0.0 else 0.0,
    }


if __name__ == "__main__":
    sample_customers = [
        {"customer_id": "C1", "p_churn": 0.70, "ltv": 600.0},
        {"customer_id": "C2", "p_churn": 0.80, "ltv": 60.0},
        {"customer_id": "C3", "p_churn": 0.45, "ltv": 1200.0},
    ]
    plan = allocate_retention_offers(sample_customers, budget=50.0, save_rate=0.35, offer_cost=25.0)
    assert plan["selected_customer_ids"] == ["C3", "C1"]
    print("Offer Plan:", plan)
