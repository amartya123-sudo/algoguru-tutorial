def validate(namespace):
    allocate_retention_offers = namespace.get("allocate_retention_offers")
    assert callable(allocate_retention_offers), "Define a function named 'allocate_retention_offers'."

    try:
        customers = [
            {"customer_id": "HIGH_RISK_LOW_LTV", "p_churn": 0.90, "ltv": 50.0},   # EV = 0.9*0.35*50 - 25 = -9.25
            {"customer_id": "MED_RISK_HIGH_LTV", "p_churn": 0.50, "ltv": 1200.0}, # EV = 0.5*0.35*1200 - 25 = 185.0
            {"customer_id": "HIGH_RISK_MID_LTV", "p_churn": 0.70, "ltv": 500.0},  # EV = 0.7*0.35*500 - 25 = 97.5
            {"customer_id": "LOW_RISK_LOW_LTV", "p_churn": 0.20, "ltv": 300.0},   # EV = 0.2*0.35*300 - 25 = -4.0
        ]
        # Even with huge budget, negative EV accounts must NEVER be targeted
        unlimited = allocate_retention_offers(customers, budget=1000.0, save_rate=0.35, offer_cost=25.0)
        assert set(unlimited["selected_customer_ids"]) == {"MED_RISK_HIGH_LTV", "HIGH_RISK_MID_LTV"}, (
            "Negative expected-value customers must never be selected."
        )
        assert unlimited["total_cost"] == 50.0, "Total cost should equal 50.0."
        assert abs(unlimited["total_expected_net_value"] - 282.5) < 1e-4, "Expected total net value is 282.5."

        # Tight budget picks highest EV first
        tight = allocate_retention_offers(customers, budget=25.0, save_rate=0.35, offer_cost=25.0)
        assert tight["selected_customer_ids"] == ["MED_RISK_HIGH_LTV"], (
            "Under tight budget, pick the customer with highest expected net value."
        )

        # Spend_30d fallback test
        fallback = allocate_retention_offers(
            [{"customer_id": "FB1", "p_churn": 0.6, "spend_30d": 100.0}],
            budget=50.0,
            save_rate=0.35,
            offer_cost=25.0,
            ltv_months=6.0,
        )
        assert fallback["targeted_count"] == 1 and fallback["total_expected_net_value"] > 0

        zero = allocate_retention_offers(customers, budget=0.0)
        assert zero["targeted_count"] == 0 and zero["total_cost"] == 0.0
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Retention allocation validation failed: {exc}") from exc

    return "Great! Positive-EV budget optimization verified."
