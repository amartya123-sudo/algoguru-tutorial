def validate(namespace):
    import math

    engineer_rfm_features = namespace.get("engineer_rfm_features")
    load_snapshots = namespace.get("load_snapshots")
    assert callable(engineer_rfm_features), "Define a function named 'engineer_rfm_features'."

    try:
        edge_input = [
            {
                "customer_id": "T-1",
                "snapshot_month": "2026-01",
                "plan_tier": "starter",
                "tenure_months": 0,
                "days_since_last_login": 15,
                "spend_30d": 0.0,
                "spend_prev_30d": 0.0,
                "support_tickets_30d": 0,
                "support_tickets_90d": 0,
            },
            {
                "customer_id": "T-2",
                "snapshot_month": "2026-01",
                "plan_tier": "pro",
                "tenure_months": 5,
                "days_since_last_login": 30,
                "spend_30d": 50.0,
                "spend_prev_30d": 100.0,
                "support_tickets_30d": 5,
                "support_tickets_90d": 6,
            },
        ]
        snapshot_before = dict(edge_input[0])
        out = engineer_rfm_features(edge_input)
        assert edge_input[0] == snapshot_before, "engineer_rfm_features must not mutate input dictionaries in place."
        assert len(out) == 2, "Output length must match input records."
        assert abs(out[0]["spend_delta_ratio"] - 0.0) < 1e-6, "Zero spend_prev_30d must safely return 0.0 spend_delta_ratio."
        assert abs(out[0]["ticket_velocity"] - 1.0) < 1e-6, "Zero tickets must yield Laplace-smoothed ticket_velocity=1.0."
        assert abs(out[0]["recency_risk"] - 15.0) < 1e-6, "tenure_months=0 must compute days/(0+1)=15.0."

        assert abs(out[1]["spend_delta_ratio"] - (-0.5)) < 1e-6, "Expected spend_delta_ratio=-0.5."
        assert abs(out[1]["ticket_velocity"] - 2.0) < 1e-6, "Expected ticket_velocity=2.0."
        assert abs(out[1]["recency_risk"] - 5.0) < 1e-6, "Expected recency_risk=5.0."

        if callable(load_snapshots):
            real_out = engineer_rfm_features(load_snapshots())
            assert len(real_out) >= 900, "Must process full snapshot dataset."
            for r in real_out[:20]:
                for k in ("spend_delta_ratio", "ticket_velocity", "recency_risk"):
                    assert math.isfinite(r[k]), f"{k} must be finite."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"RFM feature engineering failed: {exc}") from exc

    return "Nice! Behavioral RFM and velocity features computed cleanly."
