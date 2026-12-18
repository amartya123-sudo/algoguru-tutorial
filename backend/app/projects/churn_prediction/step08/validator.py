def validate(namespace):
    detect_feature_drift = namespace.get("detect_feature_drift")
    load_snapshots = namespace.get("load_snapshots")
    assert callable(detect_feature_drift), "Define a function named 'detect_feature_drift'."
    assert callable(load_snapshots), "Keep load_snapshots helper."

    try:
        ref_rows = load_snapshots("churn_snapshots.csv")
        prod_rows = load_snapshots("prod_batch.csv")

        same = detect_feature_drift(ref_rows, ref_rows)
        assert same.get("overall_status") == "stable", "Self-comparison must report overall_status='stable'."
        assert same.get("drifted_features") == [], "Self-comparison must report zero drifted_features."
        for feat, metrics in same["features"].items():
            assert metrics["psi"] < 1e-4, f"Self-comparison PSI for {feat} must be ~0."
            assert metrics["ks_stat"] < 1e-6, f"Self-comparison KS for {feat} must be 0."

        drifted = detect_feature_drift(ref_rows, prod_rows)
        assert drifted.get("overall_status") == "drift_detected", "prod_batch.csv must trigger overall_status='drift_detected'."
        assert "days_since_last_login" in drifted.get("drifted_features", []), (
            "days_since_last_login must be flagged as significantly drifted in prod_batch.csv."
        )
        assert "support_tickets_30d" in drifted.get("drifted_features", []), (
            "support_tickets_30d must be flagged as significantly drifted in prod_batch.csv."
        )
        assert drifted["features"]["tenure_months"]["status"] == "stable", (
            "tenure_months should remain stable in prod_batch.csv."
        )
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Drift detection validation failed: {exc}") from exc

    return "Awesome! PSI and two-sample KS drift monitoring verified."
