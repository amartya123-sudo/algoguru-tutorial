def validate(namespace):
    load_transactions = namespace.get("load_transactions")
    FraudDetector = namespace.get("FraudDetector")
    assert FraudDetector is not None, "Define a class named 'FraudDetector'."

    try:
        unfitted = FraudDetector()
        unfitted_rejected = False
        try:
            unfitted.score_transaction({"amount": 10.0})
        except Exception:
            unfitted_rejected = True
        assert unfitted_rejected, "score_transaction() must fail if called before fit()."

        detector = FraudDetector().fit(load_transactions())
        assert detector.threshold is not None and 0.0 < float(detector.threshold) < 0.5, (
            f"Calibrated cost-optimal threshold should lie in (0, 0.5), got {detector.threshold}."
        )

        risky_tx = {
            "amount": 420.0,
            "hour_of_day": 2,
            "tx_count_24h": 10,
            "distance_from_home_km": 240.0,
            "account_age_days": 45,
            "merchant_category": "electronics",
            "channel": "online",
        }
        risky_res = detector.score_transaction(risky_tx)
        for key in ("fraud_probability", "decision", "risk_tier"):
            assert key in risky_res, f"Missing '{key}' in score_transaction output."
        assert risky_res["decision"] == 1, f"Expected decision=1 on high-risk fraud pattern, got {risky_res}."
        assert risky_res["risk_tier"] in {"medium", "high"}, (
            f"Expected 'medium' or 'high' risk_tier for flagged fraud, got {risky_res}."
        )

        safe_tx = {
            "amount": 28.5,
            "hour_of_day": 14,
            "tx_count_24h": 1,
            "distance_from_home_km": 2.3,
            "account_age_days": 950,
            "merchant_category": "grocery",
            "channel": "pos",
        }
        safe_res = detector.score_transaction(safe_tx)
        assert safe_res["decision"] == 0, f"Expected decision=0 on safe transaction, got {safe_res}."
        assert safe_res["risk_tier"] == "low", f"Expected risk_tier='low', got {safe_res}."

        # Leakage immunity check: extra leakage fields must have zero effect on scoring
        safe_with_leak = {
            **safe_tx,
            "transaction_id": "TX-99999",
            "chargeback_status": "confirmed_fraud",
            "is_fraud": 1,
        }
        leak_res = detector.score_transaction(safe_with_leak)
        assert abs(float(leak_res["fraud_probability"]) - float(safe_res["fraud_probability"])) < 1e-9, (
            "score_transaction must ignore leakage/extra keys like chargeback_status!"
        )

        # Unseen category resilience
        unseen_tx = {**safe_tx, "merchant_category": "space_tourism", "channel": "satellite"}
        unseen_res = detector.score_transaction(unseen_tx)
        assert 0.0 <= float(unseen_res["fraud_probability"]) <= 1.0, (
            "score_transaction must handle unseen categories gracefully."
        )

        # Missing required feature check
        missing_rejected = False
        try:
            detector.score_transaction({"amount": 50.0})
        except Exception:
            missing_rejected = True
        assert missing_rejected, "score_transaction must raise an error when required features are missing."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Step 10 validation failed: {exc}") from exc

    return "Congratulations! Your production FraudDetector contract is calibrated, leakage-free, and verified."
