def validate(namespace):
    load_transactions = namespace.get("load_transactions")
    audit_imbalance = namespace.get("audit_imbalance")
    assert callable(load_transactions), "Define a function named 'load_transactions'."
    assert callable(audit_imbalance), "Define a function named 'audit_imbalance'."

    try:
        rows = load_transactions()
        assert isinstance(rows, list) and len(rows) == 1200, "load_transactions() must return 1200 rows."
        sample = rows[0]
        assert isinstance(sample, dict), "Each loaded row must be a dictionary."
        for col in ("transaction_id", "amount", "hour_of_day", "tx_count_24h", "distance_from_home_km", "account_age_days", "merchant_category", "channel", "chargeback_status", "is_fraud"):
            assert col in sample, f"Missing expected column '{col}'."
        assert isinstance(sample["amount"], float), "Column 'amount' must be parsed as float."
        assert isinstance(sample["is_fraud"], int), "Column 'is_fraud' must be parsed as int."

        report = audit_imbalance(rows)
        assert report["total_rows"] == 1200, "total_rows must be 1200."
        assert report["fraud_count"] == 42, "fraud_count must be 42."
        assert report["legit_count"] == 1158, "legit_count must be 1158."
        assert abs(float(report["fraud_rate"]) - 0.035) < 1e-4, "fraud_rate must be ~0.035."
        assert report["total_nulls"] == 0, "transactions.csv should have total_nulls == 0."
        assert abs(float(report["naive_accuracy"]) - 0.965) < 1e-4, "naive_accuracy must be ~0.965."
        assert float(report["naive_fraud_recall"]) == 0.0, "Majority-class baseline catches 0% of fraud (naive_fraud_recall == 0.0)."

        # Edge cases: empty input and missing-value detection
        empty_rejected = False
        try:
            audit_imbalance([])
        except Exception:
            empty_rejected = True
        assert empty_rejected, "audit_imbalance([]) must raise an error on empty input."

        synthetic = [
            {"amount": None, "channel": "online", "is_fraud": 0},
            {"amount": 42.0, "channel": "", "is_fraud": 1},
        ]
        synth_report = audit_imbalance(synthetic)
        assert synth_report["null_counts"]["amount"] == 1, "null_counts must count None values."
        assert synth_report["null_counts"]["channel"] == 1, "null_counts must count empty string values."
        assert synth_report["total_nulls"] == 2, "total_nulls must sum missing values across columns."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Step 01 validation failed: {exc}") from exc

    return "Great! Dataset profiling exposed the 3.5% fraud rate and the 96.5% naive accuracy trap."
