def validate(namespace):
    load_transactions = namespace.get("load_transactions")
    split_transactions = namespace.get("split_transactions")
    train_fraud_model = namespace.get("train_fraud_model")
    audit_model_signals = namespace.get("audit_model_signals")
    FEATURE_COLUMNS = namespace.get("FEATURE_COLUMNS")
    assert callable(audit_model_signals), "Define 'audit_model_signals'."

    try:
        rows = load_transactions()
        X_train, X_test, y_train, y_test = split_transactions(rows)
        model = train_fraud_model(X_train, y_train, random_state=42)
        audit = audit_model_signals(
            model, X_test, y_test, FEATURE_COLUMNS, threshold=0.20, n_repeats=5, random_state=42
        )

        for key in ("top_features", "feature_importances", "channel_audit"):
            assert key in audit, f"Missing '{key}' in audit_model_signals output."

        imps = audit["feature_importances"]
        assert len(imps) == 7, f"Expected 7 feature importances, got {len(imps)}."
        means = [item["importance_mean"] for item in imps]
        assert means == sorted(means, reverse=True), "feature_importances must be sorted descending."
        assert means[0] > 0.05, f"Top feature importance unexpectedly small ({means[0]})."
        feat_names = {item["feature"] for item in imps}
        assert "chargeback_status" not in feat_names and "transaction_id" not in feat_names, (
            "Leakage columns must never appear in feature_importances."
        )
        assert audit["top_features"] == [item["feature"] for item in imps[:3]], (
            "top_features must match the top 3 feature_importances."
        )

        ch_audit = audit["channel_audit"]
        assert set(ch_audit.keys()) == {"atm", "mobile", "online", "pos"}, (
            f"Expected all 4 channels in channel_audit, got {set(ch_audit.keys())}."
        )
        assert sum(v["total"] for v in ch_audit.values()) == len(y_test), (
            "channel_audit totals must sum to len(y_test)."
        )
        assert sum(v["fraud_count"] for v in ch_audit.values()) == int(y_test.sum()), (
            "channel_audit fraud_count must sum to total test frauds."
        )
        assert all(v["recall"] >= 0.5 for v in ch_audit.values()), (
            f"Expected strong segment recall across all channels at threshold=0.20, got {ch_audit}."
        )
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Step 09 validation failed: {exc}") from exc

    return "Excellent! Permutation importance and per-channel segment recall verified."
