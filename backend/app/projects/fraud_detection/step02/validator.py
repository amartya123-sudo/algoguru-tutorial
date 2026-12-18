def validate(namespace):
    load_transactions = namespace.get("load_transactions")
    split_transactions = namespace.get("split_transactions")
    assert callable(load_transactions), "Define 'load_transactions'."
    assert callable(split_transactions), "Define 'split_transactions'."

    try:
        rows = load_transactions()
        splits = split_transactions(rows, test_size=0.25, random_state=42)
        for key in ("X_train", "X_test", "y_train", "y_test", "feature_names", "dropped_columns"):
            assert key in splits, f"Missing '{key}' in split_transactions output."

        X_train = splits["X_train"]
        X_test = splits["X_test"]
        y_train = splits["y_train"]
        y_test = splits["y_test"]
        feature_names = splits["feature_names"]
        dropped = set(splits["dropped_columns"])

        assert X_train.shape == (900, 7), f"Expected X_train shape (900, 7), got {X_train.shape}."
        assert X_test.shape == (300, 7), f"Expected X_test shape (300, 7), got {X_test.shape}."
        assert "transaction_id" in dropped and "chargeback_status" in dropped, (
            "dropped_columns must include 'transaction_id' and 'chargeback_status'."
        )
        assert "transaction_id" not in feature_names and "chargeback_status" not in feature_names and "is_fraud" not in feature_names, (
            "feature_names must exclude ID, leakage, and target columns."
        )

        # Ensure leakage values were actually stripped from feature matrices
        for row in X_train[:20]:
            vals = {str(v) for v in row}
            assert not any(v.startswith("TX-") for v in vals), "transaction_id leaked into X_train!"
            assert not ({"confirmed_fraud", "disputed"} & vals), "chargeback_status leaked into X_train!"

        # Ensure stratified split preserved ~3.5% fraud rate in both splits
        train_rate = float(y_train.mean())
        test_rate = float(y_test.mean())
        assert abs(train_rate - test_rate) < 0.005, (
            f"Stratified split failed: train_rate={train_rate:.4f} vs test_rate={test_rate:.4f}."
        )

        # Edge cases: empty rows or invalid test_size
        bad_rejected = False
        try:
            split_transactions([], test_size=0.25)
        except Exception:
            bad_rejected = True
        assert bad_rejected, "split_transactions([]) must raise an error."

        bad_size_rejected = False
        try:
            split_transactions(rows, test_size=1.2)
        except Exception:
            bad_size_rejected = True
        assert bad_size_rejected, "split_transactions must reject invalid test_size values."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Step 02 validation failed: {exc}") from exc

    return "Awesome! Leakage columns dropped and stratified 75/25 split preserved the 3.5% fraud rate."
