def validate(namespace):
    from sklearn.metrics import average_precision_score

    load_transactions = namespace.get("load_transactions")
    split_transactions = namespace.get("split_transactions")
    train_baseline_pipeline = namespace.get("train_baseline_pipeline")
    evaluate_fraud_predictions = namespace.get("evaluate_fraud_predictions")
    assert callable(evaluate_fraud_predictions), "Define 'evaluate_fraud_predictions'."

    try:
        # Deterministic synthetic confusion matrix check
        y_true = [0, 0, 0, 1, 1]
        y_prob = [0.1, 0.2, 0.8, 0.9, 0.4]
        res = evaluate_fraud_predictions(y_true, y_prob, threshold=0.5)
        assert res["tp"] == 1 and res["fp"] == 1 and res["fn"] == 1 and res["tn"] == 2, (
            f"Incorrect confusion matrix counts: {res}"
        )
        assert abs(float(res["precision"]) - 0.5) < 1e-4, "Precision must be 0.5."
        assert abs(float(res["recall"]) - 0.5) < 1e-4, "Recall must be 0.5."
        assert abs(float(res["f1"]) - 0.5) < 1e-4, "F1 must be 0.5."
        expected_ap = float(average_precision_score(y_true, y_prob))
        assert abs(float(res["pr_auc"]) - expected_ap) < 1e-3, "pr_auc must use average_precision_score."

        # Edge case: zero positive predictions must safely yield 0.0 precision/recall/f1
        zero_pred = evaluate_fraud_predictions(y_true, y_prob, threshold=0.99)
        assert zero_pred["tp"] == 0 and zero_pred["fp"] == 0, "Expected 0 positive predictions at threshold=0.99."
        assert zero_pred["precision"] == 0.0 and zero_pred["recall"] == 0.0 and zero_pred["f1"] == 0.0, (
            "Zero positive predictions must safely return 0.0 precision/recall/f1."
        )

        # Invalid inputs must raise ValueError
        bad_rejected = False
        try:
            evaluate_fraud_predictions([0, 1], [0.5], threshold=0.5)
        except Exception:
            bad_rejected = True
        assert bad_rejected, "Mismatched y_true/y_prob lengths must raise an error."

        bad_thr_rejected = False
        try:
            evaluate_fraud_predictions(y_true, y_prob, threshold=1.5)
        except Exception:
            bad_thr_rejected = True
        assert bad_thr_rejected, "Threshold outside [0, 1] must raise an error."

        # Full baseline dataset check
        rows = load_transactions()
        X_train, X_test, y_train, y_test = split_transactions(rows)
        probs = train_baseline_pipeline(X_train, y_train, X_test)
        full = evaluate_fraud_predictions(y_test, probs, threshold=0.5)
        assert full["tp"] + full["fp"] + full["fn"] + full["tn"] == len(y_test), "Confusion matrix must sum to len(y_test)."
        assert full["pr_auc"] > 0.35, "Expected PR-AUC > 0.35 on baseline model."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Step 05 validation failed: {exc}") from exc

    return "Spot on! PR-AUC, F1, and confusion matrix counts expose the baseline recall gap."
