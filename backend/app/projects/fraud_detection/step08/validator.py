def validate(namespace):
    load_transactions = namespace.get("load_transactions")
    split_transactions = namespace.get("split_transactions")
    train_random_forest_probs = namespace.get("train_random_forest_probs")
    find_optimal_threshold = namespace.get("find_optimal_threshold")
    assert callable(find_optimal_threshold), "Define 'find_optimal_threshold'."

    try:
        # Synthetic asymmetric cost check
        y_true = [0, 0, 0, 1, 1]
        y_prob = [0.05, 0.10, 0.25, 0.30, 0.80]
        synth = find_optimal_threshold(
            y_true, y_prob, review_cost=10.0, fraud_loss=200.0, thresholds=[0.2, 0.3, 0.5]
        )
        assert synth["default_cost"] == 200.0, f"Expected default_cost=200.0 at 0.5, got {synth['default_cost']}."
        assert synth["optimal_threshold"] == 0.3, f"Expected optimal_threshold=0.3, got {synth['optimal_threshold']}."
        assert synth["min_cost"] == 0.0, f"Expected min_cost=0.0 at 0.3, got {synth['min_cost']}."
        assert synth["cost_savings"] == 200.0, "cost_savings must equal default_cost - min_cost."

        # Negative cost rejection
        neg_rejected = False
        try:
            find_optimal_threshold(y_true, y_prob, review_cost=-1.0, fraud_loss=100.0)
        except Exception:
            neg_rejected = True
        assert neg_rejected, "Negative review_cost or fraud_loss must raise an error."

        # Real fraud dataset check
        rows = load_transactions()
        X_train, X_test, y_train, y_test = split_transactions(rows)
        probs = train_random_forest_probs(X_train, y_train, X_test)
        res = find_optimal_threshold(y_test, probs, review_cost=15.0, fraud_loss=250.0)
        assert res["min_cost"] < res["default_cost"], (
            f"Expected cost-tuned threshold to beat default 0.5 ({res['min_cost']} vs {res['default_cost']})."
        )
        assert res["optimal_threshold"] < 0.5, (
            f"Asymmetric fraud loss ($250 vs $15 review) should yield threshold < 0.5, got {res['optimal_threshold']}."
        )
        assert len(res["scan"]) >= 10, "scan should record evaluated thresholds."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Step 08 validation failed: {exc}") from exc

    return "Great! Cost-sensitive threshold optimization beat the 0.5 default and cut expected fraud losses."
