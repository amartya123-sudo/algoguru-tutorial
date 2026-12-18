def validate(namespace):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    load_transactions = namespace.get("load_transactions")
    split_transactions = namespace.get("split_transactions")
    compare_balanced_logistic = namespace.get("compare_balanced_logistic")
    assert callable(compare_balanced_logistic), "Define 'compare_balanced_logistic'."

    try:
        rows = load_transactions()
        X_train, X_test, y_train, y_test = split_transactions(rows)
        comp = compare_balanced_logistic(X_train, y_train, X_test, y_test, random_state=42)
        for key in ("baseline", "balanced", "recall_delta", "precision_delta", "balanced_pipeline"):
            assert key in comp, f"Missing '{key}' in compare_balanced_logistic output."

        bal_pipe = comp["balanced_pipeline"]
        assert isinstance(bal_pipe, Pipeline), "balanced_pipeline must be a Pipeline."
        clf = bal_pipe.steps[-1][1]
        assert isinstance(clf, LogisticRegression) and clf.class_weight == "balanced", (
            "balanced_pipeline must use LogisticRegression(class_weight='balanced')."
        )

        base_m = comp["baseline"]
        bal_m = comp["balanced"]
        assert bal_m["recall"] > base_m["recall"], (
            f"Balanced recall ({bal_m['recall']}) must exceed unweighted baseline recall ({base_m['recall']})."
        )
        assert bal_m["recall"] >= 0.7, f"Expected balanced recall >= 0.7, got {bal_m['recall']}."
        assert abs(comp["recall_delta"] - round(bal_m["recall"] - base_m["recall"], 4)) < 1e-6, (
            "recall_delta must equal balanced['recall'] - baseline['recall']."
        )
        assert bal_m["precision"] < base_m["precision"], (
            "Class weighting typically trades precision for recall at threshold 0.5."
        )
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Step 06 validation failed: {exc}") from exc

    return "Nice! Class weighting boosted fraud recall substantially while exposing the precision-recall trade-off."
