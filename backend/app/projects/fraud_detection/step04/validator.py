def validate(namespace):
    import numpy as np
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.pipeline import Pipeline

    load_transactions = namespace.get("load_transactions")
    split_transactions = namespace.get("split_transactions")
    train_baseline_pipeline = namespace.get("train_baseline_pipeline")
    assert callable(train_baseline_pipeline), "Define 'train_baseline_pipeline'."

    try:
        rows = load_transactions()
        X_train, X_test, y_train, y_test = split_transactions(rows)
        out = train_baseline_pipeline(X_train, y_train, X_test, random_state=42)
        for key in ("pipeline", "y_prob", "y_pred"):
            assert key in out, f"Missing '{key}' in train_baseline_pipeline output."

        pipe = out["pipeline"]
        y_prob = np.asarray(out["y_prob"], dtype=float)
        y_pred = np.asarray(out["y_pred"], dtype=int)

        assert isinstance(pipe, Pipeline), "pipeline must be an sklearn.pipeline.Pipeline."
        assert any(isinstance(step, ColumnTransformer) for _, step in pipe.steps), (
            "Pipeline must include a ColumnTransformer preprocessing step."
        )
        assert isinstance(pipe.steps[-1][1], LogisticRegression), (
            "Final Pipeline estimator must be LogisticRegression."
        )
        assert y_prob.shape == (len(y_test),), f"Expected y_prob shape {(len(y_test),)}, got {y_prob.shape}."
        assert np.all((y_prob >= 0.0) & (y_prob <= 1.0)), "Predicted probabilities must lie in [0, 1]."
        assert float(np.std(y_prob)) > 0.01, "Probabilities must not be constant."
        assert np.array_equal(y_pred, (y_prob >= 0.5).astype(int)), "y_pred must match threshold 0.5."

        pr_auc = average_precision_score(y_test, y_prob)
        assert pr_auc > 0.35, f"Baseline PR-AUC unexpectedly low ({pr_auc:.4f}); verify preprocessing and fit."

        # Unseen category inference via full pipeline
        unseen = np.array([[220.0, 2, 8, 150.0, 60, "unknown_merch", "new_channel"]], dtype=object)
        unseen_p = pipe.predict_proba(unseen)[0, 1]
        assert 0.0 <= float(unseen_p) <= 1.0, "Pipeline must score unseen categories cleanly."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Step 04 validation failed: {exc}") from exc

    return "Great! Baseline Logistic Regression Pipeline trained and scored probabilities cleanly."
