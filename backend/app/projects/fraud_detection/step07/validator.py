def validate(namespace):
    import numpy as np
    from sklearn.pipeline import Pipeline

    load_transactions = namespace.get("load_transactions")
    split_transactions = namespace.get("split_transactions")
    train_and_compare_ensembles = namespace.get("train_and_compare_ensembles")
    assert callable(train_and_compare_ensembles), "Define 'train_and_compare_ensembles'."

    try:
        rows = load_transactions()
        X_train, X_test, y_train, y_test = split_transactions(rows)
        summary = train_and_compare_ensembles(X_train, y_train, X_test, y_test, random_state=42)
        for key in ("ranked_models", "best_model_name", "best_pipeline", "pipelines"):
            assert key in summary, f"Missing '{key}' in train_and_compare_ensembles output."

        ranked = summary["ranked_models"]
        assert len(ranked) == 3, "ranked_models must contain all 3 models."
        by_name = {m["model"]: m for m in ranked}
        for name in ("logistic_balanced", "random_forest", "hist_gradient_boosting"):
            assert name in by_name, f"Missing '{name}' in ranked_models."

        pr_aucs = [m["pr_auc"] for m in ranked]
        assert pr_aucs == sorted(pr_aucs, reverse=True), "ranked_models must be sorted descending by pr_auc."

        lr_ap = by_name["logistic_balanced"]["pr_auc"]
        rf_ap = by_name["random_forest"]["pr_auc"]
        hgb_ap = by_name["hist_gradient_boosting"]["pr_auc"]
        assert rf_ap > lr_ap + 0.20 and hgb_ap > lr_ap + 0.20, (
            f"Tree ensembles ({rf_ap}, {hgb_ap}) must outperform linear baseline ({lr_ap}) on non-linear fraud."
        )
        assert summary["best_model_name"] in {"random_forest", "hist_gradient_boosting"}, (
            "best_model_name must be one of the tree ensembles."
        )
        assert summary["best_model_name"] == ranked[0]["model"], "best_model_name must match top ranked model."

        best_pipe = summary["best_pipeline"]
        assert isinstance(best_pipe, Pipeline), "best_pipeline must be an sklearn Pipeline."
        probs = best_pipe.predict_proba(X_test)[:, 1]
        assert np.all((probs >= 0.0) & (probs <= 1.0)), "best_pipeline probabilities must lie in [0, 1]."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Step 07 validation failed: {exc}") from exc

    return "Impressive! Random Forest and HistGradientBoosting captured non-linear fraud interactions far better than linear models."
