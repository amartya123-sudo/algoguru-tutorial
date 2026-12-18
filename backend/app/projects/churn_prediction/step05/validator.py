def validate(namespace):
    from sklearn.metrics import roc_auc_score

    tune_churn_model = namespace.get("tune_churn_model")
    load_snapshots = namespace.get("load_snapshots")
    build_feature_matrix = namespace.get("build_feature_matrix")
    assert callable(tune_churn_model), "Define a function named 'tune_churn_model'."
    assert callable(load_snapshots) and callable(build_feature_matrix), "Keep data loading helpers."

    try:
        rows = load_snapshots()
        train_rows = [r for r in rows if r["snapshot_month"] < "2026-08"]
        test_rows = [r for r in rows if r["snapshot_month"] >= "2026-08"]
        X_tr, y_tr = build_feature_matrix(train_rows)
        X_te, y_te = build_feature_matrix(test_rows)

        res1 = tune_churn_model(X_tr, y_tr, n_splits=3, random_state=42)
        res2 = tune_churn_model(X_tr, y_tr, n_splits=3, random_state=42)

        assert res1.get("best_estimator") is not None and hasattr(res1["best_estimator"], "predict_proba"), (
            "Must return fitted best_estimator with predict_proba()."
        )
        assert isinstance(res1.get("best_params"), dict) and len(res1["best_params"]) > 0, "Must return best_params dict."
        assert res1.get("best_cv_roc_auc", 0.0) > 0.72, "best_cv_roc_auc must exceed 0.72."
        assert res1["best_params"] == res2["best_params"], "Tuning must be deterministic for fixed random_state."
        assert abs(res1["best_cv_roc_auc"] - res2["best_cv_roc_auc"]) < 1e-6, "CV score must be deterministic."

        test_auc = roc_auc_score(y_te, res1["best_estimator"].predict_proba(X_te)[:, 1])
        assert test_auc > 0.72, f"Tuned estimator test ROC-AUC too low: {test_auc:.4f}"
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Hyperparameter tuning validation failed: {exc}") from exc

    return "Excellent! Deterministic RandomizedSearchCV tuning verified."
