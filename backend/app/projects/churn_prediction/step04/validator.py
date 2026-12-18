def validate(namespace):
    run_stratified_cv = namespace.get("run_stratified_cv")
    load_snapshots = namespace.get("load_snapshots")
    build_feature_matrix = namespace.get("build_feature_matrix")
    assert callable(run_stratified_cv), "Define a function named 'run_stratified_cv'."
    assert callable(load_snapshots) and callable(build_feature_matrix), "Keep data loading helpers."

    try:
        train_rows = [r for r in load_snapshots() if r["snapshot_month"] < "2026-08"]
        X_train, y_train = build_feature_matrix(train_rows)
        rep1 = run_stratified_cv(X_train, y_train, n_splits=5, random_state=42)
        rep2 = run_stratified_cv(X_train, y_train, n_splits=5, random_state=42)

        assert len(rep1.get("fold_roc_auc", [])) == 5, "Must return 5 fold ROC-AUC scores."
        assert len(rep1.get("fold_log_loss", [])) == 5, "Must return 5 fold log-loss scores."
        assert rep1.get("mean_roc_auc", 0.0) > 0.72, "mean_roc_auc must exceed 0.72 on training cohort."
        assert 0.0 < rep1.get("mean_log_loss", 10.0) < 0.70, "mean_log_loss must be below 0.70."
        assert rep1 == rep2, "Stratified CV must be deterministic with fixed random_state."

        pos_rates = rep1.get("fold_pos_rate", [])
        if pos_rates:
            assert (max(pos_rates) - min(pos_rates)) < 0.03, "StratifiedKFold must preserve positive rate across folds."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Stratified CV validation failed: {exc}") from exc

    return "Great! Stratified K-Fold CV metrics and stratification verified."
