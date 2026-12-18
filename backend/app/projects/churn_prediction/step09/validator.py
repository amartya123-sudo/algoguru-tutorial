def validate(namespace):
    audit_tier_performance = namespace.get("audit_tier_performance")
    load_snapshots = namespace.get("load_snapshots")
    build_feature_matrix = namespace.get("build_feature_matrix")
    assert callable(audit_tier_performance), "Define a function named 'audit_tier_performance'."

    try:
        # Synthetic failure check: enterprise tier systematically under-predicted and low recall
        syn_rows = [
            {"plan_tier": "starter"},
            {"plan_tier": "starter"},
            {"plan_tier": "starter"},
            {"plan_tier": "starter"},
            {"plan_tier": "enterprise"},
            {"plan_tier": "enterprise"},
            {"plan_tier": "enterprise"},
            {"plan_tier": "enterprise"},
        ]
        syn_y = [1, 1, 0, 0, 1, 1, 0, 0]
        syn_p_bad = [0.8, 0.8, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05]
        bad_audit = audit_tier_performance(syn_rows, syn_y, syn_p_bad, threshold=0.5, min_recall=0.5, max_ece=0.15)
        assert bad_audit["audit_passed"] is False, "Collapsed enterprise recall/calibration must fail audit_passed."
        assert abs(bad_audit["segments"]["starter"]["recall"] - 1.0) < 1e-6
        assert abs(bad_audit["segments"]["enterprise"]["recall"] - 0.0) < 1e-6
        assert abs(bad_audit["max_recall_gap"] - 1.0) < 1e-6
        assert bad_audit["max_calibration_error"] > 0.35

        syn_p_good = [0.6, 0.6, 0.1, 0.1, 0.6, 0.6, 0.1, 0.1]
        good_audit = audit_tier_performance(syn_rows, syn_y, syn_p_good, threshold=0.5, min_recall=0.5, max_ece=0.30)
        assert good_audit["audit_passed"] is True, "Well-calibrated high-recall predictions must pass audit."

        if callable(load_snapshots) and callable(build_feature_matrix):
            from sklearn.calibration import CalibratedClassifierCV
            from sklearn.linear_model import LogisticRegression
            from sklearn.model_selection import StratifiedKFold
            from sklearn.pipeline import Pipeline
            from sklearn.preprocessing import StandardScaler

            rows = load_snapshots()
            tr = [r for r in rows if r["snapshot_month"] < "2026-08"]
            va = [r for r in rows if r["snapshot_month"] >= "2026-08"]
            X_tr, y_tr = build_feature_matrix(tr)
            X_va, y_va = build_feature_matrix(va)
            base = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))])
            cal = CalibratedClassifierCV(base, method="isotonic", cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42))
            cal.fit(X_tr, y_tr)
            real_audit = audit_tier_performance(va, y_va, cal.predict_proba(X_va)[:, 1])
            assert set(real_audit["segments"].keys()) == {"starter", "pro", "enterprise"}
            for tier, metrics in real_audit["segments"].items():
                assert 0.0 <= metrics["ece"] <= 1.0, f"Invalid ECE for {tier}."
                assert 0.0 <= metrics["recall"] <= 1.0, f"Invalid recall for {tier}."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Tier audit validation failed: {exc}") from exc

    return "Great! Segment calibration and recall auditing verified."
