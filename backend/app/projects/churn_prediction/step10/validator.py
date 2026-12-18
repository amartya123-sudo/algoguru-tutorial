def validate(namespace):
    ChurnMonitorPipeline = namespace.get("ChurnMonitorPipeline")
    load_snapshots = namespace.get("load_snapshots")
    assert ChurnMonitorPipeline is not None, "Define a class named 'ChurnMonitorPipeline'."
    assert callable(load_snapshots), "Keep load_snapshots helper."

    try:
        snapshots = load_snapshots("churn_snapshots.csv")
        prod_batch = load_snapshots("prod_batch.csv")

        pipeline = ChurnMonitorPipeline(cutoff_month="2026-08", calibration_method="isotonic", random_state=42)
        unfitted_failed = False
        try:
            pipeline.score_and_monitor(prod_batch)
        except Exception:
            unfitted_failed = True
        assert unfitted_failed, "score_and_monitor() must raise an error if called before fit()."

        fit_res = pipeline.fit(snapshots)
        assert fit_res.get("train_size", 0) > 700 and fit_res.get("val_size", 0) > 200, "Unexpected temporal split sizes."
        assert fit_res.get("val_roc_auc", 0.0) > 0.72, "Holdout val_roc_auc must exceed 0.72."
        assert fit_res.get("val_brier_score", 1.0) < 0.20, "Holdout val_brier_score must be below 0.20."
        assert set(fit_res.get("tier_audit", {}).keys()) == {"starter", "pro", "enterprise"}, (
            "tier_audit must cover starter, pro, and enterprise cohorts."
        )

        # Drifted production batch
        prod_res = pipeline.score_and_monitor(prod_batch, offer_budget=1500.0)
        assert prod_res.get("scored_count") == len(prod_batch), "scored_count must equal len(prod_batch)."
        assert 0.0 < prod_res.get("mean_predicted_churn", 0.0) < 1.0
        offer_plan = prod_res.get("offer_plan", {})
        assert offer_plan.get("total_cost", 1e9) <= 1500.0, "Offer cost must stay within budget."
        assert offer_plan.get("total_expected_net_value", 0.0) > 0.0, "Expected retained value must be positive."
        assert prod_res.get("drift_status") == "drift_detected", "prod_batch.csv must trigger drift_detected."
        assert prod_res.get("retrain_recommended") is True, "Drifted batch must recommend retraining."

        # In-distribution reference slice must NOT trigger retrain_recommended
        train_slice = [r for r in snapshots if r["snapshot_month"] < "2026-08"]
        stable_res = pipeline.score_and_monitor(train_slice, offer_budget=1000.0)
        assert stable_res.get("drift_status") == "stable", "Training cohort slice must report drift_status='stable'."
        assert stable_res.get("retrain_recommended") is False, "Stable batch must not recommend retraining."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"End-to-end ChurnMonitorPipeline failed: {exc}") from exc

    return "Congratulations! End-to-End Churn Calibration & Drift Monitoring Pipeline verified."
