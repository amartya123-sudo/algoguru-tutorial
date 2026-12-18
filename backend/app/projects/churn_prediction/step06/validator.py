def validate(namespace):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    calibrate_probabilities = namespace.get("calibrate_probabilities")
    load_snapshots = namespace.get("load_snapshots")
    build_feature_matrix = namespace.get("build_feature_matrix")
    assert callable(calibrate_probabilities), "Define a function named 'calibrate_probabilities'."
    assert callable(load_snapshots) and callable(build_feature_matrix), "Keep data loading helpers."

    try:
        rows = load_snapshots()
        train_rows = [r for r in rows if r["snapshot_month"] < "2026-08"]
        val_rows = [r for r in rows if r["snapshot_month"] >= "2026-08"]
        X_tr, y_tr = build_feature_matrix(train_rows)
        X_va, y_va = build_feature_matrix(val_rows)
        base = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            ]
        )

        for m in ("sigmoid", "isotonic"):
            res = calibrate_probabilities(base, X_tr, y_tr, X_va, y_va, method=m)
            assert res.get("method") == m, f"Expected method={m}."
            assert res.get("calibrated_model") is not None, "Must return calibrated_model."
            assert res["calibrated_brier"] < res["uncalibrated_brier"], (
                f"{m} calibration should lower Brier score ({res['calibrated_brier']} >= {res['uncalibrated_brier']})."
            )
            assert res["brier_improvement"] > 0.0, "brier_improvement must be positive."

        bad_method_rejected = False
        try:
            calibrate_probabilities(base, X_tr, y_tr, X_va, y_va, method="invalid")
        except Exception:
            bad_method_rejected = True
        assert bad_method_rejected, "Unsupported calibration method must raise ValueError."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Calibration validation failed: {exc}") from exc

    return "Great! Sigmoid and isotonic calibration both improve Brier score."
