def validate(namespace):
    oof_target_encode = namespace.get("oof_target_encode")
    load_snapshots = namespace.get("load_snapshots")
    temporal_split = namespace.get("temporal_split")
    assert callable(oof_target_encode), "Define a function named 'oof_target_encode'."

    try:
        train_syn = [
            {"plan_tier": "starter", "churned": 1},
            {"plan_tier": "starter", "churned": 1},
            {"plan_tier": "starter", "churned": 0},
            {"plan_tier": "starter", "churned": 1},
            {"plan_tier": "pro", "churned": 0},
            {"plan_tier": "pro", "churned": 0},
            {"plan_tier": "pro", "churned": 0},
            {"plan_tier": "pro", "churned": 1},
            {"plan_tier": "enterprise", "churned": 0},
            {"plan_tier": "enterprise", "churned": 0},
        ]
        # Notice test_syn omits 'churned' completely to verify no test target leakage!
        test_syn = [
            {"plan_tier": "starter"},
            {"plan_tier": "pro"},
            {"plan_tier": "unseen_vip"},
        ]
        tr_enc, te_enc = oof_target_encode(train_syn, test_syn, n_splits=2, smoothing=2.0)
        assert len(tr_enc) == len(train_syn) and len(te_enc) == len(test_syn), "Encoded lengths must match input lengths."
        assert te_enc[0] > te_enc[1], "Higher-churn category ('starter') must have higher encoded score than 'pro'."
        expected_global_mean = 0.4
        assert abs(te_enc[2] - expected_global_mean) < 1e-4, "Unseen categories in test must fall back to full train global mean."

        # Out-of-fold values must differ from full-train encoding te_enc[0]
        assert any(abs(tr_enc[i] - te_enc[0]) > 1e-4 for i in range(4)), (
            "Out-of-fold encoding must exclude each row's own fold rather than leaking full-train means."
        )

        if callable(load_snapshots) and callable(temporal_split):
            tr, te = temporal_split(load_snapshots())
            tr_real, te_real = oof_target_encode(tr, te)
            assert len(tr_real) == len(tr) and len(te_real) == len(te)
            assert all(0.0 < v < 1.0 for v in tr_real) and all(0.0 < v < 1.0 for v in te_real)
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"OOF target encoding failed: {exc}") from exc

    return "Awesome! Smoothed out-of-fold target encoding verified without leakage."
