def validate(namespace):
    calibrate_threshold = namespace.get("calibrate_threshold")
    assert callable(calibrate_threshold), "Define a function named 'calibrate_threshold'."

    try:
        # 1. Separable case: optimal midpoint should lie cleanly in the margin
        res_sep = calibrate_threshold(
            [0.01, 0.02, 0.03, 0.15, 0.22, 0.30],
            [0, 0, 0, 1, 1, 1],
        )
        assert isinstance(res_sep, dict), "calibrate_threshold must return a dictionary."
        for key in ("threshold", "precision", "recall", "f1"):
            assert key in res_sep, f"Result missing required key '{key}'."
        assert 0.03 < res_sep["threshold"] < 0.15, (
            f"Expected threshold in (0.03, 0.15), got {res_sep['threshold']}."
        )
        assert abs(res_sep["f1"] - 1.0) < 1e-6, "Separable scores must yield F1 = 1.0."
        assert abs(res_sep["precision"] - 1.0) < 1e-6 and abs(res_sep["recall"] - 1.0) < 1e-6

        # 2. Overlapping case: scores=[0.1, 0.4, 0.35, 0.8], labels=[0, 0, 1, 1]
        # Optimal threshold in (0.1, 0.35) -> predicts [0, 1, 1, 1] -> TP=2, FP=1, FN=0 -> P=2/3, R=1, F1=0.8
        # or threshold in (0.4, 0.8) -> predicts [0, 0, 0, 1] -> TP=1, FP=0, FN=1 -> P=1, R=0.5, F1=2/3
        res_ov = calibrate_threshold([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1])
        assert abs(res_ov["f1"] - 0.8) < 1e-6, f"Expected optimal F1 = 0.8 on overlapping case, got {res_ov['f1']}."
        assert abs(res_ov["precision"] - (2.0 / 3.0)) < 1e-6
        assert abs(res_ov["recall"] - 1.0) < 1e-6

        bad_input_rejected = False
        try:
            calibrate_threshold([0.1, 0.2], [0])
        except Exception:
            bad_input_rejected = True
        assert bad_input_rejected, "Mismatched scores/labels lengths must raise an error."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Threshold calibration validation failed: {exc}") from exc

    return "Great! F1-optimal anomaly threshold calibration verified."
