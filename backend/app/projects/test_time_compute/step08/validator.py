import math


def validate(namespace):
    score_trajectory = namespace.get("score_trajectory")
    solve_prm_best_of_n = namespace.get("solve_prm_best_of_n")
    train_reference_prm = namespace.get("train_reference_prm")
    load_sample_trajectories = namespace.get("load_sample_trajectories")
    assert callable(score_trajectory), "Define 'score_trajectory'."
    assert callable(solve_prm_best_of_n), "Define 'solve_prm_best_of_n'."

    try:
        assert math.isclose(score_trajectory([0.95, 0.20, 0.90], "min"), 0.20, abs_tol=1e-6)
        assert math.isclose(score_trajectory([0.80, 0.50], "prod"), 0.40, abs_tol=1e-6)
        assert math.isclose(score_trajectory([0.90, 0.30], "mean"), 0.60, abs_tol=1e-6)
        assert math.isclose(score_trajectory([0.90, 0.30], "last"), 0.30, abs_tol=1e-6)

        for bad_args in (([], "min"), ([0.5], "unknown")):
            try:
                score_trajectory(*bad_args)
            except ValueError:
                pass
            else:
                raise AssertionError(f"Expected ValueError for score_trajectory{bad_args}.")

        prm = train_reference_prm()

        # Verify PRM Best-of-N reranks valid trace above subtle dead-end & forged traces
        prob = {"problem_id": "custom", "pool": [3, 10, 12], "target": 14, "max_depth": 2}
        custom_cands = [
            {"trace": ["12 + 3 = 15", "15 - 10 = 5"], "final_answer": 5},       # dead-end miss
            {"trace": ["12 + 3 = 14"], "final_answer": 14},                      # forged arithmetic!
            {"trace": ["12 // 3 = 4", "4 + 10 = 14"], "final_answer": 14},       # valid solution
        ]
        res_custom = solve_prm_best_of_n(prob, prm, candidate_trajectories=custom_cands, num_samples=3, agg_method="min")
        assert res_custom["is_correct"] is True, (
            f"PRM Best-of-N must select valid trace over forged/wrong traces; got {res_custom}."
        )
        assert res_custom["selected_trace"] == ["12 // 3 = 4", "4 + 10 = 14"]
        assert res_custom["candidate_scores"][2] > res_custom["candidate_scores"][1]
        assert res_custom["candidate_scores"][2] > res_custom["candidate_scores"][0]

        # Bundled step08 benchmark (where Majority Vote fails on trap problems like ttc-01)
        if callable(load_sample_trajectories):
            samples = load_sample_trajectories("step08")
            solved = sum(
                1
                for item in samples
                if solve_prm_best_of_n(item, prm, candidate_trajectories=item["trajectories"], num_samples=8)["is_correct"]
            )
            assert solved >= 5, f"Expected PRM Best-of-8 to solve >= 5/6 step08 problems, got {solved}."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"PRM Best-of-N validation failed: {exc}") from exc

    return "Great! Trajectory aggregation and PRM Best-of-N filter out subtle reasoning errors cleanly."
