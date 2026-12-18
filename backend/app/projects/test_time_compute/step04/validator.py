def validate(namespace):
    solve_majority_vote = namespace.get("solve_majority_vote")
    load_problems = namespace.get("load_problems")
    load_sample_trajectories = namespace.get("load_sample_trajectories")
    assert callable(solve_majority_vote), "Define 'solve_majority_vote'."

    try:
        # Anti-cheat: 5 wrong traces with answer 15 vs 3 valid traces with answer 14 (target=14).
        # Unsupervised majority voting MUST pick 15, proving it does not peek at target!
        trap_problem = {"problem_id": "trap", "pool": [3, 10, 12], "target": 14, "max_depth": 2}
        wrong_traces = [{"trace": ["12 + 3 = 15", "15 - 10 = 5"], "final_answer": 15} for _ in range(5)]
        right_traces = [{"trace": ["12 // 3 = 4", "4 + 10 = 14"], "final_answer": 14} for _ in range(3)]
        res_trap = solve_majority_vote(
            trap_problem,
            num_samples=8,
            precomputed_trajectories=wrong_traces + right_traces,
        )
        assert res_trap["winning_answer"] == 15, (
            f"Majority vote must select the mode (15), not peek at target (14); got {res_trap['winning_answer']}."
        )
        assert abs(res_trap["consensus_ratio"] - 5 / 8) < 1e-6
        assert res_trap["is_correct"] is False

        # Valid consensus case
        res_win = solve_majority_vote(
            trap_problem,
            num_samples=8,
            precomputed_trajectories=right_traces + right_traces[:2] + wrong_traces[:3],
        )
        assert res_win["winning_answer"] == 14
        assert res_win["is_correct"] is True
        assert abs(res_win["consensus_ratio"] - 5 / 8) < 1e-6

        # Live rollout determinism check
        if callable(load_problems):
            p1 = load_problems()[1]
            r1 = solve_majority_vote(p1, num_samples=8, temperature=0.55, seed=42)
            r2 = solve_majority_vote(p1, num_samples=8, temperature=0.55, seed=42)
            assert r1["winning_answer"] == r2["winning_answer"]
            assert sum(r1["vote_counts"].values()) == 8

        # Bundled step04 sample trajectories check
        if callable(load_sample_trajectories):
            samples = load_sample_trajectories("step04")
            solved = sum(
                1
                for item in samples
                if solve_majority_vote(item, num_samples=8, precomputed_trajectories=item["trajectories"])["is_correct"]
            )
            assert solved >= 2, f"Expected >= 2/4 consensus wins on step04 samples, got {solved}."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Majority vote validation failed: {exc}") from exc

    return "Verified! Majority voting implements self-consistency without target leakage and reveals trap limits."
