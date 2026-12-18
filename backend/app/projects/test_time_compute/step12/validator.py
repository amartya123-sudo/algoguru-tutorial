def validate(namespace):
    benchmark_compute_scaling = namespace.get("benchmark_compute_scaling")
    load_problems = namespace.get("load_problems")
    assert callable(benchmark_compute_scaling), "Define 'benchmark_compute_scaling'."

    try:
        report = benchmark_compute_scaling(budgets=(1, 4, 8, 16), seed=42)
        assert isinstance(report, dict), "benchmark_compute_scaling must return a dict."
        assert report.get("budgets") == [1, 4, 8, 16], f"Expected budgets [1, 4, 8, 16], got {report.get('budgets')}."
        assert report.get("num_problems") == 24

        greedy = float(report["greedy_cot_pass_at_1"])
        curves = report["scaling_curves"]
        for method in ("majority_vote", "prm_best_of_n", "beam_search", "mcts"):
            assert method in curves, f"Missing scaling curve for '{method}'."
            for n in (1, 4, 8, 16):
                val = float(curves[method][n])
                assert 0.0 <= val <= 1.0, f"Invalid Pass@1 {val} for {method} at N={n}."

        # Verify Pass@1 climbs across compute budgets N=1 -> 16
        assert curves["prm_best_of_n"][16] > curves["prm_best_of_n"][1] + 0.2, (
            f"PRM Best-of-N must climb strongly across budgets: {curves['prm_best_of_n']}."
        )
        assert curves["beam_search"][16] > curves["beam_search"][1] + 0.15, (
            f"Beam Search must climb across budgets: {curves['beam_search']}."
        )
        assert curves["mcts"][16] > curves["mcts"][1] + 0.2, (
            f"MCTS must climb strongly across budgets: {curves['mcts']}."
        )

        # Verify PRM & MCTS outperform Greedy CoT & Majority Vote
        assert curves["prm_best_of_n"][16] > greedy and curves["prm_best_of_n"][16] > curves["majority_vote"][16], (
            f"PRM Best-of-N@16 ({curves['prm_best_of_n'][16]}) must outperform Greedy ({greedy}) and Majority Vote@16 ({curves['majority_vote'][16]})."
        )
        assert curves["mcts"][16] >= 0.85 and curves["mcts"][16] > curves["majority_vote"][16] and curves["mcts"][16] > greedy, (
            f"MCTS@16 ({curves['mcts'][16]}) must outperform Greedy ({greedy}) and Majority Vote@16 ({curves['majority_vote'][16]})."
        )

        # Anti-cheat: subset run must yield matching subset problem count
        sub_problems = load_problems()[:8]
        sub_report = benchmark_compute_scaling(problems=sub_problems, budgets=(1, 4, 8, 16), seed=42)
        assert sub_report["num_problems"] == 8
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Compute scaling benchmark validation failed: {exc}") from exc

    return "Congratulations! Test-time compute scaling laws verified: MCTS & PRM climb sharply across N=1..16."
