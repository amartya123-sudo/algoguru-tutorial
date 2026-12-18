def validate(namespace):
    solve_beam_search = namespace.get("solve_beam_search")
    train_reference_prm = namespace.get("train_reference_prm")
    load_problems = namespace.get("load_problems")
    verify_solution_trace = namespace.get("verify_solution_trace")
    assert callable(solve_beam_search), "Define 'solve_beam_search'."

    try:
        prm = train_reference_prm()
        problems = load_problems()

        # Verify beam width scaling: beam_width=4 solves substantially more than beam_width=1
        solved_w1 = 0
        solved_w4 = 0
        for p in problems:
            r1 = solve_beam_search(p, prm, beam_width=1, branch_factor=6)
            r4 = solve_beam_search(p, prm, beam_width=4, branch_factor=6)
            if r1["is_correct"]:
                assert verify_solution_trace(p["pool"], p["target"], r1["trace"])["is_correct"]
                solved_w1 += 1
            if r4["is_correct"]:
                assert verify_solution_trace(p["pool"], p["target"], r4["trace"])["is_correct"]
                solved_w4 += 1
            assert r4["nodes_expanded"] <= 1 + p["max_depth"] * 4 * 6

        assert solved_w4 >= 18, f"Expected Beam Search (width=4) to solve >= 18/24 problems, got {solved_w4}."
        assert solved_w4 > solved_w1, (
            f"Wider beam (width=4: {solved_w4}) must outperform narrow greedy beam (width=1: {solved_w1})."
        )

        # Edge cases: root already at target, and impossible target
        trivial = {"problem_id": "triv", "pool": [2, 14, 5], "target": 14, "max_depth": 2}
        r_triv = solve_beam_search(trivial, prm, beam_width=2)
        assert r_triv["solved"] is True and r_triv["is_correct"] is True and r_triv["trace"] == []

        impossible = {"problem_id": "imp", "pool": [1, 2, 3], "target": 999, "max_depth": 2}
        r_imp = solve_beam_search(impossible, prm, beam_width=4)
        assert r_imp["solved"] is False and r_imp["is_correct"] is False
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Beam search validation failed: {exc}") from exc

    return "Awesome! PRM-guided Beam Search navigates around greedy traps and scales cleanly with beam width."
