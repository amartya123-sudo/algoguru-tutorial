def validate(namespace):
    solve_mcts = namespace.get("solve_mcts")
    solve_greedy_cot = namespace.get("solve_greedy_cot")
    train_reference_prm = namespace.get("train_reference_prm")
    load_problems = namespace.get("load_problems")
    verify_solution_trace = namespace.get("verify_solution_trace")
    assert callable(solve_mcts), "Define 'solve_mcts'."

    try:
        prm = train_reference_prm()
        problems = load_problems()

        greedy_wins = 0
        mcts_wins = 0
        for idx, p in enumerate(problems):
            if callable(solve_greedy_cot) and solve_greedy_cot(p)["is_correct"]:
                greedy_wins += 1
            res = solve_mcts(p, prm, node_budget=64, exploration_weight=1.1, seed=42 + idx)
            assert res["nodes_expanded"] <= 64, (
                f"MCTS exceeded node_budget=64: expanded {res['nodes_expanded']}."
            )
            if res["is_correct"]:
                assert verify_solution_trace(p["pool"], p["target"], res["trace"])["is_correct"]
                mcts_wins += 1

        assert mcts_wins >= 20, f"Expected MCTS (budget=64) to solve >= 20/24 problems, got {mcts_wins}."
        assert mcts_wins > greedy_wins + 8, (
            f"Expected MCTS ({mcts_wins}) to decisively outperform naive greedy ({greedy_wins})."
        )

        # Determinism check
        p_trap = problems[0]
        r_a = solve_mcts(p_trap, prm, node_budget=48, seed=99)
        r_b = solve_mcts(p_trap, prm, node_budget=48, seed=99)
        assert r_a["trace"] == r_b["trace"] and r_a["nodes_expanded"] == r_b["nodes_expanded"]

        # Zero/invalid budget raises ValueError
        try:
            solve_mcts(p_trap, prm, node_budget=0)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError for node_budget <= 0.")
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"MCTS planner validation failed: {exc}") from exc

    return "Awesome! PRM-guided MCTS decisively outperforms naive greedy search under a strict node budget."
