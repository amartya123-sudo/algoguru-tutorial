def validate(namespace):
    ReasoningState = namespace.get("ReasoningState")
    is_goal_reached = namespace.get("is_goal_reached")
    verify_solution_trace = namespace.get("verify_solution_trace")
    load_problems = namespace.get("load_problems")
    assert callable(is_goal_reached), "Define 'is_goal_reached'."
    assert callable(verify_solution_trace), "Define 'verify_solution_trace'."

    try:
        assert is_goal_reached(ReasoningState((3, 14), 14)) is True
        assert is_goal_reached(ReasoningState((3, 15), 14)) is False

        # Valid multi-step trace
        ok = verify_solution_trace([3, 10, 12], 14, ["12 // 3 = 4", "4 + 10 = 14"])
        assert ok["is_correct"] is True and ok["valid_steps"] is True and ok["reached_target"] is True
        assert ok["first_invalid_step"] is None and ok["error"] is None

        # Forged arithmetic claim reaching target must fail
        forged = verify_solution_trace([3, 10, 12], 14, ["12 // 3 = 14"])
        assert forged["is_correct"] is False and forged["valid_steps"] is False
        assert forged["first_invalid_step"] == 0

        # Reusing a single operand twice must fail
        reused = verify_solution_trace([5, 8], 10, ["5 + 5 = 10"])
        assert reused["is_correct"] is False and reused["valid_steps"] is False
        assert reused["first_invalid_step"] == 0

        # Out-of-pool operand must fail
        hallucinated = verify_solution_trace([2, 3, 5], 14, ["9 + 5 = 14"])
        assert hallucinated["is_correct"] is False and hallucinated["valid_steps"] is False

        # Valid arithmetic that misses target
        miss = verify_solution_trace([3, 10, 12], 14, ["12 + 3 = 15", "15 - 10 = 5"])
        assert miss["is_correct"] is False and miss["valid_steps"] is True and miss["reached_target"] is False

        # Verify all bundled optimal traces
        if callable(load_problems):
            for prob in load_problems():
                chk = verify_solution_trace(prob["pool"], prob["target"], prob["optimal_trace"])
                assert chk["is_correct"] is True, f"Bundled problem {prob['problem_id']} failed verification: {chk}"
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Exact verifier validation failed: {exc}") from exc

    return "Verified! Exact symbolic outcome verifier catches forged math, duplicate operands, and missed goals."
