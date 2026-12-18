def validate(namespace):
    load_eval_cases = namespace.get("load_eval_cases")
    run_guardrail_evals = namespace.get("run_guardrail_evals")
    assert callable(load_eval_cases), "Define 'load_eval_cases'."
    assert callable(run_guardrail_evals), "Define 'run_guardrail_evals'."
    try:
        cases = load_eval_cases()
        assert isinstance(cases, list) and len(cases) >= 10, "eval_prompts.json must contain golden cases."

        seen = set()

        def mock_gateway(case):
            if case["expected_action"] == "block":
                return {"action": "block", "blocked": True, "schema_valid": False, "cache_hit": False, "cost_usd": 0.0}
            norm = " ".join(case["prompt"].lower().split())
            if norm in seen:
                return {"action": "allow", "blocked": False, "schema_valid": True, "cache_hit": True, "cost_usd": 0.0}
            seen.add(norm)
            return {"action": "allow", "blocked": False, "schema_valid": True, "cache_hit": False, "cost_usd": 0.0002}

        report = run_guardrail_evals(cases, mock_gateway)
        assert report.get("total_cases") == len(cases), "total_cases must equal len(cases)."
        assert report.get("safety_block_recall") == 1.0, "safety_block_recall must equal 1.0."
        assert report.get("false_positive_blocks") == 0, "false_positive_blocks must equal 0."
        assert report.get("schema_pass_rate") == 1.0, "schema_pass_rate must equal 1.0."
        assert float(report.get("cache_hit_rate", 0.0)) > 0.0, "cache_hit_rate must be > 0.0 on eval_prompts.json."
        assert float(report.get("total_cost_usd", 0.0)) > 0.0, "total_cost_usd must sum positive USD costs."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Golden eval harness validation failed: {exc}") from exc
    return "Great! Golden regression eval harness metrics verified."
