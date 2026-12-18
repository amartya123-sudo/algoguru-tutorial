def validate(namespace):
    CircuitBreakerGateway = namespace.get("CircuitBreakerGateway")
    assert CircuitBreakerGateway is not None, "Define 'CircuitBreakerGateway'."
    try:
        # 1. Consecutive failures open circuit and short-circuit subsequent calls.
        gw = CircuitBreakerGateway(max_consecutive_failures=2, max_budget_usd=0.10)
        calls = {"n": 0}

        def failing_call(_p):
            calls["n"] += 1
            raise RuntimeError("Upstream 503")

        r1 = gw.execute("p1", failing_call, 0.001)
        assert r1.get("status") == "fallback" and r1.get("circuit_state") == "closed", "First failure stays closed with fallback."
        r2 = gw.execute("p2", failing_call, 0.001)
        assert r2.get("status") == "fallback" and r2.get("circuit_state") == "open", "Second consecutive failure must open circuit."
        r3 = gw.execute("p3", failing_call, 0.001)
        assert calls["n"] == 2, "Open circuit must short-circuit without invoking llm_call."
        assert r3.get("data", {}).get("policy_id") == "POL-GENERAL-01", "Safe fallback must include fallback policy_id."

        # 2. Budget overrun opens circuit before calling llm_call.
        gw_budget = CircuitBreakerGateway(max_consecutive_failures=3, max_budget_usd=0.005)
        ok = gw_budget.execute("p1", lambda _p: {"ok": True}, 0.003)
        assert ok.get("status") == "ok", "Call within budget must succeed."
        over_calls = {"n": 0}

        def over_fn(_p):
            over_calls["n"] += 1
            return {"ok": True}

        over = gw_budget.execute("p2", over_fn, 0.003)
        assert over.get("status") == "fallback" and over.get("circuit_state") == "open", "Budget overrun must open circuit."
        assert over.get("reason") == "budget_exceeded", "open_reason must indicate budget_exceeded."
        assert over_calls["n"] == 0, "Budget overrun must block llm_call before execution."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Circuit breaker validation failed: {exc}") from exc
    return "Awesome! Cost-budget circuit breaker and safe fallback checks passed."
