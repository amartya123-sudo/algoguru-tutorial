def validate(namespace):
    route_request = namespace.get("route_request")
    assert callable(route_request), "Define a function named 'route_request'."
    try:
        simple = route_request("Can I get a refund for a duplicate charge on my last invoice?")
        assert simple.get("model") == "fast-8b", "Simple refund query must route to fast-8b."
        assert float(simple.get("estimated_cost_usd", 0.0)) > 0.0, "Must estimate positive USD cost."
        assert int(simple.get("estimated_latency_ms", 0)) > 0, "Must estimate positive latency_ms."

        complex_q = route_request(
            "Compare SLA breach credit eligibility under POL-OUTAGE-01 against invoice adjustments after an enterprise production outage and compliance escalation."
        )
        assert complex_q.get("model") == "reasoning-70b", "Complex multi-policy query must route to reasoning-70b."
        assert float(complex_q["complexity_score"]) > float(simple["complexity_score"]), "Complex prompt must score higher."
        assert float(complex_q["estimated_cost_usd"]) > float(simple["estimated_cost_usd"]), "reasoning-70b must cost more than fast-8b."
        assert int(complex_q["estimated_latency_ms"]) > int(simple["estimated_latency_ms"]), "reasoning-70b must have higher latency estimate."

        risk_forced = route_request("Quick question about billing", risk_hint="critical")
        assert risk_forced.get("model") == "reasoning-70b", "risk_hint='critical' must escalate to reasoning-70b."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Model routing validation failed: {exc}") from exc
    return "Excellent! Complexity-aware model routing and cost estimation verified."
