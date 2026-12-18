def validate(namespace):
    reflect_on_answer = namespace.get("reflect_on_answer")
    verify_with_reflection = namespace.get("verify_with_reflection")
    assert callable(reflect_on_answer) and callable(verify_with_reflection), "Define 'reflect_on_answer' and 'verify_with_reflection'."
    verdicts = iter([
        '{"approved": false, "feedback": "Cite 0.10% SLA threshold."}',
        '{"approved": true, "feedback": "Grounded."}',
    ])
    class StubCritic:
        def chat(self, messages):
            return next(verdicts)
    obs = [{"tool": "search_docs", "result": {"sla": 0.10}}]
    try:
        res = verify_with_reflection(
            "Did we breach SLA?",
            obs,
            "Error rate 0.30%.",
            StubCritic(),
            lambda fb: "Error rate 0.30% breaches 0.10% SLA.",
        )
        assert res.get("approved") is True, "Critic loop should approve after revision."
        assert res.get("reflection_attempts") == 1, "Should record 1 reflection revision attempt."
        assert "0.10%" in res.get("final_answer", ""), "Final answer should contain revised grounding."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Reflection validation failed: {exc}") from exc
    return "Great! Critic self-reflection guardrail verified."
