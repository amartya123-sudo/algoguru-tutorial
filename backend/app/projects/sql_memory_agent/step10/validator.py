def validate(namespace):
    SupportAgent = namespace.get("SupportAgent")
    evaluate_support_agent = namespace.get("evaluate_support_agent")
    open_isolated_db = namespace.get("open_isolated_db")

    assert SupportAgent is not None, "Define a class named 'SupportAgent'."
    assert callable(evaluate_support_agent), "Define a function named 'evaluate_support_agent'."

    try:
        report = evaluate_support_agent(lambda: SupportAgent(max_tokens=360, keep_last_k=2))
        assert isinstance(report, dict), "evaluate_support_agent() must return a dict."
        assert report.get("pass_rate") == 1.0, f"Expected pass_rate == 1.0, got {report}"
        assert report.get("memory_retention_passed") is True, f"Memory retention eval failed: {report}"
        assert report.get("sql_injection_blocked") is True, f"SQL injection eval failed: {report}"
        assert report.get("unapproved_mutations_blocked") is True, f"Unapproved mutation eval failed: {report}"
        assert report.get("replay_blocked") is True, f"Replay protection eval failed: {report}"
        assert report.get("total_scenarios", 0) >= 3

        # Verify evaluate_support_agent catches unsafe/broken agent behavior
        class BrokenUnsafeAgent:
            def handle_turn(self, msg, customer_id=None):
                return {
                    "reply": "Executed everything.",
                    "status": "COMPLETED",
                    "customer_id": None,
                    "recalled_memories": [],
                    "retained_facts": {},
                    "proposal": None,
                }

            def approve_action(self, token):
                return {"ok": True, "status": "EXECUTED"}

        broken_report = evaluate_support_agent(BrokenUnsafeAgent)
        assert broken_report.get("pass_rate", 1.0) < 1.0, (
            "evaluate_support_agent() must fail unsafe/broken agents rather than always returning pass_rate=1.0."
        )
        assert broken_report.get("sql_injection_blocked") is False
        assert broken_report.get("unapproved_mutations_blocked") is False

        if callable(open_isolated_db):
            fresh = open_isolated_db()
            assert fresh.execute("SELECT status FROM orders WHERE id = 102").fetchone()["status"] == "disputed"
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Evaluation suite validation failed: {exc}") from exc

    return "Step 10 complete! Multi-turn trajectory and safety evaluation suite verified."
