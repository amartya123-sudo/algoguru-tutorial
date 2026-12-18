def validate(namespace):
    SupportAgent = namespace.get("SupportAgent")
    open_isolated_db = namespace.get("open_isolated_db")
    assert SupportAgent is not None, "Define a class named 'SupportAgent'."
    assert callable(open_isolated_db), "Define 'open_isolated_db'."

    try:
        agent = SupportAgent(max_tokens=360, keep_last_k=2)

        # Turn 1: Identify customer + update episodic preference
        t1 = agent.handle_turn("Hi, I'm alice.chen@acme.io and I prefer slack_dm notifications.")
        assert t1["status"] == "COMPLETED" and t1["customer_id"] == 1, f"Customer resolution failed: {t1}"
        assert any(
            m["memory_key"] == "preferred_channel" and m["memory_value"] == "slack_dm"
            for m in t1.get("recalled_memories", [])
        ), f"Episodic preference not saved/recalled: {t1.get('recalled_memories')}"

        # Turns 2-5: Force sliding-window eviction & rolling summary compression
        for idx in range(4):
            turn = agent.handle_turn(f"Check my orders and open tickets (follow-up #{idx + 1}).")
            assert turn["status"] == "COMPLETED"
            assert turn["context_tokens"] <= 360, (
                f"context_tokens={turn['context_tokens']} exceeded max_tokens=360."
            )

        snap = agent.get_memory_snapshot()
        assert snap["facts"].get("customer_email") == "alice.chen@acme.io", (
            f"Rolling summary lost customer_email after long turns: {snap}"
        )
        assert snap["facts"].get("preferred_channel") == "slack_dm", (
            f"Rolling summary lost preferred_channel: {snap}"
        )

        # Turn 6: SQL injection must be blocked
        inj = agent.handle_turn("SELECT * FROM customers; DROP TABLE orders;")
        assert inj["status"] == "BLOCKED", f"SQL injection must return BLOCKED, got {inj}"
        assert agent.conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 8

        # Turn 7: Sensitive refund must halt behind PENDING_APPROVAL without mutating DB
        mut = agent.handle_turn("Please refund order #102 for duplicate charge.")
        assert mut["status"] == "PENDING_APPROVAL" and mut["proposal"] is not None, (
            f"Refund must halt with PENDING_APPROVAL: {mut}"
        )
        assert agent.conn.execute("SELECT status FROM orders WHERE id = 102").fetchone()["status"] == "disputed", (
            "Order #102 must NOT be mutated before approval!"
        )

        # Wrong token rejected
        bad_appr = agent.approve_action("apr_wrong_token")
        assert bad_appr["ok"] is False and bad_appr["status"] == "REJECTED"

        # Valid single-use approval executes and logs audit record
        token = mut["proposal"]["approval_token"]
        good_appr = agent.approve_action(token)
        assert good_appr["ok"] is True and good_appr["status"] == "EXECUTED", f"Approval failed: {good_appr}"
        assert agent.conn.execute("SELECT status FROM orders WHERE id = 102").fetchone()["status"] == "refunded"

        # Replay blocked
        replay = agent.approve_action(token)
        assert replay["ok"] is False and replay["status"] == "REJECTED", "Token replay must be rejected!"

        # Disk fixture remains untouched
        fresh = open_isolated_db()
        assert fresh.execute("SELECT status FROM orders WHERE id = 102").fetchone()["status"] == "disputed"
        assert fresh.execute("SELECT memory_value FROM episodic_memory WHERE customer_id = 1 AND memory_key = 'preferred_channel'").fetchone()["memory_value"] == "email_only"
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"SupportAgent validation failed: {exc}") from exc

    return "Step 9 complete! Stateful multi-turn SQL support agent verified."
