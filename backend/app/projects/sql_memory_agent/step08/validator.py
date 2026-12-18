def validate(namespace):
    open_isolated_db = namespace.get("open_isolated_db")
    propose_sensitive_action = namespace.get("propose_sensitive_action")
    execute_approved_action = namespace.get("execute_approved_action")

    assert callable(open_isolated_db), "Define 'open_isolated_db'."
    assert callable(propose_sensitive_action), "Define 'propose_sensitive_action'."
    assert callable(execute_approved_action), "Define 'execute_approved_action'."

    try:
        conn = open_isolated_db()
        consumed = set()
        initial_logs = conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0]

        prop = propose_sensitive_action("refund_order", 102, {"amount_cents": 4900}, reason="Duplicate charge", nonce=1)

        # 1. Invalid token must reject with zero DB mutation
        bad_tok = execute_approved_action(conn, prop, "apr_invalid_token", consumed_tokens=consumed)
        assert bad_tok.get("ok") is False and bad_tok.get("status") == "REJECTED", (
            f"Invalid token must return REJECTED, got {bad_tok}"
        )
        assert conn.execute("SELECT status FROM orders WHERE id = 102").fetchone()["status"] == "disputed"
        assert conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0] == initial_logs

        # 2. Tampered payload must fail payload_hash check
        tampered = dict(prop)
        tampered["params"] = {"amount_cents": 99999}
        bad_hash = execute_approved_action(conn, tampered, tampered["approval_token"], consumed_tokens=consumed)
        assert bad_hash.get("ok") is False and bad_hash.get("status") == "REJECTED", (
            f"Tampered payload must be rejected via payload_hash mismatch, got {bad_hash}"
        )
        assert conn.execute("SELECT status FROM orders WHERE id = 102").fetchone()["status"] == "disputed"

        # 3. Valid single-use execution applies DB update + audit_logs atomically
        ok_res = execute_approved_action(conn, prop, prop["approval_token"], consumed_tokens=consumed)
        assert ok_res.get("ok") is True and ok_res.get("status") == "EXECUTED", (
            f"Valid approval failed: {ok_res}"
        )
        assert conn.execute("SELECT status FROM orders WHERE id = 102").fetchone()["status"] == "refunded"
        assert conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0] == initial_logs + 1

        # 4. Replay (both same consumed set and fresh proposal copy/empty set) must be blocked
        replay_1 = execute_approved_action(conn, prop, prop["approval_token"], consumed_tokens=consumed)
        assert replay_1.get("ok") is False and replay_1.get("status") == "REJECTED", (
            "Replaying consumed proposal must be rejected."
        )
        fresh_copy = propose_sensitive_action("refund_order", 102, {"amount_cents": 4900}, reason="Duplicate charge", nonce=1)
        replay_2 = execute_approved_action(conn, fresh_copy, fresh_copy["approval_token"], consumed_tokens=set())
        assert replay_2.get("ok") is False and replay_2.get("status") == "REJECTED", (
            "Replaying same token against DB must be rejected even with a fresh consumed_tokens set."
        )
        assert conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0] == initial_logs + 1

        # 5. Tier upgrade execution
        tier_prop = propose_sensitive_action("tier_upgrade", 2, {"new_tier": "pro"}, reason="Paid upgrade", nonce=2)
        tier_res = execute_approved_action(conn, tier_prop, tier_prop["approval_token"], consumed_tokens=consumed)
        assert tier_res.get("ok") is True
        assert conn.execute("SELECT tier FROM customers WHERE id = 2").fetchone()["tier"] == "pro"
        assert conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0] == initial_logs + 2

        # 6. Disk fixture isolation check
        fresh_conn = open_isolated_db()
        assert fresh_conn.execute("SELECT status FROM orders WHERE id = 102").fetchone()["status"] == "disputed", (
            "On-disk support.db must never be mutated across test runs!"
        )
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Approval execution validation failed: {exc}") from exc

    return "Step 8 complete! Single-use approval execution and audit logging verified."
