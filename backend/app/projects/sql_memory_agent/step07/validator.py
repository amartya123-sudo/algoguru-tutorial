def validate(namespace):
    propose_sensitive_action = namespace.get("propose_sensitive_action")
    assert callable(propose_sensitive_action), "Define a function named 'propose_sensitive_action'."

    try:
        p1 = propose_sensitive_action(
            "refund_order",
            102,
            {"amount_cents": 4900},
            reason="Duplicate charge on GPU Compute Pack",
            nonce=1,
        )
        assert isinstance(p1, dict), "propose_sensitive_action() must return a dict."
        assert p1.get("status") == "PENDING_APPROVAL", f"Expected PENDING_APPROVAL, got {p1.get('status')}"
        assert p1.get("requires_human_approval") is True, "requires_human_approval must be True."
        assert p1.get("consumed") is False, "Fresh proposal must have consumed=False."
        assert len(str(p1.get("payload_hash", ""))) == 64, "payload_hash must be a 64-char SHA-256 hex digest."
        assert str(p1.get("approval_token", "")).startswith("apr_"), "approval_token must start with 'apr_'."

        # Determinism check
        p1_same = propose_sensitive_action(
            "refund_order",
            102,
            {"amount_cents": 4900},
            reason="Duplicate charge on GPU Compute Pack",
            nonce=1,
        )
        assert p1["payload_hash"] == p1_same["payload_hash"], "payload_hash must be deterministic."
        assert p1["approval_token"] == p1_same["approval_token"], "approval_token must be deterministic for same nonce."

        # Different nonce produces distinct token with identical payload_hash
        p1_next_nonce = propose_sensitive_action(
            "refund_order",
            102,
            {"amount_cents": 4900},
            reason="Duplicate charge on GPU Compute Pack",
            nonce=2,
        )
        assert p1_next_nonce["payload_hash"] == p1["payload_hash"]
        assert p1_next_nonce["approval_token"] != p1["approval_token"], (
            "Different nonce must produce a distinct single-use approval_token."
        )

        # Parameter change changes payload_hash
        p1_diff = propose_sensitive_action("refund_order", 102, {"amount_cents": 5000}, nonce=1)
        assert p1_diff["payload_hash"] != p1["payload_hash"], "Changing params must change payload_hash."

        # Tier upgrade proposal
        p2 = propose_sensitive_action("tier_upgrade", 2, {"new_tier": "pro"})
        assert p2.get("status") == "PENDING_APPROVAL" and p2["params"]["new_tier"] == "pro"

        # Invalid action or params must raise ValueError
        for bad_call in [
            ("drop_table", 1, {}),
            ("refund_order", 102, {"amount_cents": -100}),
            ("tier_upgrade", 2, {"new_tier": "superadmin"}),
            ("credit_adjustment", 1, {"delta_cents": 0}),
        ]:
            rejected = False
            try:
                propose_sensitive_action(*bad_call)
            except ValueError:
                rejected = True
            assert rejected, f"Invalid proposal {bad_call} must raise ValueError."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Approval gate validation failed: {exc}") from exc

    return "Step 7 complete! Human-in-the-loop mutation proposal gate verified."
