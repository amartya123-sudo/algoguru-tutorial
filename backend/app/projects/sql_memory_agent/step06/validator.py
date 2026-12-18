def validate(namespace):
    EpisodicMemoryStore = namespace.get("EpisodicMemoryStore")
    assert EpisodicMemoryStore is not None, "Define a class named 'EpisodicMemoryStore'."

    try:
        store = EpisodicMemoryStore()
        initial = store.get_preference(1, "preferred_channel")
        assert initial == "email_only", (
            f"Expected seeded preferred_channel='email_only' for customer 1, got {initial!r}."
        )

        # Upsert existing key must overwrite cleanly without duplicate rows
        store.upsert(1, "preferred_channel", "slack_dm")
        assert store.get_preference(1, "preferred_channel") == "slack_dm", (
            "upsert() must update existing (customer_id, memory_key) entries."
        )
        all_c1 = store.get_customer_memories(1)
        channel_rows = [m for m in all_c1 if m["memory_key"] == "preferred_channel"]
        assert len(channel_rows) == 1, f"Duplicate episodic keys found: {channel_rows}"

        # Insert new key and search
        store.upsert(1, "escalation_contact", "ops-lead@acme.io")
        matches = store.search(1, "slack channel")
        assert len(matches) >= 1 and matches[0]["memory_key"] == "preferred_channel", (
            f"Expected search(1, 'slack channel') to match 'preferred_channel' first, got {matches}"
        )

        # Delete preference
        assert store.delete_preference(1, "escalation_contact") is True
        assert store.get_preference(1, "escalation_contact") is None

        # Unknown customer must fail cleanly
        unknown_rejected = False
        try:
            store.upsert(99999, "preferred_channel", "sms")
        except ValueError:
            unknown_rejected = True
        assert unknown_rejected, "upsert() for a nonexistent customer_id must raise ValueError."

        # Verify disk fixture support.db was NOT mutated (isolation check)
        fresh_store = EpisodicMemoryStore()
        assert fresh_store.get_preference(1, "preferred_channel") == "email_only", (
            "On-disk support.db must remain untouched across runs! Load it into an isolated :memory: DB."
        )
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"EpisodicMemoryStore validation failed: {exc}") from exc

    return "Step 6 complete! Isolated SQLite episodic memory store verified."
