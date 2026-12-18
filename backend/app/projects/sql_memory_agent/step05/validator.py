def validate(namespace):
    compress = namespace.get("compress_conversation_history")
    assert callable(compress), "Define a function named 'compress_conversation_history'."

    try:
        turns = [
            {"role": "user", "content": "Hello, I am customer #1 (alice.chen@acme.io)."},
            {"role": "assistant", "content": "Hi Alice! Checking your account."},
            {"role": "user", "content": "I prefer email_only updates and my timezone is America/Los_Angeles."},
            {"role": "assistant", "content": "Noted your email_only preference."},
            {"role": "user", "content": "Please inspect order #102."},
            {"role": "assistant", "content": "Order #102 is disputed."},
            {"role": "user", "content": "Is ticket #201 still open?"},
            {"role": "assistant", "content": "Yes, ticket #201 is open."},
        ]

        res1 = compress(turns, keep_last_k=2)
        assert isinstance(res1, dict), "compress_conversation_history() must return a dict."
        assert res1.get("evicted_count") == 6, f"Expected evicted_count=6, got {res1.get('evicted_count')}"
        assert res1.get("total_compressed") == 6, f"Expected total_compressed=6, got {res1.get('total_compressed')}"
        assert len(res1.get("recent_turns", [])) == 2, "Expected 2 recent_turns preserved verbatim."
        assert res1["recent_turns"][0]["content"] == "Is ticket #201 still open?"

        facts1 = res1.get("facts", {})
        assert facts1.get("customer_email") == "alice.chen@acme.io", f"Missing customer_email in {facts1}"
        assert facts1.get("customer_id") == "1", f"Missing customer_id in {facts1}"
        assert "102" in str(facts1.get("order_ids", "")), f"Missing order_id 102 in {facts1}"
        assert facts1.get("preferred_channel") == "email_only", f"Missing preferred_channel in {facts1}"

        # Rolling second pass must retain prior facts while evicting ticket #201 into facts
        next_turns = res1["recent_turns"] + [
            {"role": "user", "content": "Also check order #101 please."},
            {"role": "assistant", "content": "Order #101 is paid."},
        ]
        res2 = compress(next_turns, keep_last_k=2, prior_summary=res1)
        assert res2.get("evicted_count") == 2, f"Expected evicted_count=2 on second pass, got {res2.get('evicted_count')}"
        assert res2.get("total_compressed") == 8, f"Expected total_compressed=8, got {res2.get('total_compressed')}"
        facts2 = res2.get("facts", {})
        assert facts2.get("customer_email") == "alice.chen@acme.io", "Rolling compression lost customer_email!"
        assert "201" in str(facts2.get("ticket_ids", "")), "Rolling compression must extract ticket #201."
        assert "102" in str(facts2.get("order_ids", "")), "Rolling compression lost earlier order #102."

        # Edge case: keep_last_k == 0 must evict all turns rather than keeping all
        res0 = compress(turns[:3], keep_last_k=0)
        assert res0.get("evicted_count") == 3 and res0.get("recent_turns") == [], (
            "keep_last_k=0 must evict all turns and return empty recent_turns."
        )
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Compression validation failed: {exc}") from exc

    return "Step 5 complete! Rolling summary memory compression verified."
