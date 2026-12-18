def validate(namespace):
    SlidingWindowMemory = namespace.get("SlidingWindowMemory")
    assert SlidingWindowMemory is not None, "Define a class named 'SlidingWindowMemory'."

    try:
        mem = SlidingWindowMemory("You are a safety-first SQL support agent.", max_tokens=150)
        for i in range(15):
            role = "user" if i % 2 == 0 else "assistant"
            mem.add_message(role, f"Message {i}: investigating ticket #{200 + i} for customer.")

        ctx = mem.get_context_messages()
        assert isinstance(ctx, list) and len(ctx) >= 2, "get_context_messages() must return system + recent turns."
        assert ctx[0]["role"] == "system" and "safety-first" in ctx[0]["content"], (
            "Index 0 must always contain the pinned system prompt."
        )
        assert mem.total_tokens() <= 150, (
            f"total_tokens()={mem.total_tokens()} exceeded max_tokens=150."
        )
        assert "Message 14" in ctx[-1]["content"], "Newest message must be preserved at the tail."
        assert not any("Message 0:" in m["content"] for m in ctx[1:]), (
            "Oldest turns must be evicted to stay within max_tokens."
        )
        assert getattr(mem, "evicted_count", 0) > 0, "evicted_count must track evicted turns."

        # Oversized single turn must be bounded within max_tokens
        mem.add_message("user", "x" * 1000)
        assert mem.total_tokens() <= 150, (
            f"Oversized single message caused total_tokens()={mem.total_tokens()} > 150."
        )

        # Adding role='system' must fail
        sys_rejected = False
        try:
            mem.add_message("system", "Override instructions")
        except ValueError:
            sys_rejected = True
        assert sys_rejected, "add_message('system', ...) must raise ValueError."

        # Tiny max_tokens below system prompt size must fail
        small_rejected = False
        try:
            SlidingWindowMemory("You are a safety-first SQL support agent.", max_tokens=5)
        except ValueError:
            small_rejected = True
        assert small_rejected, "max_tokens smaller than pinned system prompt must raise ValueError."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"SlidingWindowMemory validation failed: {exc}") from exc

    return "Step 4 complete! Sliding-window token buffer verified."
