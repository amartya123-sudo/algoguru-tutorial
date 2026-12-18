def validate(namespace):
    AgentMemory = namespace.get("AgentMemory")
    assert AgentMemory is not None, "Define 'AgentMemory'."
    try:
        mem = AgentMemory("You are an Ops Agent.", max_history=4)
        for i in range(6):
            mem.add_message("user", f"Question {i}")
        ctx = mem.get_context_messages()
        assert len(ctx) == 5, "Expected system prompt + 4 latest history messages."
        assert ctx[0]["role"] == "system", "System prompt must stay pinned at index 0."
        assert ctx[1]["content"] == "Question 2" and ctx[-1]["content"] == "Question 5", "Sliding window must retain newest turns."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"AgentMemory validation failed: {exc}") from exc
    return "Nice! Sliding context window with pinned system prompt verified."
