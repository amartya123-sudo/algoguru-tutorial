def validate(namespace):
    parse_agent_action = namespace.get("parse_agent_action")
    ToolCall = namespace.get("ToolCall")
    FinalAnswer = namespace.get("FinalAnswer")
    assert callable(parse_agent_action), "Define 'parse_agent_action'."
    assert ToolCall is not None and FinalAnswer is not None, "Keep ToolCall and FinalAnswer dataclasses."
    try:
        fenced = '```json\n{"thought":"lookup","action":"query_metrics","action_input":{"month":"2026-11"}}\n```'
        parsed = parse_agent_action(fenced, {"query_metrics"})
        assert isinstance(parsed, ToolCall) and parsed.action == "query_metrics", "Must parse fenced JSON into ToolCall."
        final = parse_agent_action('{"thought":"done","final_answer":"ok"}', {"query_metrics"})
        assert isinstance(final, FinalAnswer) and final.answer == "ok", "Must parse final_answer into FinalAnswer."
        rejected = False
        try:
            parse_agent_action('{"thought":"bad","action":"forbidden","action_input":{}}', {"query_metrics"})
        except Exception:
            rejected = True
        assert rejected, "Must reject actions outside allowed_tools."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Action parser validation failed: {exc}") from exc
    return "Awesome! Structured action parsing and guardrails verified."
