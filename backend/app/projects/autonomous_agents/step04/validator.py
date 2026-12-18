def validate(namespace):
    build_system_prompt = namespace.get("build_system_prompt")
    LocalLLMClient = namespace.get("LocalLLMClient")
    assert callable(build_system_prompt), "Define 'build_system_prompt'."
    assert LocalLLMClient is not None, "Define 'LocalLLMClient'."
    try:
        prompt = build_system_prompt("Analyst", "Check SLA", [{"name": "calculate"}])
        assert isinstance(prompt, str) and "calculate" in prompt, "System prompt must include tool schemas."
        seen = []
        def mock_transport(payload):
            seen.append(payload)
            return {"message": {"content": '{"thought":"ok","final_answer":"ready"}'}}
        client = LocalLLMClient(transport=mock_transport)
        reply = client.chat([{"role": "system", "content": prompt}])
        assert seen and seen[0].get("options", {}).get("temperature") == 0, "Payload must set temperature=0."
        assert "ready" in reply, "chat() must return assistant message content."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"LLM client check failed: {exc}") from exc
    return "Well done! System prompt builder and deterministic Ollama client verified."
