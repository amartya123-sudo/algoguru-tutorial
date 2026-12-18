def validate(namespace):
    ToolRegistry = namespace.get("ToolRegistry")
    assert ToolRegistry is not None, "Define a class named 'ToolRegistry'."
    def sample_tool(count: int, ratio: float) -> dict:
        return {"value": count * ratio}
    try:
        reg = ToolRegistry()
        reg.register("sample_tool", sample_tool, "Multiply count by ratio.")
        schemas = reg.get_schemas()
        assert isinstance(schemas, list) and len(schemas) == 1, "get_schemas() must return registered schemas."
        params = schemas[0].get("parameters", {})
        assert params.get("required") == ["count", "ratio"], "Schema must mark parameters without defaults as required."
        out = reg.execute("sample_tool", {"count": 4, "ratio": 2.5})
        assert out == {"value": 10.0}, "execute() must dispatch arguments to the tool."
        unknown_failed = False
        try:
            reg.execute("missing_tool", {})
        except Exception:
            unknown_failed = True
        assert unknown_failed, "execute() must raise an error for unknown tools."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"ToolRegistry check failed: {exc}") from exc
    return "Great! ToolRegistry schema extraction and execution dispatch verified."
