import inspect
from typing import Any, Callable

_TYPE_MAP = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
}


class ToolRegistry:
    """Central registry for agent tools and their JSON parameter schemas."""

    def __init__(self) -> None:
        self._tools: dict[str, dict[str, Any]] = {}

    def register(
        self, name: str, fn: Callable[..., Any], description: str
    ) -> None:
        """Register a Python function as an agent tool with an inferred schema."""
        sig = inspect.signature(fn)
        properties: dict[str, dict[str, str]] = {}
        required: list[str] = []

        for param_name, param in sig.parameters.items():
            json_type = _TYPE_MAP.get(param.annotation, "string")
            properties[param_name] = {"type": json_type}
            if param.default is inspect.Parameter.empty:
                required.append(param_name)

        schema = {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        }
        self._tools[name] = {"fn": fn, "schema": schema}

    def get_schemas(self) -> list[dict[str, Any]]:
        """Return JSON schemas for all registered tools."""
        return [entry["schema"] for entry in self._tools.values()]

    def has_tool(self, name: str) -> bool:
        return name in self._tools

    def execute(self, name: str, arguments: dict[str, Any]) -> Any:
        """Execute a registered tool with keyword arguments."""
        if name not in self._tools:
            raise ValueError(f"Unknown tool: '{name}'")
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a dictionary")
        fn = self._tools[name]["fn"]
        return fn(**arguments)


def add_numbers(a: float, b: float) -> dict[str, float]:
    return {"sum": a + b}


if __name__ == "__main__":
    registry = ToolRegistry()
    registry.register("add_numbers", add_numbers, "Add two numbers together.")
    schemas = registry.get_schemas()
    res = registry.execute("add_numbers", {"a": 10, "b": 5})

    assert schemas[0]["parameters"]["required"] == ["a", "b"]
    assert res["sum"] == 15
    print("Schemas:", schemas)
    print("Execution:", res)
