import inspect
from typing import Any, Callable


class ToolRegistry:
    """Central registry for agent tools and their JSON parameter schemas."""

    def __init__(self) -> None:
        self._tools: dict[str, dict[str, Any]] = {}

    def register(
        self, name: str, fn: Callable[..., Any], description: str
    ) -> None:
        """Register a Python function as an agent tool with an inferred schema."""
        # TODO: Inspect fn's signature and populate self._tools[name] with
        # {"fn": fn, "schema": {"name": name, "description": description, "parameters": ...}}
        raise NotImplementedError("Implement ToolRegistry.register")

    def get_schemas(self) -> list[dict[str, Any]]:
        """Return JSON schemas for all registered tools."""
        # TODO: Return list of tool schemas
        raise NotImplementedError("Implement ToolRegistry.get_schemas")

    def execute(self, name: str, arguments: dict[str, Any]) -> Any:
        """Execute a registered tool with keyword arguments."""
        # TODO: Validate tool exists and invoke fn(**arguments)
        raise NotImplementedError("Implement ToolRegistry.execute")


def add_numbers(a: float, b: float) -> dict[str, float]:
    return {"sum": a + b}


if __name__ == "__main__":
    registry = ToolRegistry()
    registry.register("add_numbers", add_numbers, "Add two numbers together.")
    print("Schemas:", registry.get_schemas())
    print("Execution:", registry.execute("add_numbers", {"a": 10, "b": 5}))
