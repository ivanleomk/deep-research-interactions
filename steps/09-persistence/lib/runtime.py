"""
Tool runtime — the execution layer between the Agent and individual Tools.

The runtime owns the tool registry and handles dispatch: given a tool name and
arguments, it looks up the right Tool, validates arguments via Pydantic, runs
the handler, and returns a structured result.  All error cases (unknown tool,
missing args, validation failure) are caught and returned as error dicts so the
model can self-correct rather than crashing the loop.
"""

from typing import Any

from lib.tools import Tool


class ToolRuntime:
    def __init__(self, tools: list[Tool]) -> None:
        self.tools = {tool.name: tool for tool in tools}

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return [tool.to_schema() for tool in self.tools.values()]

    async def execute(self, name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
        """Execute a single tool call and return {name, response}."""
        tool = self.tools.get(name)

        if tool is None:
            return {
                "name": name,
                "response": {"error": f"Unknown tool: {name}"},
            }

        if arguments is None:
            return {
                "name": name,
                "response": {
                    "error": f"Tool call '{name}' did not include arguments."
                },
            }

        try:
            args = tool.args_model.model_validate(arguments)
        except Exception as e:
            return {
                "name": name,
                "response": {
                    "error": f"Invalid arguments for '{name}': {e}"
                },
            }

        try:
            response = await tool.handler(args)
        except Exception as e:
            return {
                "name": name,
                "response": {"error": f"Tool '{name}' failed: {e}"},
            }

        return {"name": name, "response": response}
