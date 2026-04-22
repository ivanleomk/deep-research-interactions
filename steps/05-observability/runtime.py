"""
Tool runtime — the execution layer between the Agent and individual Tools.

The runtime owns the tool registry and handles dispatch: given a tool name and
arguments, it looks up the right Tool, validates arguments via Pydantic, runs
the handler, and returns a structured result.  All error cases (unknown tool,
missing args, validation failure) are caught and returned as error dicts so the
model can self-correct rather than crashing the loop.

This version adds logfire spans around tool execution for observability.
"""

from typing import Any

import logfire

from tools import Tool


class ToolRuntime:
    def __init__(self, tools: list[Tool]) -> None:
        self.tools = {tool.name: tool for tool in tools}

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return [tool.to_schema() for tool in self.tools.values()]

    def execute(self, name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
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

        with logfire.span("tool.execute {name}", name=name, arguments=arguments):
            response = tool.handler(args)

        return {"name": name, "response": response}
