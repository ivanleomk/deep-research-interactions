"""
Tool definitions for the agent framework.

A Tool is a declarative description of a capability: its name, what it does,
how to validate its arguments (via a Pydantic model), and a handler function
that performs the actual work.  Tools know nothing about the LLM or the
conversation loop — they are pure, testable units of functionality.
"""

import re
from pathlib import Path
from typing import Any, Awaitable, Callable, TypeVar

from pydantic import BaseModel, field_validator


ArgsT = TypeVar("ArgsT", bound=BaseModel)
ToolHandler = Callable[[ArgsT], Awaitable[dict[str, Any]]]

SNAKE_CASE_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")


class Tool(BaseModel):
    name: str
    description: str
    args_model: type[BaseModel]
    handler: ToolHandler

    @field_validator("name")
    @classmethod
    def name_must_be_snake_case(cls, v: str) -> str:
        if not SNAKE_CASE_RE.match(v):
            raise ValueError(f"Tool name must be snake_case, got: '{v}'")
        return v

    def to_schema(self) -> dict[str, Any]:
        """Generate an Interactions-API-compatible function schema."""
        schema = self.args_model.model_json_schema()
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": schema["properties"],
                "required": schema.get("required", []),
            },
        }


# ---------------------------------------------------------------------------
# read_file tool
# ---------------------------------------------------------------------------


class ReadFileArgs(BaseModel):
    path: str


async def read_file(args: ReadFileArgs) -> dict[str, Any]:
    path = Path(args.path)
    if not path.exists() or not path.is_file():
        return {"error": f"File does not exist: {args.path}"}

    content = path.read_text(encoding="utf-8")
    return {"result": f"<content>\n{content}\n</content>"}


READ_FILE_TOOL = Tool(
    name="read_file",
    description="Read a UTF-8 text file and return its contents.",
    args_model=ReadFileArgs,
    handler=read_file,
)
