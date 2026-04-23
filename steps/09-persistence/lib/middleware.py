"""
Middleware — transforming interceptors for the agent loop.

Unlike hooks (observe-only, fire-and-forget), middleware can transform
requests, gate tool calls, and control completion. Three interception points:

    before_request   — mutate input/tools before the LLM call
    before_tool_call — allow or reject a tool call before execution
    on_completion    — decide if the agent should stop or continue
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal

from lib.api_types import Content, Turn
from lib.context import TurnContext


@dataclass
class PreparedRequest:
    input: list[Turn]
    tools: list[dict[str, Any]]


@dataclass
class ToolCallDecision:
    action: Literal["allow", "reject"]
    rejection: str | None = None


@dataclass
class CompletionDecision:
    is_complete: bool
    follow_up: Content | None = None


BeforeRequestMiddleware = Callable[
    [TurnContext, PreparedRequest], Awaitable[PreparedRequest]
]
BeforeToolCallMiddleware = Callable[
    [TurnContext, str, dict[str, Any] | None], Awaitable[ToolCallDecision]
]
CompletionPolicy = Callable[[TurnContext, list[Content]], Awaitable[CompletionDecision]]


@dataclass
class Middleware:
    before_request: list[BeforeRequestMiddleware] = field(default_factory=list)
    before_tool_call: list[BeforeToolCallMiddleware] = field(default_factory=list)
    on_completion: list[CompletionPolicy] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Built-in middleware
# ---------------------------------------------------------------------------


async def summarize_on_last_turn(
    ctx: TurnContext, req: PreparedRequest
) -> PreparedRequest:
    """On the final turn, strip tools so the model must respond with text."""
    if ctx.turn < ctx.max_turns:
        return req

    req.tools = []
    req.input = req.input + [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "You've hit the maximum number of tool calls you can execute before you need to get back to the user with your current progres. Tell the user what you've accomplished, summarise what you plan to do and then ask for clarification before continuing",
                }
            ],
        }
    ]
    return req


FILE_TOOLS = {"read_file", "write_file", "edit_file"}


async def restrict_paths(
    ctx: TurnContext, name: str, args: dict[str, Any] | None
) -> ToolCallDecision:
    """Reject file tools that target paths outside allowed_paths."""
    if name not in FILE_TOOLS:
        return ToolCallDecision(action="allow")

    allowed = ctx.agent_ctx.allowed_paths
    if allowed is None:
        return ToolCallDecision(action="allow")

    path_str = (args or {}).get("path")
    if path_str is None:
        return ToolCallDecision(action="allow")

    target = (ctx.agent_ctx.cwd / path_str).resolve()
    for allowed_path in allowed:
        if target.is_relative_to(allowed_path.resolve()):
            return ToolCallDecision(action="allow")

    return ToolCallDecision(
        action="reject",
        rejection=f"Path '{path_str}' is outside allowed paths: {[str(p) for p in allowed]}",
    )
