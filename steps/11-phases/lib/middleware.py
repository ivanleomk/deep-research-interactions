"""
Middleware — transforming interceptors for the agent loop.

Unlike hooks (observe-only, fire-and-forget), middleware can transform
requests, gate tool calls, and control completion. Three interception points:

    before_request   — mutate input/tools before the LLM call
    before_tool_call — allow or reject a tool call before execution
    on_completion    — decide if the agent should stop or continue
"""

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Literal

from lib.api_types import Content, Turn
from lib.context import TurnContext


@dataclass
class PreparedRequest:
    input: list[Turn]
    tools: list[dict[str, Any]]
    system_instruction: str | None = None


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
AfterToolCallMiddleware = Callable[
    [TurnContext, str, dict[str, Any] | None, dict[str, Any]], Awaitable[None]
]
CompletionPolicy = Callable[[TurnContext, list[Content]], Awaitable[CompletionDecision]]


@dataclass
class Middleware:
    before_request: list[BeforeRequestMiddleware] = field(default_factory=list)
    before_tool_call: list[BeforeToolCallMiddleware] = field(default_factory=list)
    after_tool_call: list[AfterToolCallMiddleware] = field(default_factory=list)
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


PLAN_TOOLS = {"generate_plan"}

PLAN_SYSTEM_INSTRUCTION = """\
You are a helpful research agent. Today's date is {today}.

Read the user's request, think about what you need to research, and call
generate_plan with a short description of your research plan."""

EXECUTE_SYSTEM_INSTRUCTION = """\
You are a helpful research agent. Today's date is {today}.

You are in execute mode. Use delegate_search to run your planned queries —
pass 1 to 3 distinct search queries, natural open-ended questions like a
human would type into a search engine. Only include multiple queries when
they cover meaningfully different angles. Then synthesize the results into
a final answer."""


async def filter_tools_by_phase(
    ctx: TurnContext, req: PreparedRequest
) -> PreparedRequest:
    """Swap tools and system instruction based on the current phase."""
    from datetime import datetime, timezone

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    if ctx.agent_ctx.phase == "plan":
        req.tools = [t for t in req.tools if t["name"] in PLAN_TOOLS]
        req.system_instruction = PLAN_SYSTEM_INSTRUCTION.format(today=today)
    else:
        req.tools = [t for t in req.tools if t["name"] not in PLAN_TOOLS]
        req.system_instruction = EXECUTE_SYSTEM_INSTRUCTION.format(today=today)
    return req


async def switch_phase_on_plan(
    ctx: TurnContext, name: str, args: dict[str, Any] | None, result: dict[str, Any]
) -> None:
    """After generate_plan executes, flip the agent to execute phase."""
    if name == "generate_plan":
        ctx.agent_ctx.phase = "execute"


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
