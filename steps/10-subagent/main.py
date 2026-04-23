"""
Composition root — wires up the agent and runs an interactive REPL.
"""

import asyncio
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from exa_py import Exa
from google.genai import Client
from rich import print
from rich.markdown import Markdown
from rich.text import Text

from lib.agent import Agent
from lib.api_types import Turn
from lib.context import AgentContext
from lib.runtime import ToolRuntime
from lib.tools import (
    READ_FILE_TOOL,
    BASH_TOOL,
    WRITE_FILE_TOOL,
    EDIT_FILE_TOOL,
    make_search_web_tool,
    make_delegate_search_tool,
)
from lib.hooks import Hooks
from lib.middleware import Middleware, restrict_paths, summarize_on_last_turn
from lib.store import TurnStore
import os

warnings.filterwarnings("ignore", message=".*interactions.*", category=UserWarning)

TODAY = datetime.now(timezone.utc).strftime("%Y-%m-%d")

PARENT_SYSTEM_INSTRUCTION = f"""\
You are a helpful research agent. Today's date is {TODAY}.

When the user asks for web research or current information, use delegate_search.
Pass 1 to 3 distinct search queries — natural, open-ended questions like a human would type into a search engine.
Only include multiple queries when they cover meaningfully different angles.
Do NOT embellish or assume details the user didn't mention.
If one search query is enough, pass exactly one."""

SEARCH_SUBAGENT_SYSTEM_INSTRUCTION = f"""\
You are a focused web research subagent. Today's date is {TODAY}.
Answer the user's query in natural language.
Cite sources inline using markdown links.
Use the search_web tool to find information, then respond with a concise answer.
Do not ask follow-up questions.
Do at most 2 searches, then answer with what you have."""


async def render_turn_start(turn: int) -> None:
    if turn > 1:
        print()


async def render_message(text: str) -> None:
    print(Markdown(text))


async def render_tool_call(name: str, args: dict) -> None:
    if name == "delegate_search":
        queries = args.get("queries", [])
        n = len(queries)
        label = Text("  * ", style="yellow")
        label.append(f"Spinning up {n} sub-agent{'s' if n != 1 else ''}...", style="bold")
        print(label)
        for q in queries:
            print(Text(f"     - {q}", style="dim"))
        print()


async def render_tool_result(name: str, args: dict, result: Any) -> None:
    """Render a one-line tool result summary — ✓ on success, ✗ on error."""
    if "error" in result:
        label = Text("  x ", style="red")
        label.append(f"{name} ", style="bold")
        label.append(result["error"], style="red")
        print(label)
        print()
        return

    label = Text("  + ", style="green")

    if name == "read_file":
        label.append("Read ", style="bold")
        label.append(args.get("path", ""), style="underline cyan")
        lines = result.get("result", "").count("\n")
        label.append(f" ({lines} lines)", style="dim")
    elif name == "edit_file":
        label.append("Edit ", style="bold")
        label.append(args.get("path", ""), style="underline cyan")
    elif name == "write_file":
        label.append("Write ", style="bold")
        label.append(args.get("path", ""), style="underline cyan")
    elif name == "bash":
        label.append("Bash ", style="bold")
        cmd = args.get("command", "")
        label.append(cmd[:80] + ("..." if len(cmd) > 80 else ""), style="dim")
        exit_code = result.get("exit_code", 0)
        if exit_code != 0:
            label.append(f" (exit {exit_code})", style="red")
    else:
        label.append(f"{name}", style="bold")

    print(label)
    print()


async def main():
    hooks = Hooks(
        on_turn_start=[render_turn_start],
        on_message=[render_message],
        on_tool_call=[render_tool_call],
        on_tool_result=[render_tool_result],
    )

    store = TurnStore(base_dir=Path(".conversations"))

    agent_ctx = AgentContext(
        cwd=Path("."),
        allowed_paths=[Path(".").resolve()],
        store=store,
    )

    async def persist_turn(turn: Turn) -> None:
        agent_ctx.store.append(turn)

    hooks.on_turn.append(persist_turn)

    middleware = Middleware(
        before_request=[summarize_on_last_turn],
        before_tool_call=[restrict_paths],
    )

    client = Client()
    exa = Exa(api_key=os.getenv("EXA_API_KEY"))

    search_web_tool = make_search_web_tool(exa)

    async def spawn_search_agent(query: str) -> str:
        sub = Agent(
            client=client,
            model="gemini-3-flash-preview",
            system_instruction=SEARCH_SUBAGENT_SYSTEM_INSTRUCTION,
            runtime=ToolRuntime(tools=[search_web_tool]),
            max_turns=3,
            middleware=Middleware(before_request=[summarize_on_last_turn]),
        )
        completion = await sub.run_until_idle(query)
        texts = [item.text for item in completion.outputs if item.type == "text"]
        return "\n".join(texts) if texts else "(sub-agent produced no text output)"

    delegate_search_tool = make_delegate_search_tool(spawn_search_agent)

    agent = Agent(
        client=client,
        model="gemini-3-flash-preview",
        system_instruction=PARENT_SYSTEM_INSTRUCTION,
        runtime=ToolRuntime(
            tools=[
                READ_FILE_TOOL,
                BASH_TOOL,
                WRITE_FILE_TOOL,
                EDIT_FILE_TOOL,
                delegate_search_tool,
            ]
        ),
        max_turns=5,
        hooks=hooks,
        middleware=middleware,
        agent_ctx=agent_ctx,
    )

    print("[bold]Agent ready. Type a message or 'exit' to quit.[/bold]\n")

    while True:
        try:
            prompt = input("> ")
        except (EOFError, KeyboardInterrupt):
            break

        if prompt.strip().lower() in ("exit", "quit"):
            break

        if not prompt.strip():
            continue

        print()
        await agent.run_until_idle(prompt)


if __name__ == "__main__":
    asyncio.run(main())
