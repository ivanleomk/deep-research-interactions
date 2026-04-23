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
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.table import Table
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
        return


async def render_tool_result(name: str, args: dict, result: Any) -> None:
    """Render a one-line tool result summary — ✓ on success, ✗ on error."""
    if name == "delegate_search":
        return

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

    SEARCH_WEB_TOOL = make_search_web_tool(exa)

    console = Console()

    async def run_searches(queries: list[str]) -> list[str]:
        statuses: list[str] = ["Starting..." for _ in queries]

        def build_display() -> Table:
            table = Table(show_header=True, show_lines=True, expand=True, border_style="dim")
            table.add_column("Query", style="bold", ratio=1)
            table.add_column("Status", ratio=2)
            for i, query in enumerate(queries):
                table.add_row(query, statuses[i])
            return table

        async def run_one(idx: int, query: str, live: Live) -> str:
            async def on_tool_call(name: str, args: dict) -> None:
                if name == "search_web":
                    statuses[idx] = f"Searching: {args.get('query', '')}"
                    live.update(build_display())

            async def on_tool_result(name: str, args: dict, result: Any) -> None:
                if name == "search_web":
                    statuses[idx] = "Reading results..."
                    live.update(build_display())

            async def on_message(text: str) -> None:
                statuses[idx] = text[:300]
                live.update(build_display())

            sub = Agent(
                client=client,
                model="gemini-3-flash-preview",
                system_instruction=SEARCH_SUBAGENT_SYSTEM_INSTRUCTION,
                runtime=ToolRuntime(tools=[SEARCH_WEB_TOOL]),
                max_turns=3,
                hooks=Hooks(
                    on_tool_call=[on_tool_call],
                    on_tool_result=[on_tool_result],
                    on_message=[on_message],
                ),
                middleware=Middleware(before_request=[summarize_on_last_turn]),
            )
            completion = await sub.run_until_idle(query)
            texts = [item.text for item in completion.outputs if item.type == "text"]
            answer = "\n".join(texts) if texts else "(no output)"
            snippet = answer.replace("\n", " ")[:120]
            statuses[idx] = f"{snippet}..."
            live.update(build_display())
            return answer

        with Live(build_display(), console=console, refresh_per_second=4) as live:
            results = await asyncio.gather(
                *(run_one(i, q, live) for i, q in enumerate(queries))
            )
        return list(results)

    DELEGATE_SEARCH_TOOL = make_delegate_search_tool(run_searches)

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
                DELEGATE_SEARCH_TOOL,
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
