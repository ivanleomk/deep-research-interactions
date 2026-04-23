"""
Composition root — wires up the agent and runs an interactive REPL.
"""

import asyncio
import warnings
from pathlib import Path
from typing import Any

from google.genai import Client
from rich import print
from rich.markdown import Markdown
from rich.text import Text

from lib.agent import Agent
from lib.api_types import Turn
from lib.context import AgentContext
from lib.runtime import ToolRuntime
from lib.tools import READ_FILE_TOOL, BASH_TOOL, WRITE_FILE_TOOL, EDIT_FILE_TOOL
from lib.hooks import Hooks
from lib.middleware import Middleware, restrict_paths, summarize_on_last_turn
from lib.store import TurnStore

warnings.filterwarnings("ignore", message=".*interactions.*", category=UserWarning)


async def render_message(text: str) -> None:
    print(Markdown(text))


async def render_tool_result(name: str, args: dict, result: Any) -> None:
    """Render a one-line tool result summary — ✓ on success, ✗ on error."""
    if "error" in result:
        label = Text("  ✗ ", style="red")
        label.append(f"{name} ", style="bold")
        label.append(result["error"], style="red")
        print(label)
        print()
        return

    label = Text("  ✓ ", style="green")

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
        label.append(cmd[:80] + ("…" if len(cmd) > 80 else ""), style="dim")
        exit_code = result.get("exit_code", 0)
        if exit_code != 0:
            label.append(f" (exit {exit_code})", style="red")
    else:
        label.append(f"{name}", style="bold")

    print(label)
    print()


async def main():
    hooks = Hooks(
        on_message=[render_message],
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

    agent = Agent(
        client=Client(),
        model="gemini-3-flash-preview",
        runtime=ToolRuntime(
            tools=[READ_FILE_TOOL, BASH_TOOL, WRITE_FILE_TOOL, EDIT_FILE_TOOL]
        ),
        max_turns=2,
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
