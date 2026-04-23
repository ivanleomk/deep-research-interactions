"""
Composition root — wires up the agent and runs an interactive REPL.
"""

import asyncio
import warnings

import logfire
from google.genai import Client
from rich import print
from rich.markdown import Markdown

from agent import Agent
from runtime import ToolRuntime
from tools import READ_FILE_TOOL, BASH_TOOL, WRITE_FILE_TOOL, EDIT_FILE_TOOL

warnings.filterwarnings("ignore", message=".*interactions.*", category=UserWarning)


async def main():
    agent = Agent(
        client=Client(),
        model="gemini-3-flash-preview",
        runtime=ToolRuntime(
            tools=[READ_FILE_TOOL, BASH_TOOL, WRITE_FILE_TOOL, EDIT_FILE_TOOL]
        ),
        max_turns=15,
    )

    print("[bold]Agent ready. Type a message or 'exit' to quit.[/bold]\n")

    with logfire.span("agent.session"):
        while True:
            try:
                prompt = input("> ")
            except (EOFError, KeyboardInterrupt):
                break

            if prompt.strip().lower() in ("exit", "quit"):
                break

            if not prompt.strip():
                continue

            completion = await agent.run_until_idle(prompt)

            for item in completion.outputs:
                if item.type == "text":
                    print()
                    print(Markdown(item.text))


if __name__ == "__main__":
    asyncio.run(main())
