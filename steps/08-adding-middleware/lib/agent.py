"""
Agent — the LLM conversation loop, with OpenTelemetry observability via Logfire.

The Agent orchestrates the back-and-forth between the model and tools.
It delegates all tool execution to a ToolRuntime, keeping this layer
focused purely on conversation management.

    run()            — single turn: one model call, execute any tool calls
    run_until_idle() — loop run() until the model has nothing left to do
"""

import time
import uuid

import logfire
from google.genai import Client
from google.genai._interactions.types import Interaction
from lib.runtime import ToolRuntime
from lib.api_types import Content
from lib.hooks import Hooks

logfire.configure(console=False, scrubbing=False)


def generate_id() -> str:
    return uuid.uuid4().hex[:8]


class Agent:
    def __init__(
        self,
        *,
        client: Client,
        model: str,
        runtime: ToolRuntime,
        max_turns: int = 10,
        hooks: Hooks | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.runtime = runtime
        self.max_turns = max_turns
        self.hooks = hooks or Hooks()

    async def run(self, contents: list[Content], *, run_id: str, turn: int) -> Interaction:
        """Single turn: call the model, execute tool calls, return completion."""
        turn_id = generate_id()

        for hook in self.hooks.on_turn_start:
            await hook(turn)

        with logfire.span("agent.turn", run_id=run_id, turn_id=turn_id, turn=turn):
            turn_start = time.monotonic()

            logfire.info(
                "llm.request",
                run_id=run_id,
                turn_id=turn_id,
                turn=turn,
                model=self.model,
                input=contents,
                tools=self.runtime.get_tool_schemas(),
            )

            completion = self.client.interactions.create(
                model=self.model,
                input=contents,
                tools=self.runtime.get_tool_schemas(),
            )

            if not completion.outputs:
                raise RuntimeError("The model did not provide a response.")

            logfire.info(
                "llm.response",
                run_id=run_id,
                turn_id=turn_id,
                turn=turn,
                model=self.model,
                completion=completion,
                duration_ms=round((time.monotonic() - turn_start) * 1000),
            )

            for item in completion.outputs:
                if item.type == "text":
                    for hook in self.hooks.on_message:
                        await hook(item.text)

            tool_calls = [
                item for item in completion.outputs if item.type == "function_call"
            ]

            for call in tool_calls:
                for hook in self.hooks.on_tool_call:
                    await hook(call.name, call.arguments)

                tool_start = time.monotonic()
                result = await self.runtime.execute(call.name, call.arguments)

                logfire.info(
                    "tool.exec",
                    run_id=run_id,
                    turn_id=turn_id,
                    call_id=call.id,
                    tool=call.name,
                    args=call.arguments,
                    result=result["response"],
                    duration_ms=round((time.monotonic() - tool_start) * 1000),
                )

                for hook in self.hooks.on_tool_result:
                    await hook(call.name, call.arguments, result["response"])

                contents.append(
                    {
                        "type": "function_result",
                        "call_id": call.id,
                        "name": result["name"],
                        "result": str(result["response"]),
                    }
                )

        return completion

    async def run_until_idle(self, prompt: str) -> Interaction:
        """Loop run() until the model stops calling tools or max_turns is hit."""
        contents: list[Content] = [{"text": prompt, "type": "text"}]
        run_id = generate_id()

        with logfire.span("agent.run", run_id=run_id, prompt=prompt):
            for turn in range(1, self.max_turns + 1):
                completion = await self.run(contents, run_id=run_id, turn=turn)

                has_tool_calls = any(
                    item.type == "function_call" for item in completion.outputs
                )
                if not has_tool_calls:
                    return completion

            return completion

