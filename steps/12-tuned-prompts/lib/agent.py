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
from typing import Any

import logfire
from google.genai import Client
from google.genai._interactions import BadRequestError
from google.genai._interactions.types import Interaction
from lib.runtime import ToolRuntime
from lib.api_types import Content, GenerationConfig, Turn
from lib.hooks import Hooks
from lib.context import AgentContext, TurnContext
from lib.middleware import Middleware, PreparedRequest, ToolCallDecision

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
        system_instruction: str | None = None,
        generation_config: GenerationConfig | None = None,
        max_turns: int = 10,
        hooks: Hooks | None = None,
        middleware: Middleware | None = None,
        agent_ctx: AgentContext | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.runtime = runtime
        self.system_instruction = system_instruction
        self.generation_config = generation_config
        self.max_turns = max_turns
        self.hooks = hooks or Hooks()
        self.middleware = middleware or Middleware()
        self.agent_ctx = agent_ctx or AgentContext()
        self.history: list[Turn] = []

    async def run(self, *, run_id: str, turn: int) -> Interaction:
        """Single turn: call the model, execute tool calls, return completion."""
        turn_id = generate_id()
        turn_ctx = TurnContext(
            run_id=run_id,
            turn=turn,
            max_turns=self.max_turns,
            agent_ctx=self.agent_ctx,
        )

        for hook in self.hooks.on_turn_start:
            await hook(turn)

        with logfire.span("agent.turn", run_id=run_id, turn_id=turn_id, turn=turn):
            turn_start = time.monotonic()

            prepared = PreparedRequest(
                input=self.history,
                tools=self.runtime.get_tool_schemas(),
            )
            with logfire.span("middleware.before_request"):
                for mw in self.middleware.before_request:
                    before = prepared
                    prepared = await mw(turn_ctx, prepared)
                    logfire.info(
                        "middleware.before_request.ran",
                        middleware=mw.__name__,
                        input=before,
                        output=prepared,
                    )

            logfire.info(
                "llm.request",
                run_id=run_id,
                turn_id=turn_id,
                turn=turn,
                model=self.model,
                input=prepared.input,
                tools=prepared.tools,
            )

            max_retries = 3
            for attempt in range(1, max_retries + 1):
                try:
                    create_kwargs: dict[str, Any] = {
                        "model": self.model,
                        "system_instruction": prepared.system_instruction or self.system_instruction,
                        "input": prepared.input,
                        "tools": prepared.tools,
                    }
                    if self.generation_config:
                        create_kwargs["generation_config"] = self.generation_config
                    completion = await self.client.aio.interactions.create(**create_kwargs)
                    break
                except BadRequestError as e:
                    if "malformed_tool_call" in str(e) and attempt < max_retries:
                        logfire.warn("llm.malformed_tool_call", attempt=attempt)
                        continue
                    raise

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

            model_content: list[Content] = []
            for item in completion.outputs:
                if item.type == "function_call":
                    entry: Content = {
                        "type": "function_call",
                        "id": item.id,
                        "name": item.name,
                        "arguments": item.arguments,
                    }
                    if item.signature is not None:
                        entry["signature"] = item.signature
                    model_content.append(entry)
                elif item.type == "thought":
                    entry = {"type": "thought", "signature": item.signature}
                    if item.summary is not None:
                        entry["summary"] = item.summary
                    model_content.append(entry)
                else:
                    model_content.append(item.to_dict())
            model_turn: Turn = {"role": "model", "content": model_content}
            self.history.append(model_turn)
            for hook in self.hooks.on_turn:
                await hook(model_turn)

            for item in completion.outputs:
                if item.type == "text":
                    for hook in self.hooks.on_message:
                        await hook(item.text)

            tool_calls = [
                item for item in completion.outputs if item.type == "function_call"
            ]

            tool_results: list[Content] = []
            for call in tool_calls:
                for hook in self.hooks.on_tool_call:
                    await hook(call.name, call.arguments)

                with logfire.span(
                    "middleware.before_tool_call",
                    tool=call.name,
                    call_id=call.id,
                ):
                    decision = ToolCallDecision(action="allow")
                    for mw in self.middleware.before_tool_call:
                        decision = await mw(turn_ctx, call.name, call.arguments)
                        logfire.info(
                            "middleware.before_tool_call.ran",
                            middleware=mw.__name__,
                            tool=call.name,
                            args=call.arguments,
                            decision=decision,
                        )
                        if decision.action == "reject":
                            break

                if decision.action == "reject":
                    tool_results.append(
                        {
                            "type": "function_result",
                            "call_id": call.id,
                            "name": call.name,
                            "result": f"Rejected: {decision.rejection}",
                        }
                    )
                    continue

                with logfire.span(
                    "tool.exec",
                    run_id=run_id,
                    turn_id=turn_id,
                    call_id=call.id,
                    tool=call.name,
                    args=call.arguments,
                ):
                    result = await self.runtime.execute(call.name, call.arguments)
                    logfire.info(
                        "tool.result",
                        tool=call.name,
                        result=result["response"],
                    )

                for hook in self.hooks.on_tool_result:
                    await hook(call.name, call.arguments, result["response"])

                for mw in self.middleware.after_tool_call:
                    await mw(turn_ctx, call.name, call.arguments, result["response"])

                tool_results.append(
                    {
                        "type": "function_result",
                        "call_id": call.id,
                        "name": result["name"],
                        "result": str(result["response"]),
                    }
                )

            if tool_results:
                tool_turn: Turn = {"role": "user", "content": tool_results}
                self.history.append(tool_turn)
                for hook in self.hooks.on_turn:
                    await hook(tool_turn)

        return completion

    async def run_until_idle(self, prompt: str) -> Interaction:
        """Loop run() until the model stops calling tools or max_turns is hit."""
        user_turn: Turn = {"role": "user", "content": prompt}
        self.history.append(user_turn)
        for hook in self.hooks.on_turn:
            await hook(user_turn)
        run_id = generate_id()

        with logfire.span("agent.run", run_id=run_id, prompt=prompt):
            for turn in range(1, self.max_turns + 1):
                completion = await self.run(run_id=run_id, turn=turn)

                has_tool_calls = any(
                    item.type == "function_call" for item in completion.outputs
                )
                if not has_tool_calls:
                    return completion

            return completion

