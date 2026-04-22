"""
Agent — the LLM conversation loop, now with logfire observability.

Three spans give full visibility into the agent:
    agent.run_until_idle  — the entire prompt-to-response lifecycle
    agent.run             — a single model turn (LLM call + tool execution)
    tool.execute          — individual tool execution (in runtime.py)
"""

import logfire
from google.genai import Client
from google.genai._interactions.types import Interaction
from rich import print

from api_types import Content
from runtime import ToolRuntime
from tools import READ_FILE_TOOL


class Agent:
    def __init__(
        self,
        *,
        client: Client,
        model: str,
        runtime: ToolRuntime,
        max_turns: int = 10,
        enable_tracing: bool = True,
    ) -> None:
        if enable_tracing:
            logfire.configure(
                send_to_logfire="if-token-present",
                scrubbing=False,
                console=False,
            )
        self.client = client
        self.model = model
        self.runtime = runtime
        self.max_turns = max_turns

    def run(self, contents: list[Content], turn: int) -> Interaction:
        """Single turn: call the model, execute tool calls, return completion."""
        with logfire.span("agent.run turn={turn}", turn=turn, model=self.model):
            completion = self.client.interactions.create(
                model=self.model,
                input=contents,
                tools=self.runtime.get_tool_schemas(),
            )

            if not completion.outputs:
                raise RuntimeError("The model did not provide a response.")

            tool_calls = [
                item for item in completion.outputs if item.type == "function_call"
            ]

            for call in tool_calls:
                result = self.runtime.execute(call.name, call.arguments)
                print(f"  ↳ {result['name']}({call.arguments})")

                contents.append(
                    {
                        "type": "function_result",
                        "call_id": call.id,
                        "name": result["name"],
                        "result": str(result["response"]),
                    }
                )

            return completion

    def run_until_idle(self, prompt: str) -> Interaction:
        """Loop run() until the model stops calling tools or max_turns is hit."""
        with logfire.span(
            "agent.run_until_idle",
            prompt=prompt,
            model=self.model,
            max_turns=self.max_turns,
        ):
            contents: list[Content] = [{"text": prompt, "type": "text"}]

            for turn in range(1, self.max_turns + 1):
                print(f"[Turn {turn}]")
                completion = self.run(contents, turn)

                has_tool_calls = any(
                    item.type == "function_call" for item in completion.outputs
                )
                if not has_tool_calls:
                    return completion

            return completion


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

agent = Agent(
    client=Client(),
    model="gemini-3-flash-preview",
    runtime=ToolRuntime([READ_FILE_TOOL]),
    max_turns=5,
)

result = agent.run_until_idle("Read me a README file")
print(result)
