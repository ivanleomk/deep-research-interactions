"""
Agent — the LLM conversation loop.

The Agent orchestrates the back-and-forth between the model and tools.
It delegates all tool execution to a ToolRuntime, keeping this layer
focused purely on conversation management.

    run()            — single turn: one model call, execute any tool calls
    run_until_idle() — loop run() until the model has nothing left to do
"""

from google.genai import Client
from google.genai._interactions.types import Interaction
from rich import print

from runtime import ToolRuntime
from tools import READ_FILE_TOOL
from api_types import Content, GenerationConfig, Turn


class Agent:
    def __init__(
        self,
        *,
        client: Client,
        model: str,
        runtime: ToolRuntime,
        max_turns: int = 10,
        generation_config: GenerationConfig | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.runtime = runtime
        self.max_turns = max_turns
        self.generation_config = generation_config
        self.history: list[Turn] = []

    async def run(self) -> Interaction:
        """Single turn: call the model, execute tool calls, return completion.

        Returns the completion object. The caller can inspect
        completion.outputs to decide whether to continue.
        """
        completion = await self.client.aio.interactions.create(
            model=self.model,
            input=self.history,
            tools=self.runtime.get_tool_schemas(),
            **({"generation_config": self.generation_config} if self.generation_config else {}),
        )

        if not completion.outputs:
            raise RuntimeError("The model did not provide a response.")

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
        self.history.append({"role": "model", "content": model_content})

        tool_calls = [
            item for item in completion.outputs if item.type == "function_call"
        ]

        tool_results: list[Content] = []
        for call in tool_calls:
            result = await self.runtime.execute(call.name, call.arguments)
            print(f"  ↳ {result['name']}({call.arguments})")

            tool_results.append(
                {
                    "type": "function_result",
                    "call_id": call.id,
                    "name": result["name"],
                    "result": str(result["response"]),
                }
            )

        if tool_results:
            self.history.append({"role": "user", "content": tool_results})

        return completion

    async def run_until_idle(self, prompt: str) -> Interaction:
        """Loop run() until the model stops calling tools or max_turns is hit."""
        self.history.append({"role": "user", "content": prompt})

        for turn in range(1, self.max_turns + 1):
            print(f"[Turn {turn}]")
            completion = await self.run()

            has_tool_calls = any(
                item.type == "function_call" for item in completion.outputs
            )
            if not has_tool_calls:
                return completion

        return completion


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

async def main():
    agent = Agent(
        client=Client(),
        model="gemini-3-flash-preview",
        runtime=ToolRuntime([READ_FILE_TOOL]),
        max_turns=5,
    )

    result = await agent.run_until_idle("Read me a README file")
    print(result)


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
