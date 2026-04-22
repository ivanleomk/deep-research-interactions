import time
import uuid
from pathlib import Path

import logfire
from google.genai import Client


def generate_id() -> str:
    return uuid.uuid4().hex[:8]

logfire.configure(console=False, scrubbing=False)


def read_file(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


read_file_tool = {
    "type": "function",
    "name": "read_file",
    "description": "Read a UTF-8 text file and return its contents.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file to read."}
        },
        "required": ["path"],
    },
}


client = Client()
contents = [{"text": "Read me a README file", "type": "text"}]
model = "gemini-3-flash-preview"
tools = [read_file_tool]
max_turns = 2

run_id = generate_id()

with logfire.span("agent.run", run_id=run_id):
    start = time.monotonic()

    for turn in range(1, max_turns + 1):
        turn_id = generate_id()
        with logfire.span("agent.turn", run_id=run_id, turn_id=turn_id):
            turn_start = time.monotonic()

            logfire.info(
                "llm.request",
                run_id=run_id,
                turn_id=turn_id,
                turn=turn,
                model=model,
                input=contents,
                tools=tools,
            )

            completion = client.interactions.create(
                model=model,
                input=contents,
                tools=tools,
            )

            response = completion.outputs
            if not response:
                raise RuntimeError("The model did not provide a response")

            logfire.info(
                "llm.response",
                run_id=run_id,
                turn_id=turn_id,
                turn=turn,
                model=model,
                completion=completion,
                duration_ms=round((time.monotonic() - turn_start) * 1000),
            )

            tool_calls = [item for item in response if item.type == "function_call"]

            if not tool_calls:
                break

            for call in tool_calls:
                tool_start = time.monotonic()
                if call.name != "read_file":
                    contents.append(
                        {
                            "type": "function_result",
                            "call_id": call.id,
                            "name": call.name,
                            "result": "This tool does not exist. Please look at your provided tools and return a list of valid tools",
                        }
                    )
                    continue

                result = (
                    read_file(call.arguments["path"])
                    if call.name == "read_file"
                    else None
                )

                logfire.info(
                    "tool.exec",
                    run_id=run_id,
                    turn_id=turn_id,
                    call_id=call.id,
                    tool=call.name,
                    args=call.arguments,
                    result=result,
                    duration_ms=round((time.monotonic() - tool_start) * 1000),
                )

                contents.append(
                    {
                        "type": "function_result",
                        "call_id": call.id,
                        "name": call.name,
                        "result": result,
                    }
                )
