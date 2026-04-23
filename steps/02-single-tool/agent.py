from pathlib import Path

from google.genai import Client, types
from rich import print


def read_file(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


read_file_tool = {
    "type": "function",
    "name": "read_file",
    "description": "Gets the weather for a given location.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Read a UTF-8 text file and return its contents.",
            }
        },
        "required": ["path"],
    },
}


client = Client()
history = [{"role": "user", "content": "Read me a README file"}]


completion = client.interactions.create(
    model="gemini-3-flash-preview",
    input=history,
    tools=[read_file_tool],
)

response = completion.outputs

if not response:
    raise RuntimeError("The model did not provide a response")

history.append({"role": "model", "content": response})

function_calls = [item for item in response if item.type == "function_call"]

tool_results = []
for call in function_calls:
    if call.name == "read_file":
        print(f"Tool call 'read_file': {call}")

        tool_results.append(
            {
                "type": "function_result",
                "call_id": call.id,
                "name": call.name,
                "result": str({"file_content": read_file(call.arguments["path"])}),
            }
        )
    else:
        print(f"Unknown Tool Call {call}")

history.append({"role": "user", "content": tool_results})

completion = client.interactions.create(
    model="gemini-3-flash-preview",
    input=history,
    tools=[read_file_tool],
)

print(completion)
