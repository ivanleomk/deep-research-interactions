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
contents = [{"text": "Read me a README file", "type": "text"}]


completion = client.interactions.create(
    model="gemini-3-flash-preview",
    input=contents,
    tools=[read_file_tool],
)

response = completion.outputs

if not response:
    raise RuntimeError("The model did not provide a response")


function_calls = [item for item in response if item.type == "function_call"]

for call in function_calls:
    if call.name == "read_file":
        print(f"Tool call 'read_file': {call}")

        contents.append(
            {
                "type": "function_result",
                "call_id": call.id,
                "name": call.name,
                "result": str({"file_content": read_file(call.arguments["path"])}),
            }
        )
    else:
        print(f"Unknown Tool Call {call}")

completion = client.interactions.create(
    model="gemini-3-flash-preview",
    input=contents,
    tools=[read_file_tool],
)

print(completion)
