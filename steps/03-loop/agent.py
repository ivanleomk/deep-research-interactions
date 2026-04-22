from pathlib import Path

from google.genai import Client
from rich import print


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
contents = [{"text": "Please read the README.md file.", "type": "text"}]
model = "gemini-3-flash-preview"
tools = [read_file_tool]

# --- First call: model requests a tool ---

completion = client.interactions.create(
    model=model,
    input=contents,
    tools=tools,
)

response = completion.outputs
if not response:
    raise RuntimeError("The model did not provide a response")

tool_calls = [item for item in response if item.type == "function_call"]

if not tool_calls:
    raise RuntimeError("The model did not return a function call.")

call = tool_calls[0]

if call.name != "read_file":
    raise RuntimeError(f"Unexpected tool call: {call.name}")

result = read_file(call.arguments["path"])
print(f"read_file({call.arguments['path']})")

contents.append(
    {
        "type": "function_result",
        "call_id": call.id,
        "name": call.name,
        "result": result,
    }
)

# --- Second call: model produces final response ---

completion = client.interactions.create(
    model=model,
    input=contents,
    tools=tools,
)

print(completion)
