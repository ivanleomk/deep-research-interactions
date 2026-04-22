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
contents = [{"text": "Read me a README file", "type": "text"}]
model = "gemini-3-flash-preview"
tools = [read_file_tool]
max_turns = 2

for turn in range(1, max_turns + 1):
    completion = client.interactions.create(
        model=model,
        input=contents,
        tools=tools,
    )

    response = completion.outputs
    if not response:
        raise RuntimeError("The model did not provide a response")

    print(completion)

    tool_calls = [item for item in response if item.type == "function_call"]

    if not tool_calls:
        break

    for call in tool_calls:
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

        result = read_file(call.arguments["path"])
        print(result)

        contents.append(
            {
                "type": "function_result",
                "call_id": call.id,
                "name": call.name,
                "result": result,
            }
        )
