from google.genai import Client
from rich import print

read_file_tool = {
    "type": "function",
    "name": "read_file",
    "description": "Read a text file and return it's contents",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Path to a UTF-8 text file.",
            }
        },
        "required": ["path"],
    },
}


client = Client()


# 2. Send the request with tools
interaction = client.interactions.create(
    model="gemini-3-flash-preview",
    input=[{"text": "Read me a README file", "type": "text"}],
    tools=[read_file_tool],
)

print(interaction)
