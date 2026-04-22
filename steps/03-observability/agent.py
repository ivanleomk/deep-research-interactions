from pathlib import Path
import logfire
from google.genai import Client

logfire.configure()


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


with logfire.span("agent_session"):
    client = Client()
    contents = [{"text": "Read me a README file", "type": "text"}]

    # Turn 1: Initial request and tool execution
    with logfire.span("turn"):
        logfire.info("model_request", input=contents, tools=[read_file_tool])

        completion = client.interactions.create(
            model="gemini-3-flash-preview",
            input=contents,
            tools=[read_file_tool],
        )

        response = completion.outputs
        if not response:
            raise RuntimeError("The model did not provide a response")

        response_text = next(
            (item.text for item in response if item.type == "text"), None
        )
        tool_calls = [item for item in response if item.type == "function_call"]

        with logfire.span("model_response"):
            logfire.info(
                "model_response",
                model="gemini-3-flash-preview",
                response_text=response_text,
                tool_calls=[
                    {"id": c.id, "tool": c.name, "arguments": c.arguments}
                    for c in tool_calls
                ],
                raw_completion=completion,
            )

            # Execute tools
            for call in tool_calls:
                result = (
                    read_file(call.arguments["path"])
                    if call.name == "read_file"
                    else None
                )
                with logfire.span(
                    f"tool.{call.id}",
                    tool=call.name,
                    arguments=call.arguments,
                    result_preview=result,
                ):
                    contents.append(
                        {
                            "type": "function_result",
                            "call_id": call.id,
                            "name": call.name,
                            "result": str({"file_content": result}),
                        }
                    )

    # Turn 2: Final response
    with logfire.span("turn"):
        logfire.info("model_request", input=contents)

        completion = client.interactions.create(
            model="gemini-3-flash-preview",
            input=contents,
            tools=[read_file_tool],
        )

        final_response_text = next(
            (item.text for item in completion.outputs if item.type == "text"), None
        )

        with logfire.span("model_response"):
            logfire.info(
                "model_response",
                model="gemini-3-flash-preview",
                response_text=final_response_text,
                raw_completion=completion,
            )
