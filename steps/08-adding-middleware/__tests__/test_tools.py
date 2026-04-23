import pytest
from pydantic import BaseModel, ValidationError

from lib.tools import Tool


class EchoArgs(BaseModel):
    message: str
    count: int = 1


async def echo_handler(args: EchoArgs):
    return {"result": args.message * args.count}


echo_tool = Tool(
    name="echo",
    description="Echo a message back.",
    args_model=EchoArgs,
    handler=echo_handler,
)


def test_to_schema():
    assert echo_tool.to_schema() == {
        "type": "function",
        "name": "echo",
        "description": "Echo a message back.",
        "parameters": {
            "type": "object",
            "properties": {
                "message": {"title": "Message", "type": "string"},
                "count": {"default": 1, "title": "Count", "type": "integer"},
            },
            "required": ["message"],
        },
    }


def test_name_must_be_snake_case():
    with pytest.raises(ValidationError, match="Tool name must be snake_case"):
        Tool(
            name="ReadFile",
            description="bad",
            args_model=EchoArgs,
            handler=echo_handler,
        )


def test_valid_snake_case_names():
    for name in ["echo", "read_file", "web_search_v2"]:
        tool = Tool(
            name=name,
            description="ok",
            args_model=EchoArgs,
            handler=echo_handler,
        )
        assert tool.name == name
