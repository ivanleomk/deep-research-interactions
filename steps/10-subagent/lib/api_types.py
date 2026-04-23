"""
Type definitions for the Interactions API content blocks.

These mirror the shapes accepted by `client.interactions.create(input=...)`.
We define them locally so we get autocomplete and type checking without
depending on private SDK internals.
"""

from typing import Literal, Union

from typing_extensions import Required, TypedDict


class TextContent(TypedDict):
    type: Literal["text"]
    text: str


class FunctionResultContent(TypedDict, total=False):
    type: Required[Literal["function_result"]]
    call_id: Required[str]
    name: str
    result: Required[str]


Content = Union[TextContent, FunctionResultContent]


class Turn(TypedDict, total=False):
    role: Required[Literal["user", "model"]]
    content: Required[Union[list[Content], str]]


class GenerationConfig(TypedDict, total=False):
    thinking_level: Literal["low", "medium", "high"]
    thinking_summaries: Literal["auto"]
