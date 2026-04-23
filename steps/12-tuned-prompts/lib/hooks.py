from dataclasses import dataclass, field
from typing import Awaitable, Callable

from lib.api_types import Turn

EventHook = Callable[..., Awaitable[None]]


@dataclass
class Hooks:
    on_turn_start: list[EventHook] = field(default_factory=list)  # (turn: int)
    on_message: list[EventHook] = field(default_factory=list)  # (message: str)
    on_tool_call: list[EventHook] = field(
        default_factory=list
    )  # (name: str, args: dict)
    on_tool_result: list[EventHook] = field(
        default_factory=list
    )  # (name: str, args: dict, result: dict)
    on_turn: list[EventHook] = field(default_factory=list)  # (turn: Turn)
