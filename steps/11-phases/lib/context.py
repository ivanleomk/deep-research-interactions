"""
Context objects for the agent framework.

AgentContext is session-level configuration — set once at startup, stable
across turns (e.g. working directory, allowed paths).

TurnContext is ephemeral, created fresh each turn — it wraps AgentContext
and adds per-turn state like the current turn number and run ID.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from lib.store import TurnStore


@dataclass
class AgentContext:
    cwd: Path = field(default_factory=lambda: Path("."))
    allowed_paths: list[Path] | None = None
    store: TurnStore | None = None
    phase: Literal["plan", "execute"] = "plan"


@dataclass
class TurnContext:
    run_id: str
    turn: int
    max_turns: int
    agent_ctx: AgentContext
