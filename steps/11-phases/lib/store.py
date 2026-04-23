"""
Turn store — persists conversation turns as JSONL.

Creates a directory per conversation and appends each turn to `turns.jsonl`.
The model can read these files itself via the read_file tool.
"""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from lib.api_types import Turn


class TurnStore:
    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S")
        short_id = uuid.uuid4().hex[:8]
        self.conversation_id = f"{now}_{short_id}"
        self._conversation_dir().mkdir(parents=True, exist_ok=True)

    def append(self, turn: Turn) -> None:
        record = {
            **turn,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with open(self._turns_path(), "a") as f:
            f.write(json.dumps(record) + "\n")

    def _conversation_dir(self) -> Path:
        return self.base_dir / self.conversation_id

    def _turns_path(self) -> Path:
        return self._conversation_dir() / "turns.jsonl"
