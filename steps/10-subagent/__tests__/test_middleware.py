import pytest
from pathlib import Path

from lib.context import AgentContext, TurnContext
from lib.middleware import restrict_paths


def make_turn_ctx(
    *,
    cwd: Path = Path("."),
    allowed_paths: list[Path] | None = None,
) -> TurnContext:
    return TurnContext(
        run_id="test-run",
        turn=1,
        max_turns=10,
        agent_ctx=AgentContext(cwd=cwd, allowed_paths=allowed_paths),
    )


@pytest.mark.asyncio
async def test_allows_when_no_restriction():
    ctx = make_turn_ctx(allowed_paths=None)
    decision = await restrict_paths(ctx, "read_file", {"path": "/etc/passwd"})
    assert decision.action == "allow"


HERE = Path(__file__).parent.resolve()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path, expected",
    [
        ("test_middleware.py", "allow"),
        (str(HERE / "test_middleware.py"), "allow"),
        ("/etc/passwd", "reject"),
        ("../../etc/passwd", "reject"),
    ],
    ids=["relative-inside", "absolute-inside", "absolute-outside", "relative-escaping"],
)
async def test_restrict_paths_allows_and_rejects(path: str, expected: str):
    ctx = make_turn_ctx(cwd=HERE, allowed_paths=[HERE])
    decision = await restrict_paths(ctx, "read_file", {"path": path})
    assert decision.action == expected


@pytest.mark.asyncio
async def test_skips_non_file_tools():
    ctx = make_turn_ctx(cwd=HERE, allowed_paths=[HERE])
    decision = await restrict_paths(ctx, "bash", {"command": "rm -rf /"})
    assert decision.action == "allow"
