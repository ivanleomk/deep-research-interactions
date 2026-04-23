import pytest
from pathlib import Path

from lib.runtime import ToolRuntime
from lib.tools import READ_FILE_TOOL

MOCK_DIR = Path(__file__).parent / "__mock__"


runtime = ToolRuntime([READ_FILE_TOOL])


@pytest.mark.asyncio
async def test_execute_unknown_tool():
    result = await runtime.execute("no_such_tool", {})
    assert result == {
        "name": "no_such_tool",
        "response": {"error": "Unknown tool: no_such_tool"},
    }


@pytest.mark.asyncio
async def test_execute_missing_arguments():
    result = await runtime.execute("read_file", None)
    assert result == {
        "name": "read_file",
        "response": {
            "error": "Tool call 'read_file' did not include arguments."
        },
    }


@pytest.mark.asyncio
async def test_execute_invalid_arguments():
    result = await runtime.execute("read_file", {"wrong_field": 123})
    assert result["name"] == "read_file"
    assert "Invalid arguments" in result["response"]["error"]


@pytest.mark.asyncio
async def test_execute_reads_file():
    path = str(MOCK_DIR / "test.txt")
    result = await runtime.execute("read_file", {"path": path})
    assert result == {
        "name": "read_file",
        "response": {"result": "<content>\nhello world\n\n</content>"},
    }


@pytest.mark.asyncio
async def test_execute_file_not_found():
    result = await runtime.execute("read_file", {"path": "not_exists.txt"})
    assert result == {
        "name": "read_file",
        "response": {"error": "File does not exist: not_exists.txt"},
    }


def test_get_tool_schemas():
    schemas = runtime.get_tool_schemas()
    assert len(schemas) == 1
    assert schemas[0]["name"] == "read_file"
