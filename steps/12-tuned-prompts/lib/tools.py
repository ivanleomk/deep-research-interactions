"""
Tool definitions for the agent framework.

A Tool is a declarative description of a capability: its name, what it does,
how to validate its arguments (via a Pydantic model), and a handler function
that performs the actual work.  Tools know nothing about the LLM or the
conversation loop — they are pure, testable units of functionality.
"""

import asyncio
import re
from pathlib import Path
from typing import Any, Awaitable, Callable, TypeVar

from pydantic import BaseModel, Field, field_validator


ArgsT = TypeVar("ArgsT", bound=BaseModel)
ToolHandler = Callable[[ArgsT], Awaitable[dict[str, Any]]]

SNAKE_CASE_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")


class Tool(BaseModel):
    name: str
    description: str
    args_model: type[BaseModel]
    handler: ToolHandler

    @field_validator("name")
    @classmethod
    def name_must_be_snake_case(cls, v: str) -> str:
        if not SNAKE_CASE_RE.match(v):
            raise ValueError(f"Tool name must be snake_case, got: '{v}'")
        return v

    def to_schema(self) -> dict[str, Any]:
        """Generate an Interactions-API-compatible function schema."""
        schema = self.args_model.model_json_schema()
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": schema["properties"],
                "required": schema.get("required", []),
            },
        }


# ---------------------------------------------------------------------------
# read_file tool
# ---------------------------------------------------------------------------


class ReadFileArgs(BaseModel):
    path: str


async def read_file(args: ReadFileArgs) -> dict[str, Any]:
    path = Path(args.path)
    if not path.exists() or not path.is_file():
        return {"error": f"File does not exist: {args.path}"}

    content = path.read_text(encoding="utf-8")
    return {"result": f"<content>\n{content}\n</content>"}


READ_FILE_TOOL = Tool(
    name="read_file",
    description="Read a UTF-8 text file and return its contents.",
    args_model=ReadFileArgs,
    handler=read_file,
)


# ---------------------------------------------------------------------------
# bash tool
# ---------------------------------------------------------------------------


class BashArgs(BaseModel):
    command: str


async def bash(args: BashArgs) -> dict[str, Any]:
    proc = await asyncio.create_subprocess_shell(
        args.command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    
    exit_code = proc.returncode
    stdout_str = stdout.decode()
    stderr_str = stderr.decode()
    
    # Build formatted result
    lines = []
    lines.append(f"Command: {args.command}")
    lines.append(f"Exit code: {exit_code}")
    
    if stdout_str:
        lines.append("")
        lines.append("<stdout>")
        lines.append(stdout_str)
        lines.append("</stdout>")
    
    if stderr_str:
        lines.append("")
        lines.append("<stderr>")
        lines.append(stderr_str)
        lines.append("</stderr>")
    
    return {
        "result": "\n".join(lines),
        "exit_code": exit_code,
    }


BASH_TOOL = Tool(
    name="bash",
    description="""Run a shell command and return stdout, stderr, and exit code.
    
    Use this for file operations like:
    - ls -la (list files with details)
    - tree (show directory tree, install if needed)
    - find . -name '*.py' (search files)
    - cat file.txt (read file - though prefer read_file tool)
    - grep -r 'pattern' . (search content)
    """,
    args_model=BashArgs,
    handler=bash,
)


# ---------------------------------------------------------------------------
# write_file tool
# ---------------------------------------------------------------------------


class WriteFileArgs(BaseModel):
    path: str
    content: str


async def write_file(args: WriteFileArgs) -> dict[str, Any]:
    path = Path(args.path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(args.content, encoding="utf-8")
    return {"result": f"Wrote {len(args.content)} chars to {args.path}"}


WRITE_FILE_TOOL = Tool(
    name="write_file",
    description="Write content to a file, creating parent directories if needed. Overwrites existing files.",
    args_model=WriteFileArgs,
    handler=write_file,
)


# ---------------------------------------------------------------------------
# edit_file tool
# ---------------------------------------------------------------------------


class EditFileArgs(BaseModel):
    path: str
    old_str: str
    new_str: str
    replace_all: bool = False


async def edit_file(args: EditFileArgs) -> dict[str, Any]:
    path = Path(args.path)
    if not path.exists() or not path.is_file():
        return {"error": f"File does not exist: {args.path}"}

    content = path.read_text(encoding="utf-8")
    if args.old_str not in content:
        return {"error": f"old_str not found in {args.path}"}

    count = content.count(args.old_str)
    if count > 1 and not args.replace_all:
        return {
            "error": f"old_str appears {count} times in {args.path}. "
                     f"Set replace_all=true to replace all occurrences, "
                     f"or use a more precise/unique old_str."
        }

    if args.replace_all:
        updated = content.replace(args.old_str, args.new_str)
        replaced_count = count
    else:
        updated = content.replace(args.old_str, args.new_str, 1)
        replaced_count = 1

    path.write_text(updated, encoding="utf-8")
    return {"result": f"Edited {args.path} - replaced {replaced_count} occurrence(s)"}


EDIT_FILE_TOOL = Tool(
    name="edit_file",
    description="Replace old_str with new_str in a file. By default replaces only the first occurrence; set replace_all=true to replace all.",
    args_model=EditFileArgs,
    handler=edit_file,
)


# ---------------------------------------------------------------------------
# search_web tool (Exa)
# ---------------------------------------------------------------------------


class SearchWebArgs(BaseModel):
    query: str


def make_search_web_tool(exa: Any) -> Tool:
    """Create a search_web tool backed by an Exa client."""

    async def search_web(args: SearchWebArgs) -> dict[str, Any]:
        results = exa.search(
            args.query,
            num_results=5,
            type="auto",
            contents={"highlights": {"max_characters": 2000}},
        )

        formatted: list[str] = []
        for item in results.results:
            highlights = item.highlights or []
            formatted.append(
                f"<result>\n"
                f"<title>{item.title or ''}</title>\n"
                f"<url>{item.url}</url>\n"
                f"<highlights>\n"
                f"{chr(10).join(f'- {h}' for h in highlights)}\n"
                f"</highlights>\n"
                f"</result>"
            )

        return {"result": f"Search results for: {args.query}\n\n" + "\n".join(formatted)}

    return Tool(
        name="search_web",
        description="Search the web with Exa and return cited results.",
        args_model=SearchWebArgs,
        handler=search_web,
    )


# ---------------------------------------------------------------------------
# delegate_search tool (sub-agent)
# ---------------------------------------------------------------------------

MAX_DELEGATED_QUERIES = 3


class DelegateSearchArgs(BaseModel):
    queries: list[str] = Field(
        ...,
        min_length=1,
        max_length=MAX_DELEGATED_QUERIES,
        description=(
            "Specific natural-language questions for subagents. Each query = one "
            "focused question, like a curious person would ask. "
            'Bad: "history layout attractions Golden Gate Park". '
            'Good: "How was Golden Gate Park transformed from sand dunes into a park?"'
        ),
    )

    @field_validator("queries")
    @classmethod
    def queries_must_be_distinct(cls, queries: list[str]) -> list[str]:
        seen: set[str] = set()
        for q in queries:
            key = " ".join(q.split()).lower()
            if not key:
                raise ValueError("Queries must not be empty.")
            if key in seen:
                raise ValueError("Queries must be distinct.")
            seen.add(key)
        return queries


class GeneratePlanArgs(BaseModel):
    plan: str = Field(
        ...,
        description="A short description of your research plan — what you intend to search for and why.",
    )


async def generate_plan(args: GeneratePlanArgs) -> dict[str, Any]:
    return {"result": f"Plan accepted.\n\nPlan:\n{args.plan}"}


GENERATE_PLAN_TOOL = Tool(
    name="generate_plan",
    description="Submit your research plan. Once submitted, you will switch to execute mode and gain access to search tools.",
    args_model=GeneratePlanArgs,
    handler=generate_plan,
)


def make_delegate_search_tool(
    run_searches: Callable[[list[str]], Awaitable[list[str]]],
) -> Tool:
    """Create a delegate_search tool. The caller provides a function that
    receives all queries and returns all answers (handling parallelism and
    live display internally)."""

    async def delegate_search(args: DelegateSearchArgs) -> dict[str, Any]:
        answers = await run_searches(args.queries)
        results = [
            f"<result>\n<query>{q}</query>\n<answer>\n{a}\n</answer>\n</result>"
            for q, a in zip(args.queries, answers)
        ]
        return {"result": "Subagent answers:\n\n" + "\n".join(results)}

    return Tool(
        name="delegate_search",
        description="Delegate research questions to search subagents that will search the web and return a written answer. Each query should be a specific, natural question. Do NOT cram multiple topics into one query.",
        args_model=DelegateSearchArgs,
        handler=delegate_search,
    )
