# Deep Research Agent — Build Plan

## Steps

### 00 → 05: Foundation (done)

- **00-no-tools**: Raw LLM call, no tools
- **01-minimal-call**: Single Interactions API call
- **02-single-tool**: One tool (read_file), manual dispatch
- **03-loop**: Multi-turn loop with tool calls
- **04-agent-framework**: Agent class, ToolRuntime, Pydantic validation, tests
- **05-observability**: Logfire spans for agent.run, agent.turn, llm.request/response, tool.exec

### 06: Tools & REPL (done)

More tools (bash, write_file, edit_file) and an interactive prompt loop.

```python
# tools.py — new tools alongside read_file
class BashArgs(BaseModel):
    command: str

async def bash(args: BashArgs) -> dict[str, Any]:
    result = await asyncio.create_subprocess_shell(
        args.command, stdout=PIPE, stderr=PIPE
    )
    stdout, stderr = await result.communicate()
    return {"stdout": stdout.decode(), "stderr": stderr.decode(), "exit_code": result.returncode}

# main.py — composition root with interactive REPL
while True:
    prompt = input("> ")
    result = await agent.run_until_idle(prompt)
```

### 07: Event Hooks

Observe-only hooks to externalize all print/logfire side effects from
the agent loop. The agent fires hooks; main.py wires in concrete
implementations (console rendering, logfire logging).

```python
# hooks.py — observe-only event hooks (fire-and-forget, no return value)
EventHook = Callable[..., Awaitable[None]]

@dataclass
class Hooks:
    on_turn_start: list[EventHook]     # (turn: int)
    on_message: list[EventHook]        # (message: str)
    on_tool_call: list[EventHook]      # (name: str, args: dict)
    on_tool_result: list[EventHook]    # (name: str, args: dict, result: dict)

# agent.py — fires hooks instead of hardcoded print/logfire
for hook in self.hooks.on_message:
    await hook(text)
for hook in self.hooks.on_tool_call:
    await hook(call.name, call.arguments)

# main.py — composition root wires in hooks
async def render_message(text: str) -> None:
    print(Markdown(text))

async def render_tool_call(name: str, args: dict) -> None:
    print(f"  ↳ {name}({args})")

async def log_tool_exec(name: str, args: dict, result: dict) -> None:
    logfire.info("tool.exec", tool=name, args=args, result=result)

hooks = Hooks(
    on_turn_start=[...],
    on_message=[render_message],
    on_tool_call=[render_tool_call],
    on_tool_result=[log_tool_exec],
)
agent = Agent(client=..., model=..., runtime=runtime, hooks=hooks)
```

### 08: Middleware & Context

Now that hooks exist for observation, add middleware that *transforms*
and context for dependency injection. Motivated by wanting to gate bash
commands and pass cwd to tools.

```python
# context.py
@dataclass
class AgentContext:
    cwd: Path = Path(".")
    allowed_paths: list[Path] | None = None

@dataclass
class TurnContext:
    run_id: str
    turn: int
    max_turns: int
    agent_ctx: AgentContext

# hooks.py — extends Hooks with middleware + policy
@dataclass
class PreparedRequest:
    input: list[Content]
    tools: list[dict[str, Any]]

@dataclass
class ToolCallDecision:
    action: Literal["allow", "reject"]
    rejection: str | None = None

@dataclass
class CompletionDecision:
    is_complete: bool
    follow_up: Content | None = None

BeforeRequestMiddleware = Callable[[TurnContext, PreparedRequest], Awaitable[PreparedRequest]]
BeforeToolCallMiddleware = Callable[[TurnContext, call], Awaitable[ToolCallDecision]]
CompletionPolicy = Callable[[TurnContext, Interaction, list[Content]], Awaitable[CompletionDecision]]

# tools.py — handler signature gains AgentContext
ToolHandler = Callable[[ArgsT, AgentContext], Awaitable[dict[str, Any]]]

# middleware.py — built-in middleware
async def summarize_on_last_turn(ctx, req) -> PreparedRequest: ...
async def restrict_paths(ctx, call) -> ToolCallDecision: ...
async def default_completion_policy(ctx, completion, contents) -> CompletionDecision: ...
```

### 09: Persistence

SQLite turn/tool log. Just a hook — no framework changes.

```python
# store.py
class TurnStore:
    def __init__(self, db_path: str = "agent.db"): ...
    def log_turn(self, run_id, turn, input, output): ...
    def log_tool_call(self, run_id, turn, name, args, result): ...
    def get_history(self, run_id) -> list[dict]: ...

# main.py — register as hooks
store = TurnStore()
hooks.on_message.append(store.log_turn)
hooks.on_tool_result.append(store.log_tool_call)
```

### 10: Sub-agents

Sub-agent = tool handler wrapping another Agent instance.

```python
# tools.py
async def run_search_agent(args: SearchArgs, ctx: AgentContext) -> dict:
    child = Agent(client=ctx.client, model=..., runtime=search_runtime, agent_ctx=child_ctx)
    result = await child.run_until_idle(args.query)
    return {"result": extract_text(result)}
```

### 11: Phases

Just middleware — `state.mode` on context + tool filtering.

```python
# context.py
class AgentContext:
    mode: Literal["plan", "execute"] = "plan"

# middleware.py
async def filter_tools_by_phase(ctx, req) -> PreparedRequest:
    if ctx.agent_ctx.mode == "plan":
        req.tools = [t for t in req.tools if t["name"] in PLAN_TOOLS]
    return req

# tools.py — generate_plan switches mode
async def generate_plan(args, ctx):
    ctx.mode = "execute"
    return {"status": "switched to execute mode"}
```

### 12: Tuned Prompts

Prompt-tuning toolkit — no agent code changes, just tooling.

- `SKILL.md` — documents the observe → diagnose → fork → re-run workflow
- `replay.py` — CLI to inspect and fork past Interactions API calls
  - `inspect <ID>` — show input/output of a stored interaction
  - `fork <ID> --system "..." --input "..."` — replay from checkpoint with modified prompts
  - `list` — query Logfire for recent interaction IDs
- Logfire SQL recipes for finding delegate_search queries, extracting interaction IDs, comparing token usage
