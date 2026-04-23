# Building a Deep Research Agent from Scratch

A step-by-step walkthrough that builds a deep-research agent on top of Google's
Gemini [Interactions API](https://ai.google.dev/gemini-api/docs/interactions).
Each folder under `steps/` is a **self-contained, runnable snapshot** — start at
`00` and work your way up. Every step adds exactly one concept on top of the
previous one.

## Setup

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) (recommended) or pip

### API Keys

| Key | Required from | Where to get it |
|-----|--------------|-----------------|
| `GOOGLE_API_KEY` | Step 00 | [Google AI Studio](https://aistudio.google.com/apikey) |
| `EXA_API_KEY` | Step 10 | [Exa Dashboard](https://dashboard.exa.ai/api-keys) |
| `LOGFIRE_TOKEN` | Step 05 (optional) | [Logfire](https://logfire.pydantic.dev/) — `logfire auth` to configure |

```bash
export GOOGLE_API_KEY="your-google-api-key"
export EXA_API_KEY="your-exa-api-key"     # needed from step 10 onward
```

### Install & Run

```bash
git clone <repo-url>
cd deep-research-interactions
uv sync

# Run any step
cd steps/03-loop
uv run python agent.py        # steps 00–05 use agent.py
uv run python main.py         # steps 06+ use main.py
```

## Walkthrough

### Step 00 — No Tools
A raw `client.interactions.create()` call. Five lines, no tools — just ask the
model a question and print the response. This is the "hello world".

### Step 01 — Minimal Call
Declare a tool schema as a plain dict and pass it in the `tools` parameter.
The model returns a `function_call` output, but we don't execute it yet —
we just print the raw response to see what the API gives us.

### Step 02 — Single Tool
Actually execute the tool. We implement `read_file()`, dispatch the
`function_call`, send the result back as a `function_result`, and make a
second API call so the model can respond with the file's contents.
This is the manual two-call pattern.

### Step 03 — Loop
Same as 02, but now in a loop. Instead of hardcoding "first call → tool →
second call", we loop until the model stops returning `function_call` outputs.
This is the core agent loop in ~40 lines.

### Step 04 — Agent Framework
Extract the loop into an `Agent` class, the tool registry into `ToolRuntime`,
and tool definitions into `Tool` (Pydantic model + async handler). Now we have
`agent.run_until_idle(prompt)` and `runtime.execute(name, args)` as clean
interfaces. Pydantic validates tool arguments; errors are returned as dicts
so the model can self-correct.

### Step 05 — Observability
Add [Logfire](https://logfire.pydantic.dev/) spans. Every LLM request/response,
every tool execution, and every agent run gets a span with structured
attributes. The agent code gains `logfire.span(...)` and `logfire.info(...)`
calls — same logic, now visible in a trace viewer.

### Step 06 — Creating Our Agent
Add real tools: `bash`, `write_file`, `edit_file` alongside `read_file`.
Add an interactive REPL in `main.py` — the composition root that wires up
the agent and loops on `input("> ")`. Now it's a usable coding assistant
you can talk to in your terminal.

### Step 07 — Event Hooks
Pull all `print()` and `logfire` calls out of the agent loop. Introduce a
`Hooks` dataclass with four event lists: `on_turn_start`, `on_message`,
`on_tool_call`, `on_tool_result`. The agent fires hooks; `main.py` wires
in concrete implementations (Rich rendering, Logfire logging). The agent
itself has zero knowledge of how its events are displayed.

### Step 08 — Middleware
Hooks are observe-only. Middleware can **transform**. Three interception points:
- `before_request` — mutate input/tools before the LLM call (e.g. strip tools on the last turn to force a summary)
- `before_tool_call` — allow or reject a call before execution (e.g. block file access outside allowed paths)
- `on_completion` — decide if the agent should stop or continue

Also introduces `AgentContext` (session-level config like `cwd`, `allowed_paths`)
and `TurnContext` (per-turn state like turn number and run ID) for dependency injection.

### Step 09 — Persistence
JSONL-based turn store. Just a hook — no framework changes needed. Every
model turn and tool result is appended to `.conversations/<id>/turns.jsonl`.
The model can read its own conversation history via the `read_file` tool.

### Step 10 — Sub-agents
A sub-agent is just a tool handler that wraps another `Agent` instance.
The parent agent calls `delegate_search` with 1–3 queries; each query spawns
a child agent with its own `search_web` tool (backed by [Exa](https://exa.ai)).
Children run in parallel via `asyncio.gather`, with a Rich live table showing
real-time status for each query. The parent gets back cited answers and
synthesizes a final response.

### Step 11 — Phases
Plan-then-execute via middleware. The agent starts in `plan` mode (only
`generate_plan` tool available). After the model submits a plan, an
`after_tool_call` middleware flips `ctx.agent_ctx.phase` to `execute`, and a
`before_request` middleware swaps in the search tools + a new system instruction.
Zero agent code changes — just middleware and context.

### Step 12 — Tuned Prompts
Prompt-tuning toolkit. `replay.py` lets you inspect past Interactions API
calls and **fork** from any checkpoint with modified prompts, without re-running
the full agent. Includes Logfire SQL recipes for finding bad turns. Key insight:
few-shot examples in tool field descriptions steer model behavior more reliably
than verbose system prompts.

## Architecture

```
main.py (composition root)
  ├── Agent         — LLM conversation loop (run / run_until_idle)
  ├── ToolRuntime   — tool registry + dispatch
  ├── Tools         — Pydantic args model + async handler
  ├── Hooks         — observe-only event callbacks
  ├── Middleware     — transforming interceptors (request, tool call, completion)
  └── Context       — AgentContext (session) + TurnContext (per-turn)
```


