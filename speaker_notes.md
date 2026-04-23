# Speaker Notes — Building a Deep Research Agent

---

## The Story Arc

You're building a deep research agent from scratch in 12 steps. The arc is:

1. **Steps 00–03** — "There's no magic." The Interactions API is one endpoint.
   An agent is a while loop.
2. **Steps 04–06** — "Extract so you can extend." Agent, Runtime, Tools, REPL.
3. **Steps 07–08** — "The two patterns that matter." Hooks observe, middleware
   transforms. Once you have both, you never touch the agent loop again.
4. **Steps 09–12** — "Look what we can do without changing the loop."
   Persistence, sub-agents, phases, prompt tuning — all layered on top.

The punchline: `agent.py` barely changes after step 08. Every feature after
that is hooks, middleware, tools, or config. That's the architecture doing
its job.

---

## Before You Start

Things people will ask:

- **"Why Interactions API instead of Chat Completions?"** — Interactions gives
  you `previous_interaction_id` for forking (step 12), built-in thought
  signatures, and the API manages the conversation state server-side. It's
  the newer API surface from Google.
- **"Why not use LangChain / CrewAI / etc?"** — The point is to show there's
  nothing complicated underneath. An agent is a loop. Once you see that, you
  can evaluate frameworks knowing what they actually do for you.
- **"Can I use this with OpenAI / Anthropic?"** — The agent loop is the same.
  Swap `client.interactions.create()` for any chat completion endpoint. The
  tool schema format is nearly identical.

---

## Step 00–03: The Primitives

### What to show

`steps/0-no-tools/agent.py` — the whole file, 10 lines:

```python
response = client.interactions.create(
    model="gemini-3-flash-preview",
    input="Tell me a joke",
)
```

Then `steps/02-single-tool/agent.py:45-63` — the manual two-call pattern:

```python
for call in function_calls:
    if call.name == "read_file":
        tool_results.append({
            "type": "function_result",
            "call_id": call.id,
            "name": call.name,
            "result": str({"file_content": read_file(call.arguments["path"])}),
        })
```

Then `steps/03-loop/agent.py` — same thing, but in a while loop.

### What to say

"Every agent framework — LangChain, CrewAI, whatever — does this under the
hood. You call the model. If it returns function calls, you execute them, send
the results back, and call again. When it stops returning function calls, you're
done. That's the whole loop. There is literally nothing else. Step 00 is 10
lines. Step 03 is ~40 lines of real logic. If you understand these 40 lines,
you understand agents."

### What people need to know

- The API returns `outputs` — a list of items. Each item has a `type`:
  `text`, `function_call`, or `thought`.
- `function_call` has `id`, `name`, `arguments`. You send back a
  `function_result` with the matching `call_id`.
- The model can return multiple function calls in one response (parallel tool
  use). Step 02 handles one; step 03's loop handles N.
- `thought` items have a `signature` field — you must echo it back. It's an
  opaque token that lets the model verify its own chain of thought.

---

## Step 04: Agent / Runtime / Tool

### What to show

`steps/04-agent-framework/tools.py:23-48` — the Tool model:

```python
class Tool(BaseModel):
    name: str
    description: str
    args_model: type[BaseModel]
    handler: ToolHandler
```

`steps/04-agent-framework/runtime.py:41-51` — validation + error handling:

```python
try:
    args = tool.args_model.model_validate(arguments)
except Exception as e:
    return {"name": name, "response": {"error": f"Invalid arguments: {e}"}}
response = await tool.handler(args)
```

`steps/04-agent-framework/agent.py:98-112` — `run_until_idle`:

```python
async def run_until_idle(self, prompt: str) -> Interaction:
    self.history.append({"role": "user", "content": prompt})
    for turn in range(1, self.max_turns + 1):
        completion = await self.run()
        has_tool_calls = any(item.type == "function_call" for item in completion.outputs)
        if not has_tool_calls:
            return completion
    return completion
```

### What to say

"We're not refactoring because the code is long. We're refactoring because we
want to add features without touching the loop. After this step, the agent loop
is 'call model, dispatch tools, repeat.' The runtime owns dispatch. Tools are
just data. This separation pays off immediately — every step from here on adds
a capability without modifying `run()` or `run_until_idle()`."

### What people need to know

- Tool handlers never raise — they return `{"error": "..."}`. This way the
  model sees the error and can self-correct ("that file doesn't exist, let me
  try a different path"). If you raise, the loop crashes.
- Pydantic does double duty: validates arguments AND generates the JSON schema
  for the API via `model_json_schema()`. One source of truth.
- `max_turns` is important. Without it, the model can loop forever. We set it
  low (5-10) and handle the "ran out of turns" case later with middleware.

---

## Step 05: Observability

### What to show

`steps/05-observability/agent.py:52-66` — spans:

```python
with logfire.span("agent.turn", run_id=run_id, turn=turn):
    logfire.info("llm.request", model=self.model, input=self.history,
                 tools=self.runtime.get_tool_schemas())
```

`steps/05-observability/agent.py:116-125` — tool exec with timing:

```python
logfire.info("tool.exec", tool=call.name, args=call.arguments,
             result=result["response"],
             duration_ms=round((time.monotonic() - tool_start) * 1000))
```

### What to say

"Add observability before adding complexity, not after. Every LLM call, every
tool execution gets a structured span — model, input, output, duration. In
step 12 when the model is producing garbage queries, we'll look at a Logfire
trace and see exactly what it received and returned. If you don't instrument
early, you're debugging blind."

### What people need to know

- `logfire.span()` creates a parent span; `logfire.info()` creates child events.
- We log the full `input` (conversation history) and `completion` (model
  response) — this is what makes step 12's replay/fork possible.
- `scrubbing=False` is important for debugging — otherwise Logfire redacts
  things that look like secrets.

---

## Step 06: Making It Real

### What to show

`steps/06-creating-our-agent/tools.py:83-119` — the bash tool:

```python
async def bash(args: BashArgs) -> dict[str, Any]:
    proc = await asyncio.create_subprocess_shell(
        args.command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
```

`steps/06-creating-our-agent/main.py:20-51` — the REPL:

```python
while True:
    prompt = input("> ")
    completion = await agent.run_until_idle(prompt)
    for item in completion.outputs:
        if item.type == "text":
            print(Markdown(item.text))
```

### What to say

"This is where it goes from demo to something you'd actually use. bash,
write_file, edit_file — real filesystem tools. The REPL is just `input('> ')`
in a while loop. But notice the separation: `main.py` is the only file that
imports Rich, calls `print()`, knows about the terminal. The agent loop is
still pure orchestration. That's going to matter a lot in the next step."

### What people need to know

- `main.py` is the "composition root" — it wires everything together. This
  pattern carries through every step from here on.
- The bash tool returns stdout, stderr, and exit_code as structured data.
  The model sees all three and can decide what to do.
- edit_file uses search-and-replace (old_str → new_str), not line numbers.
  This is what Anthropic's Claude does and it works surprisingly well.

---

## Step 07: Hooks — "Something Happened"

### What to show

`steps/07-adding-hooks/hooks.py` — the ENTIRE file, 12 lines:

```python
@dataclass
class Hooks:
    on_turn_start: list[EventHook] = field(default_factory=list)
    on_message:    list[EventHook] = field(default_factory=list)
    on_tool_call:  list[EventHook] = field(default_factory=list)
    on_tool_result:list[EventHook] = field(default_factory=list)
```

`steps/07-adding-hooks/agent.py:109-112` — the agent fires hooks:

```python
for item in completion.outputs:
    if item.type == "text":
        for hook in self.hooks.on_message:
            await hook(item.text)
```

`steps/07-adding-hooks/main.py:22-23,64-67` — wiring:

```python
async def render_message(text: str) -> None:
    print(Markdown(text))

hooks = Hooks(on_message=[render_message], on_tool_result=[render_tool_result])
```

### What to say

"The agent was calling `print()` directly. That's fine for a demo but terrible
for composition. What if you want to render differently? What if you're running
in a test? Hooks solve this — the agent says 'a message happened' and doesn't
know or care who's listening. `main.py` wires in a Rich renderer. A test wires
in nothing. Same agent code, different behavior. The entire abstraction is 12
lines."

### What people need to know

- Hooks are **observe-only**. They can't change anything — they just react.
  They're async, fire-and-forget, no return value. This is intentional.
- The distinction between hooks and middleware (next step) is the most
  important design decision in the whole project. Hooks = read-only side
  effects. Middleware = transformations. Keep them separate.
- Having hooks as lists (not single callbacks) means you can stack multiple
  observers — a renderer AND a logger AND a metrics collector, all on the
  same event.

---

## Step 08: Middleware — The Big Unlock

### What to show

`steps/08-adding-middleware/lib/middleware.py:19-51` — the types:

```python
BeforeRequestMiddleware  = Callable[[TurnContext, PreparedRequest], Awaitable[PreparedRequest]]
BeforeToolCallMiddleware = Callable[[TurnContext, str, dict | None], Awaitable[ToolCallDecision]]
```

`steps/08-adding-middleware/lib/middleware.py:59-77` — summarize_on_last_turn:

```python
async def summarize_on_last_turn(ctx, req) -> PreparedRequest:
    if ctx.turn < ctx.max_turns:
        return req
    req.tools = []  # strip tools → model MUST respond with text
    req.input = req.input + [{"role": "user", "content": [...]}]
    return req
```

`steps/08-adding-middleware/lib/middleware.py:83-106` — restrict_paths:

```python
target = (ctx.agent_ctx.cwd / path_str).resolve()
for allowed_path in allowed:
    if target.is_relative_to(allowed_path.resolve()):
        return ToolCallDecision(action="allow")
return ToolCallDecision(action="reject",
    rejection=f"Path '{path_str}' is outside allowed paths")
```

`steps/08-adding-middleware/lib/agent.py:71-84` — where it runs in the loop:

```python
prepared = PreparedRequest(input=self.history, tools=self.runtime.get_tool_schemas())
for mw in self.middleware.before_request:
    prepared = await mw(turn_ctx, prepared)
```

`steps/08-adding-middleware/lib/context.py:16-24` — the context objects:

```python
@dataclass
class AgentContext:
    cwd: Path = field(default_factory=lambda: Path("."))
    allowed_paths: list[Path] | None = None

@dataclass
class TurnContext:
    run_id: str
    turn: int
    max_turns: int
    agent_ctx: AgentContext
```

### What to say

"This is the step that makes everything after it possible. Hooks can't change
anything. Middleware can. Three interception points:

- **before_request** — mutate input or tools before calling the model. Example:
  on the last turn, strip all tools so the model is forced to summarize.
- **before_tool_call** — allow or reject a tool call before it executes.
  Example: block file access outside the project directory.
- **on_completion** — decide if the agent should stop or keep going.

The agent loop doesn't change. It just does `for mw in middleware: prepared =
await mw(ctx, prepared)`. Policy lives in functions, not in the loop. This is
the pattern that lets us add sub-agents, phases, and everything else without
modifying `agent.py`."

### What people need to know

- `PreparedRequest` wraps `input` + `tools`. Middleware receives it and returns
  a (possibly modified) copy. This is the key insight — you can add/remove
  tools, inject messages, change the system instruction, all from outside.
- `ToolCallDecision` is `allow` or `reject`. On reject, the agent sends the
  rejection message back as a function_result so the model knows why.
- `TurnContext` is ephemeral (created per turn), `AgentContext` is stable
  (created at startup). This matters because middleware might want to know
  "is this the last turn?" (TurnContext) vs "what directory are we in?"
  (AgentContext).
- The order of middleware matters — they run in list order, each getting the
  output of the previous one.

---

## Step 09: Persistence — Just a Hook

### What to show

`steps/09-persistence/lib/store.py` — 37 lines total:

```python
def append(self, turn: Turn) -> None:
    record = {**turn, "timestamp": datetime.now(timezone.utc).isoformat()}
    with open(self._turns_path(), "a") as f:
        f.write(json.dumps(record) + "\n")
```

`steps/09-persistence/main.py:74,82-85` — wired as a hook:

```python
store = TurnStore(base_dir=Path(".conversations"))

async def persist_turn(turn: Turn) -> None:
    agent_ctx.store.append(turn)
hooks.on_turn.append(persist_turn)
```

### What to say

"This is the shortest step in the talk. Persistence is 37 lines of code. It's
a hook that appends JSONL to a file. No database, no ORM, no migrations. Each
conversation gets a directory under `.conversations/`. The model can read its
own history with the read_file tool. The reason this is so short is that the
architecture already supports it — we just plug in a hook. That's the whole
point."

---

## Step 10: Sub-agents

### What to show

`steps/10-subagent/lib/tools.py:261-283` — DelegateSearchArgs:

```python
class DelegateSearchArgs(BaseModel):
    queries: list[str] = Field(
        ..., min_length=1, max_length=3,
        description="A set of distinct search queries/questions...",
    )
```

`steps/10-subagent/lib/tools.py:220-251` — make_search_web_tool (Exa):

```python
async def search_web(args: SearchWebArgs) -> dict[str, Any]:
    results = exa.search(args.query, num_results=5, type="auto",
                         contents={"highlights": {"max_characters": 2000}})
```

`steps/10-subagent/main.py:172-186` — child agent creation:

```python
sub = Agent(
    client=client,
    model="gemini-3-flash-preview",
    system_instruction=SEARCH_SUBAGENT_SYSTEM_INSTRUCTION,
    runtime=ToolRuntime(tools=[SEARCH_WEB_TOOL]),
    max_turns=3,
    hooks=Hooks(on_tool_call=[on_tool_call], on_tool_result=[on_tool_result],
                on_message=[on_message]),
    middleware=Middleware(before_request=[summarize_on_last_turn]),
)
completion = await sub.run_until_idle(query)
```

`steps/10-subagent/main.py:193-196` — parallel execution:

```python
with Live(build_display(), console=console, refresh_per_second=4) as live:
    results = await asyncio.gather(
        *(run_one(i, q, live) for i, q in enumerate(queries))
    )
```

`steps/10-subagent/main.py:146-197` — live status table via hooks:

```python
async def on_tool_call(name, args):
    statuses[idx] = f"Searching: {args.get('query', '')}"
    live.update(build_display())

async def on_message(text):
    statuses[idx] = text[:300]
    live.update(build_display())
```

### What to say

"A sub-agent is just a tool handler that creates another Agent inside it.
That's it. There's no sub-agent framework, no orchestrator class. The parent
calls `delegate_search` with 1–3 queries. Each query spawns a child Agent with
its own `search_web` tool backed by Exa. They run in parallel with
`asyncio.gather`. The live status table? That's just hooks on the children —
on_tool_call updates the status, on_message shows the answer.

The parent doesn't know it's talking to agents. It just called a tool and got
back cited answers. The children don't know they're children. They're just
agents with a search tool and a 3-turn limit. Everything composes because the
interfaces are the same."

### What people need to know

- Each child gets its own `summarize_on_last_turn` middleware — so even
  sub-agents are forced to produce text before their turn limit.
- The child agent's system instruction says "do at most 2 searches, then
  answer" — this is prompt-level budget control.
- `make_search_web_tool(exa)` is a factory — it closes over the Exa client.
  Same pattern for `make_delegate_search_tool(run_searches)`.
- Exa returns highlights (snippets), not full page content. This keeps token
  usage manageable.

---

## Step 11: Phases

### What to show

`steps/11-phases/lib/context.py:23` — one field:

```python
phase: Literal["plan", "execute"] = "plan"
```

`steps/11-phases/lib/middleware.py:103-117` — filter_tools_by_phase:

```python
async def filter_tools_by_phase(ctx, req) -> PreparedRequest:
    if ctx.agent_ctx.phase == "plan":
        req.tools = [t for t in req.tools if t["name"] in PLAN_TOOLS]
        req.system_instruction = PLAN_SYSTEM_INSTRUCTION.format(today=today)
    else:
        req.tools = [t for t in req.tools if t["name"] not in PLAN_TOOLS]
        req.system_instruction = EXECUTE_SYSTEM_INSTRUCTION.format(today=today)
    return req
```

`steps/11-phases/lib/middleware.py:120-125` — the phase switch:

```python
async def switch_phase_on_plan(ctx, name, args, result) -> None:
    if name == "generate_plan":
        ctx.agent_ctx.phase = "execute"
```

`steps/11-phases/main.py:139-143` — wiring:

```python
middleware = Middleware(
    before_request=[filter_tools_by_phase, summarize_on_last_turn],
    before_tool_call=[restrict_paths],
    after_tool_call=[switch_phase_on_plan],
)
```

`steps/11-phases/main.py:207-209` — model upgrade for planning:

```python
model="gemini-3.1-pro",
generation_config={"thinking_level": "low", "thinking_summaries": "auto"},
```

### What to say

"Plan-then-execute sounds like a big feature. It's two middleware functions and
one field on context. In plan mode, only `generate_plan` is available — the
model can't do anything except think and submit a plan. After it does,
`switch_phase_on_plan` flips `ctx.agent_ctx.phase` to `execute`. Next turn,
`filter_tools_by_phase` sees the new phase, swaps in the search tools, and
changes the system instruction. The agent loop has zero changes from step 08.

We also switch to a thinking model here — gemini-3.1-pro with `thinking_level: low`.
The plan phase benefits from reasoning; the execute phase just needs to follow through.

This is the payoff of the middleware pattern. Complex behavioral changes through
composition, not modification."

### What people need to know

- `PLAN_TOOLS = {"generate_plan"}` — that's all that's available in plan mode.
  The model literally cannot search yet.
- The system instruction changes per phase — plan mode says "think about what
  to research and call generate_plan", execute mode says "use delegate_search
  to run your queries".
- `after_tool_call` is a new middleware point added in this step — it runs
  after a tool executes, letting you react to results (like switching phase).
- This also shows middleware ordering matters: `filter_tools_by_phase` runs
  before `summarize_on_last_turn` in the `before_request` list.

---

## Step 12: Prompt Tuning

### What to show

THE PROBLEM — compare `steps/10-subagent/lib/tools.py:262-269` vs
`steps/12-tuned-prompts/lib/tools.py:264-274`:

```python
# BEFORE (step 10) — generic description
queries: list[str] = Field(
    ..., description="A set of distinct search queries/questions...",
)

# AFTER (step 12) — few-shot in field description
queries: list[str] = Field(
    ..., description=(
        "Specific natural-language questions for subagents. Each query = one "
        "focused question, like a curious person would ask. "
        'Bad: "history layout attractions Golden Gate Park". '
        'Good: "How was Golden Gate Park transformed from sand dunes into a park?"'
    ),
)
```

`steps/12-tuned-prompts/replay.py:83-113` — fork from checkpoint:

```python
kwargs = {
    "model": model,
    "previous_interaction_id": interaction_id,  # ← the magic
}
if system_instruction:
    kwargs["system_instruction"] = system_instruction
result = client.interactions.create(**kwargs)
```

`steps/12-tuned-prompts/SKILL.md:76-101` — the learnings doc

`steps/12-tuned-prompts/SKILL.md:1-9` — the workflow:

```
1. Run agent, observe via Logfire
2. Find the bad turn, grab its interaction ID
3. Fork with `replay.py fork <ID> --system "..." --input "..."`
4. Compare output, iterate
5. Apply fix to code
```

### What to say

"This is the unglamorous work that actually matters. The model was producing
keyword-stuffed queries — 'history layout attractions Golden Gate Park' instead
of 'How was Golden Gate Park transformed from sand dunes into a park?'

The debugging workflow: look at Logfire traces to find the bad turn. Use
`replay.py inspect <ID>` to see exactly what the model received and returned.
Then `replay.py fork <ID> --system 'new prompt'` to replay from that exact
checkpoint with different prompts. You're testing against the same conversation
context without re-running the whole agent or burning sub-agent API calls.

The fix was entirely in the tool field description. One bad/good example.
Not a system prompt change. Not an architecture change. The model reads tool
descriptions when deciding how to call tools — that's your highest-leverage
prompt surface. Few-shot examples in field descriptions beat verbose system
instructions every time.

`previous_interaction_id` is the Interactions API feature that makes this
possible — you fork from a real checkpoint, not a simulation."

### What people need to know

- The `replay.py list` command queries Logfire to find recent interaction IDs.
- `inspect` shows the full input/output of a past interaction.
- `fork` uses `previous_interaction_id` — an Interactions API feature that
  replays from a checkpoint with modified params. This is why we use
  Interactions instead of Chat Completions.
- The SKILL.md file includes Logfire SQL recipes for finding specific tool
  calls, comparing token usage, etc.

---

## Closing

"The whole narrative: start with the dumbest loop possible — 10 lines, no
magic. Extract so you can extend without modifying. Add observability before
complexity. Then layer on hooks, middleware, persistence, sub-agents, phases,
prompt tuning — without ever changing the core loop.

By step 12 the agent plans its research, delegates parallel web searches to
sub-agents, synthesizes cited answers, and we have a replay tool for prompt
tuning. The agent.py file barely changed from step 08 onward. That's not
because we got lucky — it's because we drew the right boundaries early.

The boundaries that matter: the agent loop is pure orchestration. Tools are
pure functions. Hooks observe. Middleware transforms. Context carries state.
Everything wires together in the composition root. If you remember nothing
else, remember those six sentences."
