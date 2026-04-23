# Prompt Tuning with Logfire + Interactions API

## Overview

This step adds a prompt-tuning workflow using two tools:

1. **Logfire** — query traces to inspect what the agent actually sent/received
2. **Interactions API** — replay specific turns with modified prompts using `previous_interaction_id` to fork conversations

## Inspecting traces with Logfire

The agent logs every LLM request and response to Logfire. Use the MCP tools
or the Logfire UI to query them.

### Find recent agent runs

```sql
SELECT trace_id, attributes->>'prompt' as prompt, start_timestamp
FROM records
WHERE span_name = 'agent.run'
  AND start_timestamp >= now() - interval '1 hour'
ORDER BY start_timestamp DESC
LIMIT 10
```

### See what queries were delegated to subagents

```sql
SELECT attributes->>'args' as args, start_timestamp
FROM records
WHERE span_name = 'tool.exec'
  AND attributes->>'tool' = 'delegate_search'
  AND start_timestamp >= now() - interval '1 hour'
ORDER BY start_timestamp DESC
LIMIT 10
```

### Get the full LLM input/output for a specific turn

```sql
SELECT
  attributes->>'turn' as turn,
  attributes->>'input' as input,
  attributes->>'completion' as completion,
  attributes->>'duration_ms' as duration_ms
FROM records
WHERE span_name = 'llm.response'
  AND trace_id = '<TRACE_ID>'
ORDER BY start_timestamp ASC
```

### Extract interaction IDs from logged completions

The `completion` attribute contains the full Interaction object as JSON.
Pull the `id` field to use for replay:

```sql
SELECT
  attributes->>'turn' as turn,
  json_extract_string(attributes->>'completion', '$.id') as interaction_id,
  json_extract_string(attributes->>'completion', '$.model') as model,
  start_timestamp
FROM records
WHERE span_name = 'llm.response'
  AND trace_id = '<TRACE_ID>'
ORDER BY start_timestamp ASC
```

## Replaying with the Interactions API

The Interactions API stores interactions server-side by default (`store=True`).
Each `interaction.id` is a checkpoint you can fork from.

### Retrieve a past interaction

```python
from google.genai import Client

client = Client()
interaction = client.interactions.get("<INTERACTION_ID>", include_input=True)
print(interaction.input)   # what was sent
print(interaction.outputs)  # what the model returned
```

### Fork from a checkpoint with a different prompt

```python
# Replay the same conversation up to turn N, but with a modified system instruction
forked = client.interactions.create(
    model="gemini-3.1-pro",
    input="<new user message or tool result>",
    previous_interaction_id="<INTERACTION_ID>",
    system_instruction="<tuned system prompt>",
)
```

This lets you A/B test prompt changes without re-running the full agent loop.
The API remembers all history before that interaction ID.

## Common prompt issues (observed from traces)

### 1. Queries are keyword-stuffed, not natural questions

**Bad:** `"annual events Golden Gate Park Outside Lands Hardly Strictly Bluegrass Flower Piano"`
**Good:** `"What major annual music festivals and events are held in Golden Gate Park?"`

Fix: Tell the model queries should be full natural-language questions, like
something a human would type into a search engine.

### 2. Subagents yap — ask follow-up questions, describe "what I plan to do"

The subagent returns text like "What I Have Accomplished", "Clarification
Needed", "Would you like me to..." — this wastes tokens and confuses the
parent agent.

Fix: The subagent system prompt must explicitly say: answer directly, no
follow-up questions, no meta-commentary about your process.

### 3. Parent agent does too many delegate_search rounds

If the parent makes 3+ delegate_search calls, it's doing breadth-first
exploration instead of targeted research.

Fix: Increase `max_turns` or tune the plan prompt to be more focused.

## Workflow

1. Run the agent: `cd steps/12-tuned-prompts && python main.py`
2. Query Logfire for the trace (use SQL above or `replay.py`)
3. Identify the interaction ID of the turn you want to fix
4. Run `python replay.py <INTERACTION_ID>` to inspect and fork
5. Iterate on prompts, compare outputs
