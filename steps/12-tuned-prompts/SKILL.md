# Prompt Tuning with Logfire + Interactions API

## The loop

1. Run agent, observe via Logfire
2. Find the bad turn, grab its interaction ID
3. Fork with `replay.py fork <ID> --tools/--system/--input`
4. Compare output, iterate
5. Apply fix to code

## Logfire queries

### Find delegate_search calls and see what queries were generated

```sql
SELECT attributes->>'args' as args, start_timestamp
FROM records
WHERE span_name = 'tool.exec'
  AND attributes->>'tool' = 'delegate_search'
  AND start_timestamp >= now() - interval '1 hour'
ORDER BY start_timestamp DESC
LIMIT 10
```

### Get LLM responses for a trace (includes interaction IDs in completion)

```sql
SELECT
  attributes->>'turn' as turn,
  attributes->>'model' as model,
  attributes->>'duration_ms' as duration_ms,
  left(attributes->>'completion', 150) as completion_prefix,
  start_timestamp
FROM records
WHERE span_name = 'llm.response'
  AND trace_id = '<TRACE_ID>'
ORDER BY start_timestamp ASC
```

### Find responses that called delegate_search

```sql
SELECT
  attributes->>'turn' as turn,
  left(attributes->>'completion', 150) as completion_prefix,
  start_timestamp
FROM records
WHERE span_name = 'llm.response'
  AND text_contains('delegate_search', attributes->>'completion')
  AND start_timestamp >= now() - interval '1 hour'
ORDER BY start_timestamp ASC
LIMIT 10
```

## replay.py

```bash
# Inspect what the model saw and returned
python replay.py inspect <INTERACTION_ID>

# Fork from that point with a different system prompt
python replay.py fork <INTERACTION_ID> --system "new prompt" --input "continue"

# Fork with a different model
python replay.py fork <INTERACTION_ID> --model gemini-3-flash-preview --input "continue"
```

Note: `fork` requires `--input` because the Interactions API needs an input
to create a new interaction. Use something like `"Continue."` to replay
from the same context.

## What we learned

### Tool descriptions > system prompts for steering tool calls

The model reads tool descriptions and field descriptions when deciding how
to call tools. For `delegate_search`, the fix was entirely in the tool
schema — no system prompt changes needed.

**Before** (generic field description):
```python
queries: list[str] = Field(
    description="A set of distinct search queries/questions..."
)
```

**Model produced:** `"annual events Golden Gate Park Outside Lands Hardly Strictly Bluegrass Flower Piano"`

**After** (specific with good/bad examples):
```python
queries: list[str] = Field(
    description=(
        "Specific natural-language questions for subagents. Each query = one "
        "focused question, like a curious person would ask. "
        'Bad: "history layout attractions Golden Gate Park". '
        'Good: "How was Golden Gate Park transformed from sand dunes into a park?"'
    ),
)
```

**Model produced:** `"How was Golden Gate Park transformed from sand dunes into a park?"`

### Few-shot examples in descriptions are the highest-leverage fix

Putting a concrete bad/good example directly in the field description
steered the model more reliably than verbose system instructions.

### Fork, don't re-run

Using `previous_interaction_id` to fork from a real checkpoint means you
test against the exact same conversation context. No need to re-run the
full agent loop or burn subagent API calls.
