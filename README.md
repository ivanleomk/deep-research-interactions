# Deep Research Agent with Observability

This repository demonstrates building an AI agent with the Google GenAI Interactions API, featuring comprehensive observability using [Logfire](https://logfire.pydantic.dev/).

## Steps

### 0. No Tools (`steps/0-no-tools/`)
Basic model interaction without tools.

### 1. Minimal Call (`steps/01-minimal-call/`)
Simple single-turn conversation.

### 2. Single Tool (`steps/02-single-tool/`)
Adding a `read_file` tool for the agent to use.

### 3. Observability (`steps/03-observability/`)
Full observability setup with Logfire using **wide events**:
- Traces each "turn" (request → model response → tool execution)
- Wide events log complete context at each boundary
- Tool calls nested under their triggering model response
- Raw completion objects logged for full debugging context

Run with:
```bash
LOGFIRE_TOKEN=your_token uv run steps/03-observability/agent.py
```

## Philosophy

Following the [Logging Sucks](https://loggingsucks.com/) principles, we use:
- **Wide events**: Single comprehensive logs instead of scattered lines
- **High dimensionality**: All relevant context in one place
- **Structured data**: Queryable fields, not string parsing

This makes debugging agent behavior straightforward—query by any field to understand the full flow.
