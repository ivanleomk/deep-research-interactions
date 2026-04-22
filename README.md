# Deep Research Agent with Observability

This repository demonstrates building an AI agent step-by-step with the Google GenAI Interactions API, adding tools, an agentic loop, and observability with [Logfire](https://logfire.pydantic.dev/).

## Steps

### 0. No Tools (`steps/0-no-tools/`)
A bare-bones call to the model with no tools. Just sends a prompt and prints the response.

### 1. Minimal Call (`steps/01-minimal-call/`)
Defines a `read_file` tool schema and passes it to the model. The model returns a `function_call` but we don't execute it yet — we just inspect the response.

### 2. Single Tool (`steps/02-single-tool/`)
Actually executes the tool call from the model, sends the result back, and gets a final response. This is a single request → tool → response cycle (no loop).

### 3. Loop (`steps/03-loop/`)
Wraps the interaction in an agentic loop with `max_turns`. The model can call tools repeatedly across turns until it produces a final text response or the turn limit is reached.

### 4. Observability (`steps/04-observability/`)
Adds Logfire tracing on top of the loop. Each run, turn, LLM call, and tool execution is traced with structured spans and logs — making the full agent flow queryable and debuggable.

Run with:
```bash
LOGFIRE_TOKEN=your_token uv run steps/04-observability/agent.py
```
