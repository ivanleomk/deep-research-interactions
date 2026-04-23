"""
replay.py — Inspect and fork Interactions API calls for prompt tuning.

Usage:
    # Inspect a past interaction (show input + output)
    python replay.py inspect <INTERACTION_ID>

    # Fork from a checkpoint with a new system instruction
    python replay.py fork <INTERACTION_ID> --system "You are a concise research agent..."

    # Fork with a new user message
    python replay.py fork <INTERACTION_ID> --input "What festivals happen in Golden Gate Park?"

    # List recent interaction IDs from Logfire
    python replay.py list [--hours 1]
"""

import argparse
import json
import sys

from google.genai import Client

try:
    import logfire

    logfire.configure(console=False, scrubbing=False)
    HAS_LOGFIRE = True
except ImportError:
    HAS_LOGFIRE = False


def inspect(client: Client, interaction_id: str) -> None:
    """Retrieve and display a past interaction."""
    interaction = client.interactions.get(interaction_id, include_input=True)

    print(f"ID:     {interaction.id}")
    print(f"Model:  {interaction.model}")
    print(f"Status: {interaction.status}")

    if interaction.usage:
        print(f"Tokens: {interaction.usage.total_input_tokens} in / "
              f"{interaction.usage.total_output_tokens} out / "
              f"{interaction.usage.total_thought_tokens} thinking")
    print()

    if interaction.input:
        print("--- INPUT ---")
        for turn in interaction.input:
            role = turn.get("role", "?") if isinstance(turn, dict) else "?"
            content = turn.get("content", "") if isinstance(turn, dict) else str(turn)
            if isinstance(content, str):
                print(f"  [{role}] {content[:200]}")
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict):
                        t = item.get("type", "?")
                        if t == "text":
                            print(f"  [{role}] {item['text'][:200]}")
                        elif t == "function_call":
                            print(f"  [{role}] -> {item['name']}({json.dumps(item.get('arguments', {}))[:150]})")
                        elif t == "function_result":
                            result_str = str(item.get("result", ""))[:100]
                            print(f"  [{role}] <- {item.get('name', '?')}: {result_str}")
                        elif t == "thought":
                            summary = item.get("summary", "(no summary)")
                            print(f"  [{role}] (thinking: {summary})")
                        else:
                            print(f"  [{role}] ({t})")
        print()

    print("--- OUTPUT ---")
    for output in interaction.outputs:
        if output.type == "text":
            print(f"  [text] {output.text[:500]}")
        elif output.type == "function_call":
            print(f"  [call] {output.name}({json.dumps(output.arguments)[:200]})")
        elif output.type == "thought":
            summary = getattr(output, "summary", None) or "(no summary)"
            print(f"  [thinking] {summary}")
    print()


def fork(
    client: Client,
    interaction_id: str,
    *,
    model: str = "gemini-3.1-pro",
    system_instruction: str | None = None,
    new_input: str | None = None,
    generation_config: dict | None = None,
) -> None:
    """Fork from a checkpoint with modified parameters."""
    kwargs: dict = {
        "model": model,
        "previous_interaction_id": interaction_id,
    }

    if system_instruction:
        kwargs["system_instruction"] = system_instruction
    if new_input:
        kwargs["input"] = new_input
    if generation_config:
        kwargs["generation_config"] = generation_config

    print(f"Forking from {interaction_id}...")
    print(f"  model: {model}")
    if system_instruction:
        print(f"  system: {system_instruction[:100]}...")
    if new_input:
        print(f"  input: {new_input[:100]}...")
    print()

    result = client.interactions.create(**kwargs)

    print(f"New ID: {result.id}")
    print(f"Status: {result.status}")
    print()

    for output in result.outputs:
        if output.type == "text":
            print(output.text)
        elif output.type == "function_call":
            print(f"[call] {output.name}({json.dumps(output.arguments)[:300]})")
        elif output.type == "thought":
            summary = getattr(output, "summary", None)
            if summary:
                print(f"[thinking] {summary}")
    print()

    if result.usage:
        print(f"Tokens: {result.usage.total_input_tokens} in / "
              f"{result.usage.total_output_tokens} out / "
              f"{result.usage.total_thought_tokens} thinking")


def list_recent(hours: int = 1) -> None:
    """List recent interaction IDs from Logfire traces."""
    if not HAS_LOGFIRE:
        print("logfire not installed — cannot query traces.")
        print("Install with: pip install logfire")
        sys.exit(1)

    import logfire._internal.integrations  # noqa: ensure configured

    # Use the logfire read client to query
    from logfire import Logfire

    lf = Logfire()
    df = lf.query(
        f"""
        SELECT
            attributes->>'turn' as turn,
            attributes->>'model' as model,
            attributes->>'duration_ms' as duration_ms,
            start_timestamp
        FROM records
        WHERE span_name = 'llm.response'
          AND start_timestamp >= now() - interval '{hours} hours'
        ORDER BY start_timestamp DESC
        LIMIT 20
        """
    )
    if df.empty:
        print(f"No LLM responses found in the last {hours} hour(s).")
        return

    print(f"Recent LLM responses (last {hours}h):\n")
    print(df.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and fork Interactions API calls")
    sub = parser.add_subparsers(dest="command", required=True)

    # inspect
    p_inspect = sub.add_parser("inspect", help="Inspect a past interaction")
    p_inspect.add_argument("interaction_id")

    # fork
    p_fork = sub.add_parser("fork", help="Fork from a checkpoint")
    p_fork.add_argument("interaction_id")
    p_fork.add_argument("--model", default="gemini-3.1-pro")
    p_fork.add_argument("--system", dest="system_instruction", help="New system instruction")
    p_fork.add_argument("--input", dest="new_input", help="New user input")

    # list
    p_list = sub.add_parser("list", help="List recent interaction IDs from Logfire")
    p_list.add_argument("--hours", type=int, default=1)

    args = parser.parse_args()
    client = Client()

    if args.command == "inspect":
        inspect(client, args.interaction_id)
    elif args.command == "fork":
        fork(
            client,
            args.interaction_id,
            model=args.model,
            system_instruction=args.system_instruction,
            new_input=args.new_input,
        )
    elif args.command == "list":
        list_recent(args.hours)


if __name__ == "__main__":
    main()
