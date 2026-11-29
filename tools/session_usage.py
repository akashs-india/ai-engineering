"""Summarise token and prompt-cache usage from a Claude Code session transcript.

Claude Code writes each session to ~/.claude/projects/<project>/<session-id>.jsonl.
The format is internal and undocumented, so this may break when it changes.

Usage:
    python tools/session_usage.py                  # newest session in any project
    python tools/session_usage.py <path-to.jsonl>
"""

import json
import sys
from datetime import datetime
from pathlib import Path

USAGE_KEYS = (
    "input_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
    "output_tokens",
)


def newest_session() -> Path:
    projects = Path.home() / ".claude" / "projects"
    return max(projects.glob("*/*.jsonl"), key=lambda p: p.stat().st_mtime)


def parse_ts(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def load_responses(path: Path) -> list[tuple[str, dict]]:
    """One (timestamp, usage) per API response.

    A streamed response is written as several lines, one per content block, all
    sharing the same message.id, so keep only the first line for each id.
    """
    responses: dict[str, tuple[str, dict]] = {}
    for line in path.open(encoding="utf-8"):
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        message = entry.get("message") or {}
        if (
            entry.get("type") == "assistant"
            and message.get("usage")
            and message.get("model") != "<synthetic>"  # local errors, not API calls
        ):
            responses.setdefault(message["id"], (entry["timestamp"], message["usage"]))
    return list(responses.values())


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else newest_session()
    responses = load_responses(path)
    if not responses:
        sys.exit(f"No API responses found in {path}")

    totals = {key: sum(u.get(key) or 0 for _, u in responses) for key in USAGE_KEYS}
    # Anthropic's input_tokens excludes cached tokens, so total input is the sum of all three.
    total_input = (
        totals["input_tokens"]
        + totals["cache_creation_input_tokens"]
        + totals["cache_read_input_tokens"]
    )

    print(f"Session: {path.name}")
    print(f"API responses: {len(responses)}\n")
    for key, value in totals.items():
        print(f"  {key:30} {value:>12,}")
    print(f"  {'total input':30} {total_input:>12,}")
    print(f"\nCache hit rate (read / total input): {totals['cache_read_input_tokens'] / total_input:.1%}")

    print("\nLarge cache writes (likely cache misses) and the idle gap before them:")
    previous = None
    for timestamp, usage in responses:
        written = usage.get("cache_creation_input_tokens") or 0
        if previous and written > 20_000:
            gap_min = (parse_ts(timestamp) - parse_ts(previous)).total_seconds() / 60
            print(
                f"  {timestamp[:19]}  wrote {written:>9,}  "
                f"read {usage.get('cache_read_input_tokens') or 0:>9,}  gap {gap_min:,.0f} min"
            )
        previous = timestamp


if __name__ == "__main__":
    main()
