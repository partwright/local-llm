"""Refresh a prompt rules file from a request's system blocks: its section list, and each rule's
expected text; the replacements stay. The drift report's `.system.json` is such a request.

    PYTHONPATH=. uv run python tools/prompt_rules.py <system.json> <rules.toml>
"""

import json
import sys
from pathlib import Path

from local_llm.prompt import BILLING, Rules


def main() -> None:
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    raw = json.loads(source.read_text())
    blocks = raw["system"] if isinstance(raw, dict) else raw
    texts = [b["text"] for b in blocks if not b["text"].startswith(BILLING)]
    rules = Rules.load(target) if target.exists() else Rules([])
    gone = rules.record(texts)
    about = f"Claude's system prompt as {target.parent.name} {target.stem} sends it"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(rules.dump(about))
    print(f"{len(rules.sections)} sections, {len(rules.replace)} rules -> {target}")
    for key in gone:
        print(f"rule {key!r}: section no longer sent, expected text kept", file=sys.stderr)


if __name__ == "__main__":
    main()
