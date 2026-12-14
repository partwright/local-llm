"""Fill the bundled rules' {{user_context}} placeholders from the owner's context, at build: the
serving Mac gets the filled rules and no copy of the context file.

    PYTHONPATH=<bundle>/app python tools/render_context.py <lab>/tools/user-context <rules dir>
"""

import sys
from collections.abc import Callable
from pathlib import Path

from local_llm.prompt import Rules


def fill(rules_dir: Path, render: Callable[[str], str]) -> list[Path]:
    """Render every replacement that holds a placeholder; returns the files it changed."""
    changed = []
    for path in sorted(rules_dir.glob("*/*.toml")):
        rules = Rules.load(path)
        held = [r for r in rules.replace.values() if "{{user_context" in r.replacement]
        for rule in held:
            rule.replacement = render(rule.replacement)
        if held:
            about = path.read_text().partition("\n")[0].removeprefix("# ")
            path.write_text(rules.dump(about))
            changed.append(path)
    return changed


def main() -> None:
    sys.path.insert(0, sys.argv[1])
    import user_context  # the lab's renderer: fails on a missing file or an empty context

    for path in fill(Path(sys.argv[2]), lambda text: user_context.render(text)):
        print(f"user context rendered into {path.parent.name}/{path.name}")


if __name__ == "__main__":
    main()
