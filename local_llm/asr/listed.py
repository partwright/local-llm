"""The replacement list as the owner reads and edits it, line by line: an edit rewrites its own line,
dropping that line's comment, and leaves every other line as it was. Port of coderote's Listed.kt;
the file functions are what the list's HTTP route calls."""

from __future__ import annotations

import logging
import os
import re
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

# The list shipped with the package, used until the owner's copy exists.
SEED = Path(__file__).with_name("replacements.txt")

MARKS = "|=#,"
# Java's \s: ASCII whitespace only, as the Kotlin splits.
_SPACES = re.compile(r"[ \t\n\x0b\f\r]+")
_LINES = re.compile(r"\r\n|\n|\r")

_lock = threading.Lock()


@dataclass(frozen=True)
class Listed:
    """One line: the spelling and its heard forms as written."""

    canonical: str
    heard: tuple[str, ...]


def lines(text: str) -> list[str]:
    """Kotlin's `lines()`: a trailing newline leaves an empty last line."""
    return _LINES.split(text)


def listed(text: str) -> list[Listed]:
    """The entries in order; comments, blank lines and lines without `=` are no entry."""
    return [e for e in map(_entry_of, lines(text)) if e]


def with_entry(text: str, entry: Listed, replacing: str | None = None) -> str:
    """`text` with `entry` in place of `replacing`'s line (default its own canonical), or after the
    last line when none; its heard forms sorted, case aside, and with none the line goes."""
    replacing = entry.canonical if replacing is None else replacing
    heard = clean_heard(entry.heard)
    canonical = _unmarked(entry.canonical).strip()
    line = f"{canonical} = {' | '.join(heard)}" if canonical and heard else None
    out = lines(text)
    at = next(
        (i for i, s in enumerate(out) if (e := _entry_of(s)) and e.canonical == replacing.strip()),
        -1,
    )
    if at >= 0:
        del out[at]
    if line is not None:
        last = max((i for i, s in enumerate(out) if s.strip()), default=-1)
        out.insert(at if at >= 0 else last + 1, line)
    return "\n".join(out)


def with_heard(text: str, canonical: str, heard: list[str] | tuple[str, ...]) -> str:
    """`text` with `heard` added to `canonical`'s line, which starts when there is none."""
    old = next((e.heard for e in listed(text) if e.canonical == canonical.strip()), ())
    return with_entry(text, Listed(canonical, (*old, *heard)))


def without_heard(text: str, canonical: str, heard: list[str] | tuple[str, ...]) -> str | None:
    """`text` without `heard` (case aside) on `canonical`'s line, or the whole line when `heard` is
    empty; None when no line has that spelling."""
    old = next((e for e in listed(text) if e.canonical == canonical), None)
    if old is None:
        return None
    gone = {h.lower() for h in heard}
    kept = tuple(h for h in old.heard if h.lower() not in gone) if heard else ()
    return with_entry(text, Listed(old.canonical, kept))


def clean_heard(heard: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """Trimmed, single-spaced, without the list's marks or the comma the owner's screen splits on,
    without repeats, sorted case aside."""
    seen: set[str] = set()
    out: list[str] = []
    for h in heard:
        h = _SPACES.sub(" ", _unmarked(h).strip())
        if h and h.lower() not in seen:
            seen.add(h.lower())
            out.append(h)
    return tuple(sorted(out, key=_case_aside))


# Files: the owner's copy at `path`, the seed until it exists.


def read(path: Path | None) -> str:
    """The owner's copy at `path`, or the seed when there is none."""
    return (path if path and path.exists() else SEED).read_text(encoding="utf-8")


def entries(path: Path | None) -> list[Listed]:
    return listed(read(path))


def edit(path: Path, entry: Listed, replacing: str | None = None) -> None:
    """Saves `entry` in place of `replacing`'s line, or as a new one; with no heard forms it goes."""
    with _lock:
        _save(path, with_entry(read(path), entry, replacing))


def add(path: Path, canonical: str, heard: list[str] | tuple[str, ...]) -> None:
    with _lock:
        _save(path, with_heard(read(path), canonical, heard))


def remove(path: Path, canonical: str, heard: list[str] | tuple[str, ...] = ()) -> bool:
    """Drops `heard` from `canonical`'s line, the line itself when `heard` is empty; False when the
    list has no such spelling."""
    with _lock:
        text = without_heard(read(path), canonical, heard)
        if text is None:
            log.info("replacement list: no entry %r to remove from", canonical)
            return False
        _save(path, text)
        return True


def reset(path: Path) -> None:
    """Drops the owner's copy: the seed rules again."""
    with _lock:
        path.unlink(missing_ok=True)
    log.info("replacement list reset to the seed")


def _save(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    log.info("replacement list saved: %d entries in %s", len(listed(text)), path)


def _entry_of(line: str) -> Listed | None:
    body = line.partition("#")[0].strip()
    if "=" not in body:
        return None
    canonical, _, rest = body.partition("=")
    canonical = canonical.strip()
    heard = tuple(h for h in (s.strip() for s in rest.split("|")) if h)
    return Listed(canonical, heard) if canonical and heard else None


def _unmarked(s: str) -> str:
    return "".join(c for c in s if c not in MARKS)


def _fold(c: str) -> str:
    # Java's CASE_INSENSITIVE_ORDER: per char, lower of upper, by the simple one-char mappings
    # (a longer upper case keeps the char; the one longer lower case, of "İ", starts with "i")
    u = c.upper()
    return (u if len(u) == 1 else c).lower()[0]


def _case_aside(s: str) -> str:
    return "".join(map(_fold, s))
