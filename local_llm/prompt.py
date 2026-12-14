"""Claude's system prompt rewritten for the local model. Sections are keyed by XML tag path or
Markdown heading; rules kept per client entrypoint and version replace them, edit lines by pattern,
and a request whose sections drifted from the version's recorded ones gets a report appended to its
reply."""

from __future__ import annotations

import difflib
import hashlib
import json
import logging
import re
import shutil
import time
import tomllib
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict, cast

Json = dict[str, Any]
log = logging.getLogger(__name__)

BILLING = "x-anthropic-billing-header:"  # Anthropic's billing metadata, per-conversation suffix
NOTE_MARK = "#### local-llm: Claude's system prompt drifted"
BUNDLED = Path(__file__).parent / "prompt_rules"  # reviewed rules, shipped in the app
RULES_DIR = "prompt_rules"  # in the state directory: versions copied at runtime
REPORTS_DIR = "prompt_drift"  # in logs/
DIFF_CONTEXT = 1

_OPEN = re.compile(r"[ \t]*<([A-Za-z_][\w-]*)(?:\s[^<>]*)?>[ \t]*")
_CLOSE = re.compile(r"[ \t]*</([A-Za-z_][\w-]*)>[ \t]*")
_HEADING = re.compile(r"(#{1,2}) \S.*")
_WORD = re.compile(r"\w+")
# A path on the client's machine: its home and session ids differ per user and conversation.
LOCAL_PATH = re.compile(r"/(?:Users|home)/[^\s`'\"<>(),]*[^\s`'\"<>(),.:;]")
_ID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){0,3}(?:-[0-9a-f]{12})?")


@dataclass(frozen=True)
class Section:
    key: str  # tag path such as claude_behavior/knowledge_cutoff, or the heading line
    start: int
    end: int


def sections(text: str) -> list[Section]:
    """XML elements whose tags stand on their own lines, and top-level `#`/`##` headings up to
    the next heading of their level; fenced code is skipped, unclosed tags are not sections."""
    found: list[Section] = []
    tags: list[tuple[str, int]] = []
    heads: list[tuple[int, str, int]] = []
    fenced = False
    pos = 0
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        end = pos + len(line)
        if body.lstrip().startswith("```"):
            fenced = not fenced
        elif fenced:
            pass
        elif m := _OPEN.fullmatch(body):
            tags.append((m.group(1), pos))
        elif (m := _CLOSE.fullmatch(body)) and any(t == m.group(1) for t, _ in tags):
            while tags:
                tag, start = tags.pop()
                if tag == m.group(1):
                    found.append(Section("/".join([*(t for t, _ in tags), tag]), start, end))
                    break
        elif not tags and (m := _HEADING.fullmatch(body)):
            level = len(m.group(1))
            while heads and heads[-1][0] >= level:
                _, key, start = heads.pop()
                found.append(Section(key, start, pos))
            heads.append((level, body, pos))
        pos = end
    found += [Section(key, start, pos) for _, key, start in heads]
    return sorted(found, key=lambda s: s.start)


def mask(text: str) -> str:
    """Local paths as `<session>/<what follows the last id>`, or `<local path>` with none, so a
    rules file names no machine and a new conversation drifts nothing."""

    def one(m: re.Match[str]) -> str:
        parts = m.group(0).split("/")
        ids = [i for i, p in enumerate(parts) if _ID.fullmatch(p)]
        return "/".join(["<session>", *parts[ids[-1] + 1 :]]) if ids else "<local path>"

    return LOCAL_PATH.sub(one, text)


def distance(expected: str, got: str) -> float:
    """Jaccard distance of the two texts' word sets: 0 the same words, 1 none shared."""
    a, b = set(_WORD.findall(expected.lower())), set(_WORD.findall(got.lower()))
    return 1 - len(a & b) / len(a | b) if a | b else 0.0


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(p) if p.isdigit() else -1 for p in version.split("."))


def client_of(header: str) -> tuple[str, str] | None:
    """(entrypoint, version) from the billing header; its fourth version part is a per-request
    fingerprint and is left out."""
    fields = dict(
        p.strip().split("=", 1) for p in header.removeprefix(BILLING).split(";") if "=" in p
    )
    version, entrypoint = fields.get("cc_version"), fields.get("cc_entrypoint")
    if not version or not entrypoint or "/" in entrypoint:
        return None
    return entrypoint, ".".join(version.split(".")[:3])


def _toml_pattern(s: str) -> str:
    return f"'{s}'" if "'" not in s and "\n" not in s else _toml_str(s)


def _toml_str(s: str) -> str:
    if "\n" not in s:
        return json.dumps(s, ensure_ascii=False)
    body = s.replace("\\", "\\\\").replace('"""', '""\\"')
    body = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", lambda m: f"\\u{ord(m.group()):04x}", body)
    return '"""\n' + body + '"""'


@dataclass
class Rule:
    expected: str  # the section as this version sends it; empty until recorded
    replacement: str  # what the model reads instead; empty drops the section


@dataclass(frozen=True)
class Rename:
    """A whole word swapped everywhere in the system prompt, except inside the kept phrases."""

    old: str
    new: str
    keep: list[str] = field(default_factory=list)  # product names that start with the word

    def apply(self, text: str) -> str:
        rest = [re.escape(k.removeprefix(self.old)) for k in self.keep if k.startswith(self.old)]
        skip = f"(?!{'|'.join(rest)})" if rest else ""
        return re.sub(rf"\b{re.escape(self.old)}\b{skip}", self.new, text)


@dataclass(frozen=True)
class Edit:
    """A regex over the whole system prompt, for text no section holds alone; a pattern, not a
    copy, so a model name or path the app changes still matches."""

    pattern: str
    replacement: str  # literal; empty deletes

    def apply(self, text: str) -> tuple[str, int]:
        return re.subn(self.pattern, lambda _: self.replacement, text)


@dataclass
class Rules:
    sections: list[str]  # every key this version sends, in order
    replace: dict[str, Rule] = field(default_factory=dict)
    rename: Rename | None = None
    edit: list[Edit] = field(default_factory=list)

    @staticmethod
    def load(path: Path) -> Rules:
        raw = tomllib.loads(path.read_text())
        return Rules(
            sections=list(raw.get("sections", [])),
            replace={
                k: Rule(v.get("expected", ""), v.get("replacement", ""))
                for k, v in raw.get("replace", {}).items()
            },
            rename=Rename(**raw["rename"]) if "rename" in raw else None,
            edit=[Edit(**e) for e in raw.get("edit", [])],
        )

    def dump(self, about: str) -> str:
        lines = [f"# {about}", "", "sections = ["]
        lines += [f"  {_toml_str(k)}," for k in self.sections]
        lines.append("]")
        if self.rename:
            keep = ", ".join(_toml_str(k) for k in self.rename.keep)
            lines += ["", "[rename]", f"old = {_toml_str(self.rename.old)}"]
            lines += [f"new = {_toml_str(self.rename.new)}", f"keep = [{keep}]"]
        for e in self.edit:
            lines += ["", "[[edit]]", f"pattern = {_toml_pattern(e.pattern)}"]
            lines.append(f"replacement = {_toml_str(e.replacement)}")
        for key, rule in self.replace.items():
            lines += ["", f"[replace.{_toml_str(key)}]"]
            lines.append(f"expected = {_toml_str(rule.expected)}")
            lines.append(f"replacement = {_toml_str(rule.replacement)}")
        return "\n".join(lines) + "\n"

    def record(self, texts: list[str]) -> list[str]:
        """Take the sections and each rule's expected text from a request's system blocks;
        returns the rule keys it no longer sends."""
        found = [(s, t) for t in texts for s in sections(t)]
        self.sections = list(dict.fromkeys(s.key for s, _ in found))
        gone = []
        for key, rule in self.replace.items():
            got = [t[s.start : s.end] for s, t in found if s.key == key]
            if got:
                rule.expected = mask("".join(got))
            else:
                gone.append(key)
        return gone


@dataclass(frozen=True)
class Changed:
    key: str
    distance: float
    expected: str
    got: str


@dataclass
class Drift:
    rules: str  # entrypoint/version
    path: Path
    copied_from: str | None
    new: list[str]
    missing: list[str]
    changed: list[Changed]
    unmatched: list[str] = field(default_factory=list)  # edit patterns that found nothing

    def __bool__(self) -> bool:
        return bool(self.copied_from or self.new or self.missing or self.changed or self.unmatched)

    def markdown(self, max_distance: float, report: Path | None = None) -> str:
        out = [NOTE_MARK, ""]
        origin = f", copied from `{self.copied_from}`" if self.copied_from else ""
        out.append(
            f"Rules `{self.rules}`{origin}, in `{self.path}`; the replacements still apply."
            + (f" Report and request: `{report}`." if report else "")
        )
        out.append("")
        if self.new:
            out.append("- New sections: " + ", ".join(f"`{k}`" for k in self.new))
        if self.missing:
            out.append("- Missing sections: " + ", ".join(f"`{k}`" for k in self.missing))
        if self.unmatched:
            out.append(
                "- Edits that matched nothing: " + ", ".join(f"`{p}`" for p in self.unmatched)
            )
        for c in self.changed:
            out += ["", f"`{c.key}` differs by {c.distance:.2f} (limit {max_distance:.2f}):"]
            diff = difflib.unified_diff(
                c.expected.splitlines(),
                c.got.splitlines(),
                "expected",
                "got",
                n=DIFF_CONTEXT,
                lineterm="",
            )
            out += ["", "```diff", *diff, "```"]
        return "\n".join(out) + "\n"


class RulesStats(TypedDict):
    rules: str
    requests: int
    drifted: int
    drifting: bool  # the latest request drifted: the rules file still needs a look
    last_request: float  # unix time
    last_drift: float | None  # unix time
    last_report: str | None


class PromptRules:
    def __init__(
        self, state: Path, logs: Path, max_distance: float, bundled: Path = BUNDLED
    ) -> None:
        self._roots = (bundled, state / RULES_DIR)  # reviewed first
        self._reports = logs / REPORTS_DIR
        self._max = max_distance
        self._cache: dict[Path, tuple[float, Rules]] = {}
        self._stats: dict[str, RulesStats] = {}

    @property
    def max_distance(self) -> float:
        return self._max

    def stats(self) -> list[RulesStats]:
        return list(self._stats.values())

    def _load(self, path: Path) -> Rules:
        mtime = path.stat().st_mtime
        cached = self._cache.get(path)
        if cached and cached[0] == mtime:
            return cached[1]
        rules = Rules.load(path)
        self._cache[path] = (mtime, rules)
        return rules

    def _find(self, entrypoint: str, version: str, texts: list[str]) -> tuple[Path, str | None]:
        """The version's rules file; a version seen first gets a copy of the latest one, an
        entrypoint seen first a file recording its sections and no rules."""
        name = f"{version}.toml"
        for root in self._roots:
            if (root / entrypoint / name).exists():
                return root / entrypoint / name, None
        known = sorted(
            (p for root in self._roots for p in (root / entrypoint).glob("*.toml")),
            key=lambda p: _version_key(p.stem),
        )
        target = self._roots[1] / entrypoint / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if known:
            shutil.copyfile(known[-1], target)
            log.warning("prompt rules %s/%s copied from %s", entrypoint, version, known[-1].stem)
            return target, known[-1].stem
        rules = Rules([])
        rules.record(texts)
        target.write_text(rules.dump(f"{entrypoint} {version}: sections recorded, no rules yet"))
        log.info("prompt rules %s/%s recorded, no rules", entrypoint, version)
        return target, None

    def rewrite(self, body: Json) -> tuple[Drift | None, str | None]:
        """Drop the billing header, apply the client version's rules to the system blocks;
        returns the drift and, when there is one, the report's Markdown."""
        system = body.get("system")
        if not isinstance(system, list):
            return None, None
        blocks = cast(list[Any], system)
        header = next(
            (
                b
                for b in blocks
                if isinstance(b, dict) and str(b.get("text", "")).startswith(BILLING)
            ),
            None,
        )
        if header is None:
            return None, None
        original = json.dumps(blocks, ensure_ascii=False, indent=1)
        blocks.remove(header)
        client = client_of(str(header["text"]))
        if client is None:
            return None, None
        texts = [
            b["text"] for b in blocks if isinstance(b, dict) and isinstance(b.get("text"), str)
        ]
        path, copied_from = self._find(*client, texts)
        rules = self._load(path)

        present: list[str] = []
        got: dict[str, list[str]] = {}
        hits = [0] * len(rules.edit)
        for b in blocks:
            if not (isinstance(b, dict) and isinstance(b.get("text"), str)):
                continue
            text: str = b["text"]
            found = sections(text)
            present += [s.key for s in found]
            for s in found:
                if s.key in rules.replace:
                    got.setdefault(s.key, []).append(text[s.start : s.end])
            b["text"] = _replace(text, found, rules.replace)
            for i, edit in enumerate(rules.edit):
                b["text"], n = edit.apply(b["text"])
                hits[i] += n
            if rules.rename:
                b["text"] = rules.rename.apply(b["text"])

        listed, seen = set(rules.sections), set(present)
        changed = []
        for key, parts in got.items():
            expected, now = rules.replace[key].expected, mask("".join(parts))
            d = distance(expected, now)
            if d > self._max:
                changed.append(Changed(key, d, expected, now))
        name = "/".join(client)
        drift = Drift(
            rules=name,
            path=path,
            copied_from=copied_from,
            new=[k for k in dict.fromkeys(present) if k not in listed],
            missing=[k for k in rules.sections if k not in seen],
            changed=changed,
            unmatched=[e.pattern for e, n in zip(rules.edit, hits, strict=True) if not n],
        )
        stats = self._stats.setdefault(
            name,
            RulesStats(
                rules=name,
                requests=0,
                drifted=0,
                drifting=False,
                last_request=0.0,
                last_drift=None,
                last_report=None,
            ),
        )
        stats["requests"] += 1
        stats["last_request"] = time.time()
        stats["drifting"] = bool(drift)
        if not drift:
            return drift, None
        stats["drifted"] += 1
        stats["last_drift"] = time.time()
        note = drift.markdown(self._max)
        report = self._write_report(name, note, original)
        stats["last_report"] = str(report)
        return drift, drift.markdown(self._max, report)

    def _write_report(self, name: str, note: str, original: str) -> Path:
        """One file per distinct drift, the request's system blocks beside it for refresh."""
        digest = hashlib.sha256(note.encode()).hexdigest()[:8]
        report = self._reports / f"{name.replace('/', '_')}_{digest}.md"
        if not report.exists():
            self._reports.mkdir(parents=True, exist_ok=True)
            report.write_text(note)
            report.with_suffix(".system.json").write_text(original)
            log.warning(
                "prompt %s drifted past drift_max_distance %.2f: %s", name, self._max, report
            )
        return report


def _replace(text: str, found: list[Section], rules: dict[str, Rule]) -> str:
    out: list[str] = []
    pos = 0
    for s in found:
        if s.key in rules and s.start >= pos:  # one inside a replaced section went with it
            out += [text[pos : s.start], rules[s.key].replacement]
            pos = s.end
    return "".join(out) + text[pos:]


def first_turn(body: Json) -> bool:
    return not any(
        isinstance(m, dict) and m.get("role") == "assistant" for m in body.get("messages") or []
    )


def strip_notes(body: Json) -> int:
    """Drift reports the proxy appended to earlier replies, cut from the history the client
    sends back: the model never wrote them, and the saved slot state lacks them."""
    cut = 0
    for m in body.get("messages") or []:
        if not (isinstance(m, dict) and m.get("role") == "assistant"):
            continue
        content = m.get("content")
        if isinstance(content, str) and NOTE_MARK in content:
            m["content"] = content[: content.index(NOTE_MARK)].rstrip()
            cut += 1
        elif isinstance(content, list):
            kept = []
            for b in content:
                text = b.get("text") if isinstance(b, dict) else None
                if isinstance(text, str) and NOTE_MARK in text:
                    cut += 1
                    text = text[: text.index(NOTE_MARK)].rstrip()
                    if not text:
                        continue
                    b = {**b, "text": text}
                kept.append(b)
            m["content"] = kept
    return cut


def _event(kind: str, data: Json) -> bytes:
    return f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n".encode()


async def append_note(
    chunks: AsyncIterator[bytes], note: str, stream: bool
) -> AsyncIterator[bytes]:
    """The reply with one more text block: before `message_delta` in a stream, at the end of
    `content` otherwise."""
    if not stream:
        raw = b"".join([c async for c in chunks])
        reply = json.loads(raw)
        reply.setdefault("content", []).append({"type": "text", "text": note})
        yield json.dumps(reply).encode()
        return
    buf = b""
    last = -1
    pending = True
    async for chunk in chunks:
        buf += chunk
        while b"\n\n" in buf:
            event, buf = buf.split(b"\n\n", 1)
            if pending:
                data = _data(event)
                if data.get("type") == "content_block_start":
                    last = max(last, int(data.get("index", 0)))
                elif data.get("type") == "message_delta":
                    i = last + 1
                    yield _event(
                        "content_block_start",
                        {"index": i, "content_block": {"type": "text", "text": ""}},
                    )
                    yield _event(
                        "content_block_delta",
                        {"index": i, "delta": {"type": "text_delta", "text": note}},
                    )
                    yield _event("content_block_stop", {"index": i})
                    pending = False
            yield event + b"\n\n"
    if buf:
        yield buf


def _data(event: bytes) -> Json:
    for line in event.decode(errors="replace").splitlines():
        if line.startswith("data:"):
            try:
                parsed = json.loads(line[5:])
            except ValueError:
                return {}
            return parsed if isinstance(parsed, dict) else {}
    return {}
