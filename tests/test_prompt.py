"""Claude's system prompt by rules: sections, drift, version copies, the report in the reply."""

import asyncio
import json
import tomllib
from collections.abc import AsyncIterator
from pathlib import Path

from local_llm.prompt import (
    BILLING,
    BUNDLED,
    LOCAL_PATH,
    NOTE_MARK,
    Edit,
    PromptRules,
    Rename,
    Rule,
    Rules,
    _toml_str,
    append_note,
    client_of,
    distance,
    first_turn,
    mask,
    sections,
    strip_notes,
)
from tools.render_context import fill

TEXT = """<a>
intro
<b>
keep me
</b>
<c attr="1">
drop me
</c>
</a>
```
## not a heading
<a>
```
# top
<d>
inside top
</d>
## one
first part
## two
second part
<open>
never closed
"""


def keys(text: str) -> list[str]:
    return [s.key for s in sections(text)]


def body(version: str = "2.1.1", text: str = TEXT, entry: str = "agent") -> dict:
    header = f"{BILLING} cc_version={version}.f00; cc_entrypoint={entry};"
    return {
        "system": [{"type": "text", "text": header}, {"type": "text", "text": text}],
        "messages": [{"role": "user", "content": "hi"}],
    }


def rules_dir(root: Path, replace: dict[str, Rule], version: str = "2.1.1") -> Path:
    rules = Rules(keys(TEXT), replace)
    path = root / "agent" / f"{version}.toml"
    path.parent.mkdir(parents=True)
    path.write_text(rules.dump("test"))
    return root


def expected(key: str) -> str:
    (s,) = [s for s in sections(TEXT) if s.key == key]
    return TEXT[s.start : s.end]


def test_sections_nest_tags_and_headings_skip_fences_and_unclosed() -> None:
    assert keys(TEXT) == ["a", "a/b", "a/c", "# top", "d", "## one", "## two"]
    one = next(s for s in sections(TEXT) if s.key == "## one")
    assert TEXT[one.start : one.end] == "## one\nfirst part\n"


def test_distance_is_jaccard_of_words() -> None:
    assert distance("a b c", "c b a a") == 0
    assert distance("a b", "c d") == 1
    assert distance("a b c d", "a b c e") == 1 - 3 / 5


def test_client_drops_the_fingerprint() -> None:
    assert client_of(f"{BILLING} cc_version=2.1.345.3db; cc_entrypoint=local-agent;") == (
        "local-agent",
        "2.1.345",
    )
    assert client_of(f"{BILLING} cc_entrypoint=x;") is None


def test_toml_strings_round_trip() -> None:
    for s in ['plain "q" \\ x', 'multi\nline """ and \\n \t tab\r\x01 ends ""', 'end"\n"']:
        assert tomllib.loads(f"v = {_toml_str(s)}")["v"] == s


def test_rules_replace_and_drop_billing_without_drift(tmp_path: Path) -> None:
    bundled = rules_dir(
        tmp_path / "b",
        {"a/c": Rule(expected("a/c"), ""), "## one": Rule(expected("## one"), "## one\nnew\n")},
    )
    prompt = PromptRules(tmp_path / "s", tmp_path / "logs", 0.1, bundled)
    b = body()
    drift, note = prompt.rewrite(b)
    assert drift is not None and not drift and note is None
    (block,) = b["system"]
    assert "drop me" not in block["text"] and "keep me" in block["text"]
    assert "## one\nnew\n## two" in block["text"]
    assert prompt.stats()[0]["requests"] == 1 and prompt.stats()[0]["drifted"] == 0


def test_rename_swaps_the_word_but_not_product_names_or_paths(tmp_path: Path) -> None:
    rename = Rename("Claude", "Qwen", ["Claude Code", "Claude desktop"])
    text = "Claude is not Claude Code; Claude's app is the Claude desktop app in claude_local/."
    assert rename.apply(text) == (
        "Qwen is not Claude Code; Qwen's app is the Claude desktop app in claude_local/."
    )
    rules = Rules(["a"], rename=rename)
    path = tmp_path / "r.toml"
    path.write_text(rules.dump("test"))
    assert Rules.load(path).rename == rename


def test_edits_match_by_pattern_and_drift_when_one_finds_nothing(tmp_path: Path) -> None:
    edits = [Edit(r"first \w+", "1st $1 \\1"), Edit(r"gone \d", "")]
    rules = Rules(keys(TEXT), edit=edits)
    path = tmp_path / "b" / "agent" / "2.1.1.toml"
    path.parent.mkdir(parents=True)
    path.write_text(rules.dump("test"))
    assert Rules.load(path).edit == edits
    prompt = PromptRules(tmp_path / "s", tmp_path / "logs", 0.1, tmp_path / "b")
    b = body()
    drift, note = prompt.rewrite(b)
    assert "## one\n1st $1 \\1\n" in b["system"][0]["text"]
    assert drift and drift.unmatched == [r"gone \d"] and note and r"`gone \d`" in note


def test_changed_new_and_missing_sections_drift_and_still_replace(tmp_path: Path) -> None:
    bundled = rules_dir(tmp_path / "b", {"## two": Rule("second part was longer here", "")})
    prompt = PromptRules(tmp_path / "s", tmp_path / "logs", 0.1, bundled)
    b = body(text=TEXT.replace("<d>\ninside top\n</d>\n", "<e>\nnew\n</e>\n"))
    drift, note = prompt.rewrite(b)
    assert drift and drift.new == ["e"] and drift.missing == ["d"]
    assert [c.key for c in drift.changed] == ["## two"]
    assert "second part" not in b["system"][0]["text"]
    assert note is not None and note.startswith(NOTE_MARK) and "```diff" in note
    (report,) = (tmp_path / "logs" / "prompt_drift").glob("*.md")
    assert report.with_suffix(".system.json").exists() and str(report) in note
    stats = prompt.stats()[0]
    assert stats["drifted"] == 1 and stats["last_report"] == str(report)


def test_new_version_copies_the_latest_and_reports_it(tmp_path: Path) -> None:
    bundled = rules_dir(tmp_path / "b", {"a/c": Rule(expected("a/c"), "")})
    (bundled / "agent" / "2.1.0.toml").write_text('sections = ["zzz"]\n')
    prompt = PromptRules(tmp_path / "s", tmp_path / "logs", 0.1, bundled)
    b = body("2.1.10")
    drift, _ = prompt.rewrite(b)
    assert drift and drift.copied_from == "2.1.1" and not drift.new and not drift.missing
    assert "drop me" not in b["system"][0]["text"]
    assert (tmp_path / "s" / "prompt_rules" / "agent" / "2.1.10.toml").exists()


def test_new_entrypoint_records_its_sections_without_rules(tmp_path: Path) -> None:
    prompt = PromptRules(tmp_path / "s", tmp_path / "logs", 0.1, tmp_path / "b")
    drift, note = prompt.rewrite(body(entry="cli"))
    assert drift is not None and not drift and note is None
    saved = Rules.load(tmp_path / "s" / "prompt_rules" / "cli" / "2.1.1.toml")
    assert saved.sections == keys(TEXT) and saved.replace == {}


def test_local_paths_masked_to_what_follows_the_session() -> None:
    base = "/Users/someone/x/local-agent-mode-sessions"
    text = (
        f"Copy to {base}/ae21e301/00000000/1d3e527d/outputs, then read "
        f"`{base}/skills-plugin/00000000-0000-4000-8000-000000000001/ae21e301-2ba5-4776-a8da-"
        "82db397fbe33/skills/pdf/SKILL.md` and /home/u/notes."
    )
    assert mask(text) == (
        "Copy to <session>/outputs, then read `<session>/skills/pdf/SKILL.md` and <local path>."
    )


def test_bundled_rules_are_canonical_and_name_no_machine() -> None:
    files = sorted(BUNDLED.glob("*/*.toml"))
    assert files
    for path in files:
        raw = path.read_text()
        rules = Rules.load(path)
        assert not LOCAL_PATH.search(raw), f"{path.name}: a local path; record it through mask()"
        assert rules.replace and all(k in rules.sections for k in rules.replace), path.name
        assert all(r.expected for r in rules.replace.values()), path.name
        assert rules.dump(raw.splitlines()[0].removeprefix("# ")) == raw, (
            f"{path.name}: not canonical"
        )


def test_notes_cut_from_history_and_first_turn() -> None:
    b = {
        "messages": [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "answer"},
                    {"type": "text", "text": NOTE_MARK + "\nreport"},
                ],
            },
            {"role": "assistant", "content": "x\n\n" + NOTE_MARK + "\nr"},
        ]
    }
    assert first_turn({"messages": b["messages"][:1]}) and not first_turn(b)
    assert strip_notes(b) == 2
    assert b["messages"][1]["content"] == [{"type": "text", "text": "answer"}]
    assert b["messages"][2]["content"] == "x"


async def _from(parts: list[bytes]) -> AsyncIterator[bytes]:
    for p in parts:
        yield p


async def _join(it: AsyncIterator[bytes]) -> bytes:
    return b"".join([c async for c in it])


def test_note_lands_before_message_delta_in_a_stream_and_last_in_json() -> None:
    def ev(kind: str, **data) -> bytes:
        return f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n".encode()

    raw = ev("message_start") + ev("content_block_start", index=1) + ev("message_delta")
    out = asyncio.run(_join(append_note(_from([raw[:30], raw[30:]]), "NOTE", True)))
    events = [json.loads(e.split("data: ")[1]) for e in out.decode().strip().split("\n\n")]
    assert [e["type"] for e in events] == [
        "message_start",
        "content_block_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
    ]
    assert events[2]["index"] == 2 and events[3]["delta"]["text"] == "NOTE"
    reply = asyncio.run(_join(append_note(_from([b'{"content": []}']), "NOTE", False)))
    assert json.loads(reply)["content"] == [{"type": "text", "text": "NOTE"}]


def test_context_filled_at_build_only_where_a_placeholder_is(tmp_path: Path) -> None:
    held = Rule("x", "# About the user\n\n{{user_context?}}\n")
    plain = Rule("y", "no placeholder")
    rules_dir(tmp_path, {"a/c": held, "## one": plain})
    (other := tmp_path / "other").mkdir()
    (other / "1.0.0.toml").write_text(Rules(["z"]).dump("untouched"))
    changed = fill(tmp_path, lambda t: t.replace("{{user_context?}}", "about_me: tests"))
    assert [p.parent.name for p in changed] == ["agent"]
    (path,) = changed
    replace = Rules.load(path).replace
    assert replace["a/c"].replacement == "# About the user\n\nabout_me: tests\n"
    assert replace["## one"].replacement == "no placeholder"
    assert path.read_text().startswith("# ")
