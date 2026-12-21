"""Replay the speaker's real first model calls on a llama-server, the prompt prefix restored from a
slot file, and compare the first move with the one gpt made: docs/bench.md.

bench.py run <trajectories> <base url> <out.jsonl> [--kwargs JSON] [--memory-in-prefix] [--state]
    [--examples FILE] [--limit N]
bench.py summary <trajectories> <out.jsonl>...
"""

import argparse
import itertools
import json
import pathlib
import re
import statistics
import sys
import time
import urllib.request

SLOT_FILE = "alisa-prefix.bin"
# The agent's speech.min_part_chars: a shorter part waits for the next sentence.
MIN_PART = 12
SENTENCE_END = re.compile(r"[.!?…](\s|$)")
MEMORY_HEAD = "Память о пользователе"
NOW_HEAD = "Сейчас"
LAMPS_HEADS = ("Лампы:", "Состояние ламп")
# Hosted search has no local twin; a function tool stands in for it.
WEB_SEARCH = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web; use for news, weather, prices, facts after your cutoff.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}
TALK = "talk"


def post(base: str, path: str, body: dict) -> dict:
    req = urllib.request.Request(
        base + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def tools_of(prompt: dict) -> list[dict]:
    out = []
    for t in prompt["tools"]:
        if t.get("type") == "web_search":
            out.append(WEB_SEARCH)
            continue
        fn = {k: t[k] for k in ("name", "description", "parameters") if k in t}
        out.append({"type": "function", "function": fn})
    return out


def requests_of(root: pathlib.Path) -> tuple[dict, list[dict]]:
    """Every prompt and every answered turn's first call, oldest first."""
    prompts, rows = {}, []
    for f in sorted(root.rglob("*.json")):
        d = json.loads(f.read_text())
        prompts.update(d["prompts"])
        for t in d["turns"]:
            calls = [c for c in t["calls"] if c.get("usage")]
            if calls:
                first, last = calls[0], calls[-1]
                asked = max(i for i, x in enumerate(last["input"]) if x.get("role") == "user")
                rows.append(
                    {
                        "conv": f.stem,
                        "at": t["at"],
                        "heard": t["heard"],
                        "prompt": first["prompt"],
                        "input": first["input"],
                        "gpt": first["output"],
                        # The whole turn after the request: calls, their outputs, the answer.
                        "turn": last["input"][asked + 1 :] + last["output"],
                    }
                )
    rows.sort(key=lambda r: r["at"])
    return prompts, rows


def gpt_move(output: list[dict]) -> str:
    for o in output:
        if o.get("type") == "function_call":
            return o["name"]
        if o.get("type") == "web_search_call":
            return "web_search"
    return TALK


def messages_of(
    instructions: str, items: list[dict], memory_in_prefix: bool = False, examples: list[dict] = ()
) -> list[dict]:
    """Instructions alone in the system turn, the turn's context on its last user message, so the
    system turn and the tools stay one prefix. With memory_in_prefix the memory is already in
    instructions and each turn's own copy is dropped."""
    context = "\n\n".join(
        i["content"]
        for i in items
        if i.get("role") == "system"
        and not (memory_in_prefix and i["content"].startswith(MEMORY_HEAD))
    )
    msgs = [{"role": "system", "content": instructions}, *examples]
    rest = [i for i in items if i.get("role") in ("user", "assistant")]
    for n, i in enumerate(rest):
        content = i["content"]
        if not isinstance(content, str):
            content = "".join(p.get("text", "") for p in content)
        if n == len(rest) - 1:
            content = f"{context}\n\n{content}"
        msgs.append({"role": i["role"], "content": content})
    return msgs


def text_of(content: str | list[dict]) -> str:
    return content if isinstance(content, str) else "".join(p.get("text", "") for p in content)


def chat_of(items: list[dict]) -> list[dict]:
    """A turn's Responses items as chat messages; hosted search keeps only its answer."""
    out: list[dict] = []
    for i in items:
        kind = i.get("type")
        if kind == "function_call":
            fn = {"name": i["name"], "arguments": i["arguments"]}
            call = {"id": i["call_id"], "type": "function", "function": fn}
            if out and out[-1].get("tool_calls") and not out[-1]["content"]:
                out[-1]["tool_calls"].append(call)
            else:
                out.append({"role": "assistant", "content": "", "tool_calls": [call]})
        elif kind == "function_call_output":
            out.append(
                {"role": "tool", "tool_call_id": i["call_id"], "content": text_of(i["output"])}
            )
        elif i.get("role") == "user":
            out.append({"role": "user", "content": text_of(i["content"])})
        elif i.get("role") == "assistant" and (text := text_of(i["content"])):
            out.append({"role": "assistant", "content": text})
    return out


def blocks_of(context: str) -> list[str]:
    """The clock line, the timers, the lamps."""
    lines = context.split("\n")
    cut = next((n for n, line in enumerate(lines) if line.startswith(LAMPS_HEADS)), len(lines))
    return [lines[0], "\n".join(lines[1:cut]), "\n".join(lines[cut:])]


def changed_lines(old: str, new: str) -> str:
    """The lamps whose line changed, under the block's heading; all of them the first time."""
    if not old:
        return new
    head, *lines = new.split("\n")
    seen = set(old.split("\n"))
    fresh = [line for line in lines if line not in seen]
    return "\n".join([head, *fresh]) if fresh else ""


def context_of(items: list[dict]) -> str:
    """The turn's clock, timers and lamps; the memory stays in the prefix."""
    return next(
        i["content"]
        for i in items
        if i.get("role") == "system" and i["content"].startswith(NOW_HEAD)
    )


def conversation(
    instructions: str, rows: list[dict], examples: list[dict] = ()
) -> list[tuple[list[dict], dict]]:
    """Each request of one conversation as the next in an append-only chat: the earlier turns
    whole, calls included, and of the context only the clock and the blocks that changed."""
    msgs = [{"role": "system", "content": instructions}, *examples]
    sent = ["", "", ""]
    out = []
    for row in rows:
        blocks = blocks_of(context_of(row["input"]))
        timers = blocks[1] if blocks[1] != sent[1] else ""
        lamps = changed_lines(sent[2], blocks[2])
        new = [blocks[0], timers, lamps]
        sent = blocks
        user = {"role": "user", "content": "\n".join(b for b in new if b) + "\n\n" + row["heard"]}
        out.append(([*msgs, user], row))
        msgs += [user, *chat_of(row["turn"])]
    return out


def common_prefix(a: str, b: str) -> str:
    n = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))
    return a[:n]


def warm_prefix(
    base: str, instructions: str, tools: list[dict], kwargs: dict, examples: list[dict] = ()
) -> dict:
    """Prefill the prefix every request shares and save the slot. Any chat template: the prefix is
    what two renders differing only in the user's words have in common."""

    def render(word: str) -> str:
        body = {
            "messages": messages_of(
                instructions, [{"role": "user", "content": word}], examples=examples
            ),
            "tools": tools,
            "chat_template_kwargs": kwargs,
        }
        return post(base, "/apply-template", body)["prompt"]

    prefix = common_prefix(render("MARK"), render("QZQZ"))
    t0 = time.monotonic()
    body = {"prompt": prefix, "n_predict": 0, "id_slot": 0, "cache_prompt": True}
    r = post(base, "/completion", body)
    prefill_s = time.monotonic() - t0
    save = post(base, "/slots/0?action=save", {"filename": SLOT_FILE})
    return {
        "prefix_tokens": r.get("tokens_evaluated"),
        "prefill_s": round(prefill_s, 2),
        "save_ms": round(save["timings"]["save_ms"]),
        "slot_bytes": save["n_written"],
    }


def run_one(
    base: str, msgs: list[dict], tools: list[dict], kwargs: dict, restore: bool = True
) -> dict:
    t0 = time.monotonic()
    if restore:
        post(base, "/slots/0?action=restore", {"filename": SLOT_FILE})
    restore_ms = (time.monotonic() - t0) * 1000
    body = {
        "messages": msgs,
        "tools": tools,
        "stream": True,
        "max_tokens": 300,
        "id_slot": 0,
        "cache_prompt": True,
        # Qwen's non-thinking defaults, for every model alike.
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "chat_template_kwargs": kwargs,
    }
    headers = {"Content-Type": "application/json"}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), headers)
    t0 = time.monotonic()
    first_token = first_sentence = None
    text, calls, timings = "", {}, {}
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            timings = chunk.get("timings") or timings
            for ch in chunk.get("choices", []):
                delta = ch.get("delta") or {}
                if first_token is None and (delta.get("content") or delta.get("tool_calls")):
                    first_token = time.monotonic() - t0
                text += delta.get("content") or ""
                for tc in delta.get("tool_calls") or []:
                    c = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                    fn = tc.get("function") or {}
                    c["name"] += fn.get("name") or ""
                    c["arguments"] += fn.get("arguments") or ""
            if first_sentence is None and SENTENCE_END.search(text, MIN_PART):
                first_sentence = time.monotonic() - t0
    total = time.monotonic() - t0
    if first_sentence is None and text and not calls:
        first_sentence = total

    def ms(s: float | None) -> int | None:
        return None if s is None else round(s * 1000)

    return {
        "restore_ms": round(restore_ms),
        "first_token_ms": ms(first_token),
        "first_sentence_ms": ms(first_sentence),
        "tool_call_ms": ms(total) if calls else None,
        "total_ms": ms(total),
        "prompt_n": timings.get("prompt_n"),
        "prompt_tps": timings.get("prompt_per_second"),
        "decode_tps": timings.get("predicted_per_second"),
        "text": text,
        "calls": list(calls.values()),
    }


def run(a: argparse.Namespace) -> None:
    prompts, rows = requests_of(a.trajectories)
    prompt = prompts[rows[-1]["prompt"]]
    tools = tools_of(prompt)
    kwargs = json.loads(a.kwargs)
    instructions = prompt["instructions"]
    examples = []
    if a.examples:
        exported = json.loads(a.examples.read_text())
        instructions += f"\n\n{exported['note']}" if exported["note"] else ""
        examples = chat_of(exported["items"])
    if a.memory_in_prefix or a.state:
        memory = [
            i["content"]
            for i in rows[-1]["input"]
            if i.get("role") == "system" and i["content"].startswith(MEMORY_HEAD)
        ]
        instructions += "".join(f"\n\n{m}" for m in memory)
    warm = warm_prefix(a.base, instructions, tools, kwargs, examples)
    print("prefix:", warm)
    with a.out.open("w") as f:
        f.write(json.dumps({"warm": warm}) + "\n")
        rows = rows[: a.limit or None]
        if a.state:
            # The slot keeps the conversation: restored only at its start.
            plan = [
                (msgs, row, n == 0)
                for _, conv in itertools.groupby(rows, key=lambda r: r["conv"])
                for n, (msgs, row) in enumerate(conversation(instructions, list(conv), examples))
            ]
        else:
            plan = [
                (messages_of(instructions, r["input"], a.memory_in_prefix, examples), r, True)
                for r in rows
            ]
        for msgs, row, restore in plan:
            res = run_one(a.base, msgs, tools, kwargs, restore)
            line = {"heard": row["heard"], "restored": restore, **res}
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
            said = res["text"][:60].replace("\n", " ") or ",".join(c["name"] for c in res["calls"])
            took = res["first_sentence_ms"] or res["tool_call_ms"]
            print(f"{took} ms | {row['heard'][:30]} -> {said}")


def median(rows: list[dict], key: str) -> str:
    v = [r[key] for r in rows if r.get(key) is not None]
    return f"{statistics.median(v):.0f}" if v else "-"


def summary(a: argparse.Namespace) -> None:
    _, traj = requests_of(a.trajectories)
    for path in a.runs:
        rows = [json.loads(line) for line in path.open()][1:]
        if not rows:
            continue
        talk = [r for r in rows if not r["calls"]]
        tool = [r for r in rows if r["calls"]]
        ours = [r["calls"][0]["name"] if r["calls"] else TALK for r in rows]
        pairs = [(gpt_move(t["gpt"]), o) for t, o in zip(traj, ours, strict=False)]
        same = sum(g == o for g, o in pairs)
        # A tool where gpt only spoke, and words where gpt called a tool.
        over = sum(g == TALK != o for g, o in pairs)
        under = sum(o == TALK != g for g, o in pairs)
        print(
            f"{path.stem}: n {len(rows)}, suffix {median(rows, 'prompt_n')} tok, "
            f"restore {median(rows, 'restore_ms')} ms, "
            f"first sentence {median(talk, 'first_sentence_ms')} ms (n {len(talk)}), "
            f"tool call {median(tool, 'tool_call_ms')} ms (n {len(tool)}), prefill "
            f"{median(rows, 'prompt_tps')} tok/s, decode {median(rows, 'decode_tps')} tok/s, "
            f"same first move as gpt {same}/{len(rows)}, tool where gpt spoke {over}, "
            f"words where gpt called {under}"
        )
        later = [r for r in rows if r.get("restored") is False]
        if later:
            talk_later = [r for r in later if not r["calls"]]
            tool_later = [r for r in later if r["calls"]]
            print(
                f"  later turns of a conversation: n {len(later)}, suffix "
                f"{median(later, 'prompt_n')} tok, first sentence "
                f"{median(talk_later, 'first_sentence_ms')} ms (n {len(talk_later)}), tool call "
                f"{median(tool_later, 'tool_call_ms')} ms (n {len(tool_later)})"
            )
        if a.diff:
            for t, r, o in zip(traj, rows, ours, strict=False):
                if (g := gpt_move(t["gpt"])) != o:
                    print(f"  {r['heard'][:40]:40} gpt {g:14} ours {o:14} {r['text'][:60]!r}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    r = sub.add_parser("run")
    r.add_argument("trajectories", type=pathlib.Path)
    r.add_argument("base")
    r.add_argument("out", type=pathlib.Path)
    r.add_argument("--kwargs", default='{"enable_thinking": false}', help="chat_template_kwargs")
    r.add_argument("--memory-in-prefix", action="store_true")
    r.add_argument("--state", action="store_true", help="keep each conversation in the slot")
    r.add_argument(
        "--examples",
        type=pathlib.Path,
        help="alisa's examples as `python -m alisa.examples` prints them",
    )
    r.add_argument("--limit", type=int, default=0)
    r.set_defaults(fn=run)
    s = sub.add_parser("summary")
    s.add_argument("trajectories", type=pathlib.Path)
    s.add_argument("runs", type=pathlib.Path, nargs="+")
    s.add_argument("--diff", action="store_true", help="list where the first move differs")
    s.set_defaults(fn=summary)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
