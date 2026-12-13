"""Does a slot file restore a hybrid model's state so the next turn reuses the prefix?

python3 tests/test_restore.py [base_url]  -> prints prompt_n / cache_n per step; PASS if the restored
turn reuses nearly the whole saved prompt.
"""

import json
import random
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:11435"
MODEL = "qwen4-128k"
SLOT = 0
FILE = "test_restore.bin"


def post(path: str, body: dict) -> dict:
    req = urllib.request.Request(
        BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    t = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.load(r)
    out["_s"] = round(time.time() - t, 2)
    return out


def chat(messages: list) -> dict:
    r = post("/v1/chat/completions", {
        "model": MODEL, "messages": messages, "max_tokens": 16, "id_slot": SLOT,
        "reasoning_effort": "off",
    })
    tm = r["timings"]
    print(f"  prompt_n {tm.get('prompt_n')}  cache_n {tm.get('cache_n')}  "
          f"prompt {tm.get('prompt_ms', 0) / 1000:.1f}s  total {r['_s']}s")
    return r


rng = random.Random(7)
vocab = ["gradle", "module", "resolve", "cache", "test", "kotlin", "patch", "service"]
prefix = " ".join(f"{rng.choice(vocab)}{rng.randint(0, 9999)}" for _ in range(1500))
first = [{"role": "user", "content": prefix + "\nSay OK."}]

print("1 cold turn")
r1 = chat(first)
n_saved = r1["timings"]["prompt_n"]
second = [*first, {"role": "assistant", "content": r1["choices"][0]["message"]["content"]},
          {"role": "user", "content": "Now say DONE."}]

print("2 save")
s = post(f"/slots/{SLOT}?action=save", {"filename": FILE})
print(f"  n_saved {s.get('n_saved')}  {s.get('filename')}  {s['_s']}s")

print("3 erase, then the follow-up turn: expect a full prefill")
post(f"/slots/{SLOT}?action=erase", {})
r3 = chat(second)

print("4 erase, restore, the same follow-up turn: expect cache_n near n_saved")
post(f"/slots/{SLOT}?action=erase", {})
rs = post(f"/slots/{SLOT}?action=restore", {"filename": FILE})
print(f"  n_restored {rs.get('n_restored')}  {rs['_s']}s")
r4 = chat(second)

reused = r4["timings"].get("cache_n") or 0
verdict = "PASS" if reused >= 0.9 * n_saved else "FAIL"
print(f"{verdict}: saved {n_saved}, reused after restore {reused}, "
      f"without restore {r3['timings'].get('cache_n')}")
