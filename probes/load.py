"""Agent-shaped load through the proxy: N streams with private growing contexts, a turn, then
tool time; reads llama.cpp's `timings` from /v1/chat/completions.

python3 probes/load.py [N ...]   -> prints a row per N, writes .cache/load/load_<N>.json
"""

import json
import random
import statistics
import sys
import threading
import time
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:11434/v1/chat/completions"
MODEL = "qwen4-128k"
PREFIX_WORDS = 4000  # ~20k tokens, 5 tokens a word: the trajectories' prompts were 25-50k
TOOL_WORDS = 250  # ~1.2k tokens of fake tool output appended per turn
OUT_TOKENS = 300
TOOL_SECONDS = 20  # idle between turns, as a tool call would take
MEASURE_SECONDS = 240
DATA = Path(__file__).parent.parent / ".cache" / "load"


def words(rng: random.Random, n: int) -> str:
    vocab = ["gradle", "module", "resolve", "cache", "test", "kotlin", "patch", "service", "token", "queue"]
    return " ".join(f"{rng.choice(vocab)}{rng.randint(0, 9999)}" for _ in range(n))


def generate(messages: list) -> dict:
    body = json.dumps({"model": MODEL, "messages": messages, "stream": False,
                       "max_tokens": OUT_TOKENS, "reasoning_effort": "off"}).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    t = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    r["latency"] = time.time() - t
    return r


def stream(i: int, stop: float, rows: list, lock: threading.Lock) -> None:
    rng = random.Random(1000 + i)
    messages = [{"role": "user", "content": f"stream {i}\n" + words(rng, PREFIX_WORDS)
                 + "\nContinue the log:"}]
    first = True
    while time.time() < stop:
        try:
            r = generate(messages)
        except Exception as e:  # noqa: BLE001
            print(f"stream {i} error: {e}", flush=True)
            time.sleep(5)
            continue
        tm = r.get("timings", {})
        row = {"stream": i, "latency": r["latency"], "prefill": tm.get("prompt_n"),
               "cached": tm.get("cache_n"), "out": tm.get("predicted_n"),
               "prefill_tps": tm.get("prompt_per_second"), "out_tps": tm.get("predicted_per_second"),
               "warmup": first, "t": time.time()}
        with lock:
            rows.append(row)
        first = False
        text = r["choices"][0]["message"].get("content") or ""
        messages = [*messages, {"role": "assistant", "content": text},
                    {"role": "user", "content": "[tool output]\n" + words(rng, TOOL_WORDS)}]
        time.sleep(TOOL_SECONDS)


def run(n: int) -> dict:
    rows: list = []
    lock = threading.Lock()
    stop = time.time() + MEASURE_SECONDS + 15 * n  # cold prefills queue on the slots
    threads = [threading.Thread(target=stream, args=(i, stop, rows, lock)) for i in range(n)]
    for th in threads:
        th.start()
        time.sleep(3)  # sandboxes come up staggered too
    for th in threads:
        th.join()
    steady = [r for r in rows if not r["warmup"]]
    lat = sorted(r["latency"] for r in steady)
    misses = [r for r in steady if (r["prefill"] or 0) > 5000]
    span = (max(r["t"] for r in steady) - min(r["t"] for r in steady)) / 60 if len(steady) > 1 else 1
    out_tps = [r["out_tps"] for r in steady if r["out_tps"]]
    out = {"streams": n, "turns": len(steady), "median_s": statistics.median(lat) if lat else None,
           "p90_s": lat[int(0.9 * (len(lat) - 1))] if lat else None,
           "miss_rate": len(misses) / len(steady) if steady else None,
           "turns_per_min": len(steady) / span,
           "decode_tps_median": statistics.median(out_tps) if out_tps else None, "rows": rows}
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / f"load_{n}.json").write_text(json.dumps(out))
    if steady:
        print(f"N={n:2}: turns {out['turns']:3}  median {out['median_s']:.0f}s  p90 {out['p90_s']:.0f}s"
              f"  cache misses {100 * out['miss_rate']:.0f}%  throughput {out['turns_per_min']:.1f} turns/min"
              f"  decode {out['decode_tps_median']:.0f} tok/s per stream", flush=True)
    return out


if __name__ == "__main__":
    for arg in sys.argv[1:] or ["3"]:
        run(int(arg))
