"""Timings read from replies, and speed summaries computed as rates of sums."""

import json
from pathlib import Path

from local_llm.launch import ServerParams
from local_llm.meter import Meter, Source, Timing
from local_llm.speed import SpeedStats, context_bucket

PARAMS = ServerParams(slots=2, ctx_per_slot=131072, kv_type="q8_0", args=[])


def sse(*events: dict) -> list[bytes]:
    return [f"data: {json.dumps(e)}\n\n".encode() for e in events]


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_server_timings_win_in_a_stream() -> None:
    m = Meter(0.0)
    timings = {
        "cache_n": 5,
        "prompt_n": 10,
        "prompt_ms": 20.0,
        "predicted_n": 30,
        "predicted_ms": 600.0,
    }
    for chunk in sse(
        {"choices": [{"delta": {"content": "a"}}]}, {"choices": [], "timings": timings}
    ):
        m.feed(chunk)
    m.feed(b"data: [DONE]\n\n")
    assert m.result() == Timing(Source.SERVER, 5, 10, 20.0, 30, 600.0)


def test_non_streamed_body_split_across_chunks() -> None:
    m = Meter(0.0)
    body = json.dumps(
        {"timings": {"prompt_n": 1, "prompt_ms": 2.0, "predicted_n": 3, "predicted_ms": 4.0}}
    )
    m.feed(body[:10].encode())
    m.feed(body[10:].encode())
    assert m.result() == Timing(Source.SERVER, 0, 1, 2.0, 3, 4.0)


def test_responses_stream_is_measured_from_arrival_times() -> None:
    clock = Clock()
    m = Meter(sent=0.0, clock=clock)
    clock.t = 0.1
    m.feed(sse({"type": "response.created"})[0])
    clock.t = 0.5  # prefill ends with the first delta
    m.feed(sse({"type": "response.output_text.delta", "delta": "a"})[0])
    clock.t = 2.5
    usage = {
        "input_tokens": 1000,
        "output_tokens": 41,
        "input_tokens_details": {"cached_tokens": 800},
    }
    m.feed(sse({"type": "response.completed", "response": {"usage": usage}})[0])
    t = m.result()
    assert t is not None and t.source is Source.MEASURED
    assert (t.cache_n, t.prompt_n, t.predicted_n) == (800, 200, 41)
    assert round(t.prompt_ms) == 500 and round(t.predicted_ms) == 2000


def test_no_timing_without_a_split() -> None:
    m = Meter(0.0)
    m.feed(json.dumps({"usage": {"input_tokens": 1, "output_tokens": 9}}).encode())
    assert m.result() is None


def test_rate_is_tokens_over_time_not_mean_of_rates(tmp_path: Path) -> None:
    stats = SpeedStats(tmp_path / "speed.json")
    # 100 tokens in 1 s and 100 tokens in 4 s: 200 / 5 s = 40 tok/s; a mean of rates says 62.5
    for ms in (1000.0, 4000.0):
        stats.record("m", PARAMS, 2, Timing(Source.SERVER, 0, 1000, 500.0, 100, ms))
    (group,) = stats.summary()
    assert group["decode_tokens_per_s"] == 40.0
    assert group["prompt_tokens_per_s"] == 2000.0
    assert group["turns"] == 2 and group["context"] == "0-8k"


def test_groups_split_by_params_streams_source_and_context(tmp_path: Path) -> None:
    stats = SpeedStats(tmp_path / "speed.json")
    t = Timing(Source.SERVER, 0, 10, 1.0, 10, 1.0)
    stats.record("m", PARAMS, 1, t)
    stats.record("m", PARAMS, 2, t)
    stats.record("m", {**PARAMS, "slots": 3}, 2, t)
    stats.record("m", PARAMS, 2, Timing(Source.MEASURED, 0, 10, 1.0, 10, 1.0))
    stats.record("m", PARAMS, 2, Timing(Source.SERVER, 50_000, 10, 1.0, 10, 1.0))
    stats.record("other", PARAMS, 1, t)
    assert len(stats.summary()) == 6
    assert len(stats.summary("m")) == 5


def test_totals_survive_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "speed.json"
    SpeedStats(path).record("m", PARAMS, 1, Timing(Source.SERVER, 0, 10, 100.0, 50, 1000.0))
    again = SpeedStats(path)
    again.record("m", PARAMS, 1, Timing(Source.SERVER, 0, 10, 100.0, 50, 1000.0))
    (group,) = again.summary()
    assert group["turns"] == 2 and group["decode_tokens"] == 100


def test_an_unreadable_file_is_set_aside(tmp_path: Path) -> None:
    path = tmp_path / "speed.json"
    path.write_text('[{"model": "m", "serv')
    assert SpeedStats(path).summary() == []
    assert (tmp_path / "speed.bad").exists()


def test_context_buckets() -> None:
    assert context_bucket(100) == "0-8k"
    assert context_bucket(40_000) == "32-64k"
    assert context_bucket(130_000) == "96k+"
