"""Each slot's live state: the proxy's phase, joined with llama-server's `/slots` while a request
runs there."""

import asyncio
from pathlib import Path
from typing import Any

from local_llm.live import Live, State, Work
from local_llm.meter import Meter
from local_llm.progress import Slots


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class Server:
    def __init__(self, slots: list[dict[str, Any]]) -> None:
        self.slots = slots
        self.counted = 0

    async def get_json(self, path: str) -> Any:
        return self.slots

    async def post_json(self, path: str, body: dict[str, Any]) -> dict[str, Any] | None:
        self.counted += 1
        return {"input_tokens": 1000}


def busy(i: int, cached: int, processed: int, decoded: int) -> dict[str, Any]:
    return {
        "id": i,
        "is_processing": True,
        "n_prompt_tokens": cached,
        "n_prompt_tokens_processed": processed,
        "next_token": [{"n_decoded": decoded}],
    }


def test_prefill_percent_and_rate_decode_rate_and_the_queue() -> None:
    clock = Clock()
    live = Live(3, Slots(), Path("unused"), clock)
    prefill = live.start(0, Work.TURN, "aaaaaaaaaaaa.bin", State.QUEUED)
    prefill.count = ("/v1/messages/count_tokens", {})
    decode = live.start(1, Work.TURN, "bbbbbbbb.bin", State.QUEUED)
    decode.meter = Meter(clock.now, clock)
    clock.now += 1
    decode.meter.feed(b'data: {"choices": [{"delta": {"content": "x"}}]}\n')
    live.waiting(Work.TURN, "cccccccc.bin")
    clock.now += 2
    server = Server([busy(0, 500, 400, 0), busy(1, 900, 0, 41)])
    (s0, s1, s2), queue = asyncio.run(live.view(server))
    assert (s0["state"], s0["percent"], s0["tokens_per_s"]) == (State.PREFILLING, 50.0, 133.3)
    assert s0["prompt_total"] == 1000 and s0["key"] == "aaaaaaaa"
    assert (s1["state"], s1["decoded"], s1["tokens_per_s"]) == (State.DECODING, 41, 20.0)
    assert s2["state"] == State.IDLE and s2["work"] is None
    assert queue == [{"work": Work.TURN, "key": "cccccccc", "waiting_s": 2.0}]
    asyncio.run(live.view(server))
    assert server.counted == 1  # the prompt is counted once a turn


def test_proxy_phases_win_and_a_request_not_started_is_queued() -> None:
    clock = Clock()
    live = Live(2, Slots(), Path("unused"), clock)
    live.start(0, Work.TURN, "k.bin", State.RESTORING)
    live.start(1, Work.PREFIX, "prefix-x.bin", State.QUEUED)
    server = Server([busy(0, 10, 10, 0), {"id": 1, "is_processing": False}])
    (s0, s1), _ = asyncio.run(live.view(server))
    assert s0["state"] == State.RESTORING and s0["prompt_tokens"] is None
    assert (s1["state"], s1["work"]) == (State.QUEUED, Work.PREFIX)
    live.done(0)
    live.phase(1, State.SAVING)
    (s0, s1), _ = asyncio.run(live.view(None))  # unloaded: llama-server is never asked
    assert (s0["state"], s1["state"]) == (State.IDLE, State.SAVING)
