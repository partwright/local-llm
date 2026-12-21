"""The `progress` seam: `/slots` and the server's log read into the same per-slot reading."""

import asyncio
from pathlib import Path
from typing import Any

from local_llm.live import Live, State, Work
from local_llm.progress import Log, Reading, Slots


class Server:
    def __init__(self, slots: Any) -> None:
        self.slots = slots

    async def get_json(self, path: str) -> Any:
        return self.slots

    async def post_json(self, path: str, body: dict[str, Any]) -> dict[str, Any] | None:
        return {"input_tokens": 1000}


def test_slots_reads_busy_slots_only() -> None:
    raw = [
        {"id": 0, "is_processing": False},
        {
            "id": 1,
            "is_processing": True,
            "n_prompt_tokens": 500,
            "n_prompt_tokens_processed": 400,
            "next_token": [{"n_decoded": 3}],
        },
    ]
    got = asyncio.run(Slots().read(Server(raw), Path("unused")))
    assert got == {1: Reading(prompt_tokens=500, decoded=3, processed=400)}
    assert asyncio.run(Slots().read(Server(None), Path("unused"))) == {}


# llama-server's lines, from SLT_INF and SRV_WRN in tools/server (anketa's pin, 96ccc3a)
LAUNCH = "slot launch_slot_: id  1 | task 7 | processing task\n"
PREFILL = (
    "slot update_slots: id  1 | task 7 | prompt processing, n_tokens =   1024, "
    "progress = 0.25, t =   5.00 s / 204.80 tokens per second\n"
)
GENERATE = (
    "slot print_timing: id  1 | task 7 | n_gen =     40, tg =  18.50 t/s, tg_3s =  18.10 t/s\n"
)
CANCEL = "srv          stop: cancel task, id_task = 7\n"
RELEASE = "slot release: id  1 | task 7 | stop processing: n_tokens = 1064\n"


def test_log_follows_prefill_decode_cancel_and_release(tmp_path: Path) -> None:
    log, server, f = Log(), Server(None), tmp_path / "server-tiny.log"

    def read(append: str) -> dict[int, Reading]:
        with f.open("a") as out:
            out.write(append)
        return asyncio.run(log.read(server, f))

    assert asyncio.run(log.read(server, f)) == {}  # no file yet
    assert read(LAUNCH) == {1: Reading(0, 0)}
    assert read(PREFILL[:30]) == {1: Reading(0, 0)}  # half a line waits for its end
    assert read(PREFILL[30:]) == {1: Reading(1024, 0, share=0.25, rate=204.8)}
    assert read(GENERATE)[1] == Reading(1024, 40, share=0.25, rate=18.5)
    assert not read(CANCEL.replace("= 7", "= 8"))[1].cancelled  # another task
    assert read(CANCEL)[1].cancelled
    assert read(RELEASE) == {}
    f.write_text("a line without a slot: prompt processing, n_tokens = 8, progress = 0.5, "
                 "t = 1.0 s / 8.0 tokens per second\n")  # fmt: skip
    assert asyncio.run(log.read(server, f)) == {0: Reading(8, 0, share=0.5, rate=8.0)}


def test_live_takes_percent_and_rate_from_a_log_reading(tmp_path: Path) -> None:
    f = tmp_path / "server.log"
    f.write_text(LAUNCH + PREFILL + CANCEL)
    live = Live(2, Log(), f)
    live.start(1, Work.TURN, "aaaaaaaa.bin", State.QUEUED)
    (s0, s1), _ = asyncio.run(live.view(Server(None)))
    assert s0["state"] == State.IDLE
    assert (s1["state"], s1["percent"], s1["tokens_per_s"]) == (State.PREFILLING, 25.0, 204.8)
    assert s1["prompt_total"] is None and s1["cancelled"]
