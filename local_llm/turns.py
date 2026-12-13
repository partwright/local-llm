"""One generation turn pinned to a slot: restore the conversation's saved state unless the slot
still holds it, stream the reply, then save the state back."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Mapping

from .conversation import Json, conversation_key, normalize_responses_input
from .slots import SlotQueue, SlotStore
from .upstream import LlamaClient, Reply

log = logging.getLogger(__name__)


class Turns:
    def __init__(self, client: LlamaClient, slots: SlotQueue, store: SlotStore) -> None:
        self._client = client
        self._slots = slots
        self._store = store

    async def run(self, path: str, query: str, headers: Mapping[str, str], body: Json) -> Reply:
        normalize_responses_input(body)
        key = conversation_key(body)
        t0 = time.monotonic()
        slot, current = await self._slots.acquire(key)
        waited = time.monotonic() - t0
        try:
            restored = None
            if not current:
                if key and self._store.has(key):
                    restored = (await self._client.slot_action(slot, "restore", key)).get(
                        "n_restored"
                    )
                    self._store.touch(key)
                if restored is None:  # no file, or one the server refused: start clean
                    await self._client.slot_action(slot, "erase")
            body["id_slot"] = slot
            started = time.monotonic()
            reply = await self._client.forward(
                "POST", path, query, headers, json.dumps(body).encode()
            )
        except BaseException:
            await self._slots.release(slot)
            raise

        async def chunks() -> AsyncIterator[bytes]:
            try:
                async for chunk in reply.chunks:
                    yield chunk
            finally:
                # shielded: a client hanging up must not leak the slot or skip the save
                await asyncio.shield(self._finish(slot, key, waited, restored, started))

        return Reply(reply.status, reply.headers, chunks())

    async def _finish(
        self, slot: int, key: str | None, waited: float, restored: object, started: float
    ) -> None:
        try:
            saved = (
                (await self._client.slot_action(slot, "save", key)).get("n_saved") if key else None
            )
            log.info(
                "slot %d key %s wait %.1fs restored %s gen %.1fs saved %s",
                slot,
                (key or "-")[:8],
                waited,
                restored,
                time.monotonic() - started,
                saved,
            )
        finally:
            await self._slots.release(slot)
            self._store.evict()
