"""HTTP to llama-server: health, slot save and restore, streamed forwarding."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import httpx

log = logging.getLogger(__name__)
# hop-by-hop, length and encoding of the re-chunked decoded stream, credentials for the proxy
DROPPED_HEADERS = frozenset(
    {
        "host",
        "content-length",
        "content-encoding",
        "transfer-encoding",
        "connection",
        "authorization",
        "x-api-key",
    }
)


@dataclass(frozen=True)
class Reply:
    status: int
    headers: dict[str, str]
    chunks: AsyncIterator[bytes]  # must be drained: draining closes the upstream response


def _kept(headers: Mapping[str, str]) -> dict[str, str]:
    return {
        k: v
        for k, v in headers.items()
        if k.lower() not in DROPPED_HEADERS
        and not k.lower().startswith(("x-forwarded-", "tailscale-"))
    }


class LlamaClient:
    def __init__(
        self, base_url: str, rejected_dir: Path, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self._http = httpx.AsyncClient(
            base_url=base_url, timeout=httpx.Timeout(None, connect=5.0), transport=transport
        )
        self._rejected_dir = rejected_dir

    async def healthy(self, path: str = "/health") -> bool:
        try:
            return (await self._http.get(path, timeout=3.0)).status_code == httpx.codes.OK
        except httpx.HTTPError:
            return False

    async def slot_action(
        self, slot: int, action: str, filename: str | None = None
    ) -> dict[str, Any]:
        resp = await self._http.post(
            f"/slots/{slot}",
            params={"action": action},
            json={"filename": filename} if filename else {},
        )
        if resp.status_code != httpx.codes.OK:
            log.warning("slot %d %s -> %d %s", slot, action, resp.status_code, resp.text[:200])
            return {}
        return cast(dict[str, Any], resp.json())

    async def get_json(self, path: str) -> Any:
        """A JSON read the proxy makes for itself; None, logged, when it fails."""
        try:
            resp = await self._http.get(path, timeout=15.0)  # answered between prompt batches
        except httpx.HTTPError as e:
            log.warning("%s failed: %s", path, e)
            return None
        if resp.status_code != httpx.codes.OK:
            log.warning("%s -> %d %s", path, resp.status_code, resp.text[:200])
            return None
        return resp.json()

    async def post_json(self, path: str, body: dict[str, Any]) -> dict[str, Any] | None:
        """A JSON call the proxy makes for itself; None, logged, when it fails."""
        try:
            resp = await self._http.post(path, json=body)
        except httpx.HTTPError as e:
            log.warning("%s failed: %s", path, e)
            return None
        if resp.status_code != httpx.codes.OK:
            log.warning("%s -> %d %s", path, resp.status_code, resp.text[:200])
            return None
        return cast(dict[str, Any], resp.json())

    async def forward(
        self, method: str, path: str, query: str, headers: Mapping[str, str], body: bytes | None
    ) -> Reply:
        url = f"{path}?{query}" if query else path
        req = self._http.build_request(method, url, headers=_kept(headers), content=body)
        resp = await self._http.send(req, stream=True)
        if resp.status_code >= httpx.codes.BAD_REQUEST and body:
            self._rejected_dir.mkdir(parents=True, exist_ok=True)
            dump = self._rejected_dir / f"rejected_{int(time.time())}_{resp.status_code}.json"
            dump.write_bytes(body)
            log.warning("upstream %d, request kept in %s", resp.status_code, dump)

        async def chunks() -> AsyncIterator[bytes]:
            try:
                async for chunk in resp.aiter_bytes():
                    yield chunk
            finally:
                await resp.aclose()

        return Reply(resp.status_code, _kept(resp.headers), chunks())

    async def aclose(self) -> None:
        await self._http.aclose()
