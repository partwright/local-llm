"""Who must show the token: callers arriving through `tailscale serve`, never local ones."""

from __future__ import annotations

import hmac
import logging
import secrets
from collections.abc import Mapping
from pathlib import Path

from fastapi import HTTPException, WebSocketException, status
from starlette.requests import HTTPConnection

log = logging.getLogger(__name__)


def is_remote(headers: Mapping[str, str]) -> bool:
    """`tailscale serve` connects over loopback and adds X-Forwarded-For and Tailscale-*
    headers; local callers (this Mac, the cluster relay's Docker client) send none."""
    return any(
        k.lower() == "x-forwarded-for" or k.lower().startswith("tailscale-") for k in headers
    )


def presented_token(headers: Mapping[str, str]) -> str:
    """OpenAI clients send a bearer token, Anthropic clients `x-api-key`."""
    lowered = {k.lower(): v for k, v in headers.items()}
    auth = lowered.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return lowered.get("x-api-key", "").strip()


def load_or_create_token(path: Path) -> str:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_urlsafe(32) + "\n")
        path.chmod(0o600)
        log.info("new token in %s", path)
    return path.read_text().strip()


class TokenGuard:
    """FastAPI dependency for every route but the public ones."""

    def __init__(self, token: str) -> None:
        self._token = token

    async def __call__(self, conn: HTTPConnection) -> None:
        if not is_remote(conn.headers):
            return
        if hmac.compare_digest(presented_token(conn.headers), self._token):
            return
        socket = conn.scope["type"] == "websocket"
        log.warning(
            "refused %s %s from %s",
            "WebSocket" if socket else conn.scope["method"],
            conn.url.path,
            conn.headers.get("x-forwarded-for"),
        )
        if socket:  # before the handshake: the client sees a refused upgrade
            raise WebSocketException(code=status.WS_1008_POLICY_VIOLATION, reason="token required")
        raise HTTPException(status_code=401, detail="token required")
