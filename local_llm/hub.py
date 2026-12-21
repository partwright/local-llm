"""Hugging Face: pin a revision to its commit, read file sizes and sha256, download with resume.
A download of the right size was corrupt twice, so a file counts only once its sha256 matches."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Callable
from pathlib import Path

import httpx

from .registry import RemoteFile

HF = "https://huggingface.co"
CHUNK = 16 << 20


class HubError(RuntimeError):
    pass


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


class Hub:
    def __init__(self, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._http = httpx.AsyncClient(
            base_url=HF,
            timeout=httpx.Timeout(60.0, connect=10.0),
            follow_redirects=True,
            transport=transport,
        )
        # models share files in one repo folder: two jobs on one file would append to one .part
        self._locks: dict[Path, asyncio.Lock] = {}

    async def commit(self, repo: str, revision: str) -> str:
        resp = await self._http.get(f"/api/models/{repo}/revision/{revision}")
        if resp.status_code != httpx.codes.OK:
            raise HubError(f"{repo}@{revision}: {resp.status_code} {resp.text[:200]}")
        return str(resp.json()["sha"])

    async def describe(self, repo: str, commit: str, paths: list[str]) -> list[RemoteFile]:
        folders: dict[str, dict[str, RemoteFile]] = {}
        out = []
        for path in paths:
            folder = path.rsplit("/", 1)[0] if "/" in path else ""
            if folder not in folders:
                resp = await self._http.get(f"/api/models/{repo}/tree/{commit}/{folder}")
                if resp.status_code != httpx.codes.OK:
                    raise HubError(f"{repo}/{folder}: {resp.status_code}")
                folders[folder] = {
                    e["path"]: RemoteFile(e["path"], e["size"], e["lfs"]["oid"])
                    for e in resp.json()
                    if e.get("type") == "file" and e.get("lfs")
                }
            if path not in folders[folder]:
                raise HubError(f"{path} is not an LFS file in {repo}@{commit[:8]}")
            out.append(folders[folder][path])
        return out

    async def head(self, repo: str, commit: str, path: str, n: int) -> bytes:
        """The first n bytes of a file, such as a GGUF header."""
        url = f"/{repo}/resolve/{commit}/{path}"
        resp = await self._http.get(url, headers={"Range": f"bytes=0-{n - 1}"})
        if resp.status_code not in (httpx.codes.OK, httpx.codes.PARTIAL_CONTENT):
            raise HubError(f"{path}: {resp.status_code}")
        return resp.content[:n]

    async def fetch(
        self, repo: str, commit: str, file: RemoteFile, dest: Path, progress: Callable[[int], None]
    ) -> None:
        """Download to dest unless it is already there with the right sha256; resumes a .part."""
        async with self._locks.setdefault(dest, asyncio.Lock()):
            await self._fetch(repo, commit, file, dest, progress)

    async def _fetch(
        self, repo: str, commit: str, file: RemoteFile, dest: Path, progress: Callable[[int], None]
    ) -> None:
        if dest.exists() and dest.stat().st_size == file.bytes:
            if await asyncio.to_thread(sha256_of, dest) == file.sha256:
                progress(file.bytes)
                return
            dest.unlink()
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        have = part.stat().st_size if part.exists() else 0
        progress(have)
        if have < file.bytes:
            headers = {"Range": f"bytes={have}-"} if have else {}
            url = f"/{repo}/resolve/{commit}/{file.path}"
            async with self._http.stream("GET", url, headers=headers, timeout=None) as resp:
                if resp.status_code not in (httpx.codes.OK, httpx.codes.PARTIAL_CONTENT):
                    raise HubError(f"{file.path}: {resp.status_code}")
                if have and resp.status_code == httpx.codes.OK:  # server ignored the range
                    have = 0
                with part.open("ab" if have else "wb") as out:
                    async for block in resp.aiter_bytes(CHUNK):
                        out.write(block)
                        have += len(block)
                        progress(have)
        got = await asyncio.to_thread(sha256_of, part)
        if got != file.sha256:
            part.unlink()
            raise HubError(f"{file.path}: sha256 mismatch, partial file deleted")
        part.rename(dest)

    async def aclose(self) -> None:
        await self._http.aclose()
