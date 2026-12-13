"""Fetch GGUF files from Hugging Face into .cache/models/<repo name>/, resuming, sha256-checked.

python -m local_llm.download [repo] [revision] [path ...]   (defaults: the files serve.sh q4 loads)
"""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
REVISION = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"  # the revision every measurement used
# Q4 shard 2 goes unused: serve.sh's --shard loads the IQ4_NL engram in its place (tested 13.12.26)
FILES = [
    "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
    "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file",
]
CHUNK = 16 << 20


def expected(repo: str, revision: str, path: str) -> tuple[int, str]:
    """Size and LFS sha256 from the tree API: a download of the right size was corrupt twice."""
    folder = path.rsplit("/", 1)[0] if "/" in path else ""
    url = f"https://huggingface.co/api/models/{repo}/tree/{revision}/{folder}"
    with urllib.request.urlopen(url, timeout=30) as r:
        for entry in json.load(r):
            if entry["path"] == path:
                return entry["size"], entry["lfs"]["oid"]
    raise SystemExit(f"{path} not in {repo}@{revision}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def fetch(repo: str, revision: str, path: str, root: Path) -> None:
    size, oid = expected(repo, revision, path)
    dest = root / path
    if dest.exists() and dest.stat().st_size == size and sha256(dest) == oid:
        print(f"ok      {path}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{path}"
    if have < size:
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        with urllib.request.urlopen(req, timeout=60) as r, part.open("ab" if have else "wb") as f:
            while block := r.read(CHUNK):
                f.write(block)
                have += len(block)
                print(f"\r{path} {have / size:6.1%}", end="", flush=True)
        print()
    got = sha256(part)
    if got != oid:
        part.unlink()
        raise SystemExit(f"{path}: sha256 {got} != {oid}, partial file deleted, run again")
    part.rename(dest)
    print(f"fetched {path}")


def main() -> None:
    repo = sys.argv[1] if len(sys.argv) > 1 else REPO
    revision = sys.argv[2] if len(sys.argv) > 2 else REVISION
    files = sys.argv[3:] or FILES
    root = Path(__file__).resolve().parent.parent / ".cache" / "models" / repo.split("/")[1]
    for path in files:
        fetch(repo, revision, path, root)


if __name__ == "__main__":
    main()
