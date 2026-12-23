"""python -m local_llm [--state DIR] [--platform NAME] [--server PATH]: the proxy, as launchd runs
it from LocalLLM.app and coderote on the phone."""

import argparse
import logging
import os
from pathlib import Path

import uvicorn

from .app import create_app
from .config import Config, PlatformError, default_platform, default_state

ROOT = Path(__file__).resolve().parent.parent  # the checkout, or Contents/Resources/app
BUNDLED_SERVER = ROOT / "llama" / "llama-server"  # dist.sh puts the pinned build here


def llama_server(given: Path | None) -> str:
    """The executable to run: --server, else the bundled build, else llama-server on PATH."""
    if given is not None:
        return str(given.resolve())
    return str(BUNDLED_SERVER) if BUNDLED_SERVER.exists() else "llama-server"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", type=Path, default=default_state())
    p.add_argument("--platform", help="overlay in platforms/: mac, android; default by host")
    p.add_argument(
        "--server", type=Path, help="llama-server executable; default bundled, then PATH"
    )
    args = p.parse_args(argv)
    if args.server is not None and not (args.server.is_file() and os.access(args.server, os.X_OK)):
        p.error(f"--server {args.server}: not an executable file")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per upstream call otherwise
    try:
        cfg = Config.load(
            ROOT / "config.toml",
            args.state,
            llama_server(args.server),
            args.platform or default_platform(),
        )
    except PlatformError as e:
        p.error(str(e))
    uvicorn.run(
        create_app(cfg),
        host=cfg.host,
        port=cfg.port,
        log_config=None,
        access_log=False,
        timeout_graceful_shutdown=10,
    )


if __name__ == "__main__":
    main()
