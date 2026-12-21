"""python -m local_llm [--state DIR] [--platform NAME]: the proxy, as launchd runs it from
LocalLLM.app."""

import argparse
import logging
from pathlib import Path

import uvicorn

from .app import create_app
from .config import Config, PlatformError, default_platform, default_state

ROOT = Path(__file__).resolve().parent.parent  # the checkout, or Contents/Resources/app
BUNDLED_SERVER = ROOT / "llama" / "llama-server"  # dist.sh puts the pinned build here


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", type=Path, default=default_state())
    p.add_argument("--platform", help="overlay in platforms/: mac, android; default by host")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per upstream call otherwise
    server = str(BUNDLED_SERVER) if BUNDLED_SERVER.exists() else "llama-server"
    try:
        cfg = Config.load(
            ROOT / "config.toml", args.state, server, args.platform or default_platform()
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
