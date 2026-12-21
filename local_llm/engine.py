"""The `engine` seam: what starts one model's server, its command line and environment, and the
path that answers 200 once it serves. Chosen by `[engine]` in config.toml or a platform overlay."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .config import Config
from .launch import server_log, slots_dir
from .registry import ModelEntry

log = logging.getLogger(__name__)

FASTEST = "fastest"  # cpu_mask: the cores with the highest top clock, as many as threads
SYS_CPU = "/sys/devices/system/cpu"
CPU_DIR = re.compile(r"cpu(\d+)")
MAX_FREQ = "cpufreq/cpuinfo_max_freq"


@dataclass(frozen=True)
class Launch:
    argv: list[str]
    env: dict[str, str] = field(default_factory=dict)  # over the proxy's own environment


class Engine(Protocol):
    @property
    def health_path(self) -> str:
        """A GET that answers 200 once the server takes requests."""
        ...

    def launch(self, cfg: Config, entry: ModelEntry, port: int) -> Launch:
        """The server for `entry` on 127.0.0.1:`port`."""
        ...


def cpu_max_khz(root: Path) -> dict[int, int]:
    """Each CPU's top clock from sysfs; a CPU whose file cannot be read is left out."""
    out = {}
    for d in root.glob("cpu*"):
        m = CPU_DIR.fullmatch(d.name)
        if not m:
            continue
        try:
            out[int(m.group(1))] = int((d / MAX_FREQ).read_text().strip())
        except (OSError, ValueError) as e:
            log.info("cpu %s: no top clock (%s)", d.name, e)
    return out


def fastest_cores_mask(max_khz: dict[int, int], count: int) -> str | None:
    """The `count` CPUs with the highest top clock, then the lowest numbered, as llama.cpp's hex
    --cpu-mask; None when nothing is known or `count` covers every CPU."""
    if count <= 0 or count >= len(max_khz):
        return None
    cpus = sorted(max_khz, key=lambda c: (-max_khz[c], c))[:count]
    return hex(sum(1 << c for c in cpus))


class LlamaServer:
    """llama.cpp's llama-server. The fixed flags hold on every host: the proxy owns slot state
    on SSD, so the RAM prompt cache stays off, and mmap lets a model page from flash."""

    health_path = "/health"

    def __init__(
        self,
        threads: int | None = None,
        cpu_mask: str | None = None,
        cpu_strict: bool = False,
        batch_size: int | None = None,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        cpus: str = SYS_CPU,
    ) -> None:
        if cpu_mask == FASTEST and not threads:
            raise ValueError("[engine] cpu_mask = 'fastest' needs threads")
        self.threads = threads
        self.cpu_mask = cpu_mask
        self.cpu_strict = cpu_strict
        self.batch_size = batch_size
        self.args = list(args or [])
        self.env = {k: str(v) for k, v in (env or {}).items()}
        self.cpus = Path(cpus)

    def _mask(self) -> str | None:
        if self.cpu_mask != FASTEST:
            return self.cpu_mask
        assert self.threads
        mask = fastest_cores_mask(cpu_max_khz(self.cpus), self.threads)
        if mask is None:
            log.warning(
                "[engine] cpu_mask = 'fastest': no top clocks under %s, not pinned", self.cpus
            )
        else:
            log.info("pinning %d threads to cores %s", self.threads, mask)
        return mask

    def _host(self) -> list[str]:
        out = []
        if self.threads:
            out += ["--threads", str(self.threads)]
        mask = self._mask()
        if mask:
            out += ["--cpu-mask", mask]
            if self.cpu_strict:
                out += ["--cpu-strict", "1"]
        if self.batch_size:
            out += ["--batch-size", str(self.batch_size)]
        return out + self.args

    def launch(self, cfg: Config, entry: ModelEntry, port: int) -> Launch:
        server = cfg.server(entry.name)
        folder = entry.folder(cfg.state / "models")
        shard = ["--shard", str(folder / entry.shard)] if entry.shard else []
        projector = ["--mmproj", str(folder / entry.projector)] if entry.projector else []
        argv = [
            cfg.llama_server,
            "--model", str(folder / entry.model),
            *shard,
            *projector,
            "--alias", entry.name,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--parallel", str(server.slots),
            "--ctx-size", str(server.slots * server.ctx_per_slot),
            "--flash-attn", "on",
            # the proxy restores state from files; llama-server's RAM prompt cache would double it
            "--cache-ram", "0",
            "--cache-type-k", server.kv_type,
            "--cache-type-v", server.kv_type,
            "--slot-save-path", str(slots_dir(cfg, entry.name)),
            "--load-mode", "mmap",
            "--metrics",
            "--log-file", str(server_log(cfg, entry.name)),
            *self._host(),
            *entry.args,
        ]  # fmt: skip
        return Launch(argv, dict(self.env))
