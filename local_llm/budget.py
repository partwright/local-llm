"""The `budget` seam: memory a model's weights and KV cache may take on this host, which `fit`
compares an estimate with. Chosen by `[budget]` in config.toml or a platform overlay."""

from __future__ import annotations

import ctypes
import ctypes.util
from pathlib import Path
from typing import Protocol

GIB = 2**30


class BudgetError(RuntimeError):
    """No budget on this host: the proxy refuses to start rather than never warn."""


class Budget(Protocol):
    def bytes(self) -> int:
        """Memory for weights plus KV; raises BudgetError when the host cannot tell."""
        ...


class Metal:
    """MTLDevice.recommendedMaxWorkingSetSize of the default GPU: what macOS lets the GPU keep
    resident, below the RAM."""

    def bytes(self) -> int:
        try:
            metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
            objc = ctypes.CDLL(ctypes.util.find_library("objc"))
            metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
            device = metal.MTLCreateSystemDefaultDevice()
            objc.sel_registerName.restype = ctypes.c_void_p
            objc.sel_registerName.argtypes = [ctypes.c_char_p]
            send = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p)(
                ("objc_msgSend", objc)
            )
            size = send(device, objc.sel_registerName(b"recommendedMaxWorkingSetSize"))
        except (OSError, AttributeError) as e:
            raise BudgetError(f"[budget] use = 'metal': no Metal here ({e})") from e
        if not device or not size:
            raise BudgetError("[budget] use = 'metal': no default GPU or no working set")
        return int(size)


class MemInfo:
    """A share of MemTotal from /proc/meminfo: on a phone the GPU is not used and the OS, the app
    and other apps need the rest of the RAM."""

    def __init__(self, share: float, path: str = "/proc/meminfo") -> None:
        if not 0 < share <= 1:
            raise ValueError(f"[budget] use = 'meminfo': share {share} is not in (0, 1]")
        self.share = share
        self.path = Path(path)

    def bytes(self) -> int:
        try:
            text = self.path.read_text()
        except OSError as e:
            raise BudgetError(f"[budget] use = 'meminfo': {self.path} unreadable ({e})") from e
        for line in text.splitlines():
            key, _, rest = line.partition(":")
            if key == "MemTotal":
                kib = int(rest.split()[0])  # the kernel writes "MemTotal: <n> kB"
                return int(kib * 1024 * self.share)
        raise BudgetError(f"[budget] use = 'meminfo': no MemTotal in {self.path}")


class Fixed:
    """A number from config, for a host neither of the others measures."""

    def __init__(self, gb: float) -> None:
        if gb <= 0:
            raise ValueError(f"[budget] use = 'fixed': gb {gb} is not positive")
        self.gb = gb

    def bytes(self) -> int:
        return int(self.gb * GIB)
