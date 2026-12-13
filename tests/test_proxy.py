"""Proxy logic without the model: token rules, model listing, load on demand and idle unload.

python3 -m unittest tests/test_proxy.py
"""

import socket
import sys
import tempfile
import time
import unittest
from email.message import Message
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import proxy  # noqa: E402


def headers(**kv: str) -> Message:
    m = Message()
    for k, v in kv.items():
        m[k.replace("_", "-")] = v
    return m


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TokenRules(unittest.TestCase):
    def test_local_callers_are_not_remote(self) -> None:
        self.assertFalse(proxy.is_remote(headers(Authorization="Bearer ollama")))

    def test_tailscale_serve_marks_remote(self) -> None:
        self.assertTrue(proxy.is_remote(headers(X_Forwarded_For="100.64.0.7")))
        self.assertTrue(proxy.is_remote(headers(Tailscale_User_Login="someone@example.com")))

    def test_both_token_dialects(self) -> None:
        self.assertEqual(proxy.presented_token(headers(Authorization="Bearer abc")), "abc")
        self.assertEqual(proxy.presented_token(headers(x_api_key="abc")), "abc")
        self.assertEqual(proxy.presented_token(headers()), "")


class Models(unittest.TestCase):
    def test_lists_weights_with_sizes_and_marks_loaded(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "m" / "q4").mkdir(parents=True)
            (root / "m" / "q4" / "a.gguf").write_bytes(b"x" * 10)
            (root / "m" / "e.gguf_file").write_bytes(b"x" * 3)
            (root / "m" / "README.md").write_text("not a model")
            got = proxy.list_models(root, {(root / "m" / "q4" / "a.gguf").resolve()})
        self.assertEqual(
            got,
            [
                {"path": "m/e.gguf_file", "bytes": 3, "loaded": False},
                {"path": "m/q4/a.gguf", "bytes": 10, "loaded": True},
            ],
        )


class Lifecycle(unittest.TestCase):
    """A stand-in llama-server: Python's http.server on loopback over an empty folder."""

    def make(self, idle_s: float) -> tuple[proxy.Supervisor, list[int]]:
        port = free_port()
        stops: list[int] = []
        empty = tempfile.mkdtemp()
        log = Path(tempfile.mkdtemp()) / "serve.out"
        sup = proxy.Supervisor(
            command=lambda quant: [
                sys.executable, "-m", "http.server", str(port), "-b", "127.0.0.1", "-d", empty
            ],
            health_url=f"http://127.0.0.1:{port}/",
            idle_s=idle_s,
            env={},
            log_path=log,
            on_stop=lambda: stops.append(1),
        )
        self.addCleanup(sup._stop_locked)
        return sup, stops

    def test_first_request_loads(self) -> None:
        sup, _ = self.make(idle_s=60)
        self.assertFalse(sup.loaded())
        sup.begin("q4")
        self.assertTrue(sup.loaded())
        self.assertEqual(sup.quant, "q4")
        sup.end()

    def test_idle_unloads_and_resets_affinity(self) -> None:
        sup, stops = self.make(idle_s=0.5)
        sup.begin("q4")
        sup.end()
        time.sleep(0.7)
        sup.reap_once()
        self.assertFalse(sup.loaded())
        self.assertEqual(stops, [1])

    def test_never_unloads_under_a_request(self) -> None:
        sup, _ = self.make(idle_s=0.5)
        sup.begin("q4")
        time.sleep(0.7)
        sup.reap_once()
        self.assertTrue(sup.loaded())
        with self.assertRaises(proxy.BusyError):
            sup.unload()
        sup.end()

    def test_zero_idle_keeps_loaded(self) -> None:
        sup, _ = self.make(idle_s=0)
        sup.begin("q4")
        sup.end()
        sup.reap_once()
        self.assertTrue(sup.loaded())


if __name__ == "__main__":
    unittest.main()
