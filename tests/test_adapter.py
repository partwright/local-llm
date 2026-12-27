"""A speaker's adapter: grafted into an ONNX graph, and downloaded from a private repository."""

import asyncio
import hashlib
import json
import struct
from array import array
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from local_llm.asr import graft as g
from local_llm.asr.adapter import AdapterError, Source, token_from
from local_llm.asr.speech import Settings, SpeechError
from tests.test_asr import app_with, pins_file

LAYER = "encoders.0.layers.1.self_attn.out_proj"
SCOPE = "/encoders.0/layers.1/self_attn/out_proj"
REPO, FOLDER, TOKEN = "someone/voices", "someone/m", "secret-token"


def node(op: str, name: str, inputs: list[str], outputs: list[str]) -> bytes:
    body = b"".join(g._field(g.NODE_INPUT, i.encode()) for i in inputs)
    body += b"".join(g._field(g.NODE_OUTPUT, o.encode()) for o in outputs)
    body += g._field(g.NODE_NAME, name.encode()) + g._field(g.NODE_OP, op.encode())
    return g._field(g.GRAPH_NODE, body)


def encoder() -> bytes:
    """One int8 projection as onnxruntime quantises it, with a field after the graph."""
    graph = b"".join(
        [
            node("DynamicQuantizeLinear", "/q", ["x"], ["x_q", "x_scale", "x_zero"]),
            node("MatMulInteger", f"{SCOPE}/MatMul_quant", ["x_q", "w", "x_zero"], ["p"]),
            node("Cast", f"{SCOPE}/MatMul_cast", ["p"], ["c"]),
            node("Mul", f"{SCOPE}/MatMul_scale", ["c", "s"], ["m"]),
            node("Add", f"{SCOPE}/Add", ["b", "m"], ["y"]),
            node("Relu", "/after", ["y"], ["z"]),
        ]
    )
    return bytes([8, 8]) + g._field(g.MODEL_GRAPH, graph) + g._field(2, b"producer")


def weights(layer: str = LAYER, rank: int = 1) -> bytes:
    """down is 1 x 2, up 3 x 1."""
    head, body = {}, b""
    for side, shape, values in (("down", [rank, 2], [1.0, 2.0]), ("up", [3, 1], [3.0, 4.0, 5.0])):
        raw = array("f", values * (rank if side == "down" else 1)).tobytes()
        at = [len(body), len(body) + len(raw)]
        head[f"{layer}.{side}.weight"] = {"dtype": "F32", "shape": shape, "data_offsets": at}
        body += raw
    text = json.dumps(head).encode()
    return struct.pack("<Q", len(text)) + text + body


def test_a_graft_adds_the_product_beside_the_layer(tmp_path: Path) -> None:
    (tmp_path / "e").write_bytes(encoder())
    (tmp_path / "w").write_bytes(weights())
    assert g.graft(tmp_path / "e", tmp_path / "w", 2.0, tmp_path / "out") == 1
    data = (tmp_path / "out").read_bytes()
    assert data.endswith(g._field(2, b"producer"))
    nodes = g._Graph(data).nodes
    ops = [(n.op, n.inputs, n.outputs) for n in nodes]
    # Each node after what it reads, as ONNX asks; the layer's readers keep their input's name.
    assert ops[4:] == [
        ("Add", ("b", "m"), ("lora_0_base",)),
        ("MatMul", ("x", "lora_0_down"), ("lora_0_a",)),
        ("MatMul", ("lora_0_a", "lora_0_up"), ("lora_0_b",)),
        ("Add", ("lora_0_base", "lora_0_b"), ("y",)),
        ("Relu", ("y",), ("z",)),
    ]
    assert g._field(g.TENSOR_RAW, array("f", [1.0, 2.0]).tobytes()) in data
    assert g._field(g.TENSOR_RAW, array("f", [6.0, 8.0, 10.0]).tobytes()) in data  # scaled


def test_a_weight_is_turned_the_way_matmul_reads_it() -> None:
    turned = g.Matrix(2, 3, array("f", [1, 2, 3, 4, 5, 6])).transposed()
    assert (turned.rows, turned.cols, list(turned.values)) == (3, 2, [1, 4, 2, 5, 3, 6])


@pytest.mark.parametrize(
    ("data", "why"),
    [
        (weights("encoders.0.layers.9.self_attn.out_proj"), "0 products"),
        (weights(rank=2), "matching down and up"),
        (b"version https://git-lfs.github.com/spec/v1", "not an adapter"),
    ],
)
def test_weights_that_do_not_fit_are_refused(tmp_path: Path, data: bytes, why: str) -> None:
    (tmp_path / "e").write_bytes(encoder())
    (tmp_path / "w").write_bytes(data)
    with pytest.raises(g.GraftError, match=why):
        g.graft(tmp_path / "e", tmp_path / "w", 1.0, tmp_path / "out")


def test_a_source_is_a_repository_and_a_folder() -> None:
    assert Source.parse("a/b/c/d") == Source("a/b", "c/d")
    assert str(Source.parse("a/b/c@v2")) == "a/b/c@v2"
    for bad in ("a/b", "a/b/../c", "https://x/y/z"):
        with pytest.raises(AdapterError):
            Source.parse(bad)


def test_a_token_command_failure_never_shows_its_output() -> None:
    assert token_from(()) == ""
    assert token_from(("echo", "abc")) == "abc"
    with pytest.raises(AdapterError) as e:
        token_from(("sh", "-c", "echo hush; exit 1"))
    assert "hush" not in str(e.value)


class GitHub:
    """The pinned base's host and a private repository with one adapter."""

    def __init__(self, base: dict[str, bytes]) -> None:
        self.base, self.data, self.round = base, weights(), 1
        self.encoder_sha = hashlib.sha256(base["encoder.int8.onnx"]).hexdigest()
        self.seen: list[httpx.Request] = []

    def card(self) -> str:
        sha = hashlib.sha256(self.data).hexdigest()
        return (
            f"round = {self.round}\ntrained = 2026-01-02\n[file]\n"
            f'name = "adapter.safetensors"\nbytes = {len(self.data)}\nsha256 = "{sha}"\n'
            f'[base]\nencoder_int8_sha256 = "{self.encoder_sha}"\n[lora]\nscale = 2.0\n'
        )

    def __call__(self, r: httpx.Request) -> httpx.Response:
        self.seen.append(r)
        host, path, auth = r.url.host, r.url.path, r.headers.get("authorization", "")
        if host == "models.test":
            return httpx.Response(200, content=self.base[path.rsplit("/", 1)[1]])
        if host == "github-cloud.githubusercontent.com":
            return httpx.Response(200, content=self.data)
        if host == "api.github.com" and auth != f"Bearer {TOKEN}":
            return httpx.Response(404)
        if path == f"/repos/{REPO}/commits/HEAD":
            return httpx.Response(200, text="c0ffee")
        if path == f"/repos/{REPO}/contents/{FOLDER}/adapter.toml" and "ref=c0ffee" in str(r.url):
            return httpx.Response(200, text=self.card())
        if host == "github.com" and path == f"/{REPO}.git/info/lfs/objects/batch":
            [wanted] = json.loads(r.content)["objects"]
            assert wanted["oid"] == hashlib.sha256(self.data).hexdigest()
            href = "https://github-cloud.githubusercontent.com/x"
            return httpx.Response(
                200, json={"objects": [{"actions": {"download": {"href": href}}}]}
            )
        return httpx.Response(404)


def adapted_app(tmp: Path, hub: GitHub, **more):
    plain = {"use": "tests.fakes:Counting", "model": "m"}
    table = {**plain, "adapter": f"{REPO}/{FOLDER}"}
    asr = Settings(
        models=pins_file(tmp, hub.base), recognisers={"plain": plain, "mine": table}, **more
    )
    return app_with(tmp, asr, transport=httpx.MockTransport(hub))


def settled(c: TestClient, name: str = "mine") -> dict:
    for _ in range(200):
        state = next(s for s in c.get("/admin/recognisers").json() if s["name"] == name)
        if state["download"] and state["download"]["state"] != "downloading":
            return state
        asyncio.run(asyncio.sleep(0.01))
    raise AssertionError("the download never ended")


BASE = {"encoder.int8.onnx": encoder(), "tokens.txt": b"a 0"}


def test_an_adapted_recogniser_downloads_its_latest_round(tmp_path: Path) -> None:
    hub = GitHub(BASE)
    with TestClient(adapted_app(tmp_path, hub)) as c:
        body = {"github_token": TOKEN}
        assert c.post("/admin/recognisers/mine/download", json=body).status_code == 202
        state = settled(c)
        assert state["downloaded"] and state["model"] == "m@mine"
        assert state["adapter"] == {
            "source": f"{REPO}/{FOLDER}",
            "round": 1,
            "trained": "2026-01-02",
        }
        own = tmp_path / ".cache/speech/m@mine"
        assert sorted(p.name for p in own.iterdir()) == [
            "adapter.toml",
            "encoder.int8.onnx",
            "tokens.txt",
        ]
        # The token goes to GitHub alone, never to the file's host or the base's.
        for r in hub.seen:
            if r.url.host not in ("api.github.com", "github.com"):
                assert "authorization" not in r.headers
        hub.round = 2
        c.post("/admin/recognisers/mine/download", json=body)
        assert settled(c)["adapter"]["round"] == 2
        # The plain one shares nothing with it.
        c.delete("/admin/recognisers/plain")
        assert settled(c)["downloaded"]


def test_a_configured_command_brings_the_token(tmp_path: Path) -> None:
    app = adapted_app(tmp_path, GitHub(BASE), github_token_command=("echo", TOKEN))
    with TestClient(app) as c:
        c.post("/admin/recognisers/mine/download")
        assert settled(c)["downloaded"]


def test_a_refused_token_or_another_base_fails_the_download(tmp_path: Path) -> None:
    hub = GitHub(BASE)
    with TestClient(adapted_app(tmp_path, hub)) as c:
        c.post("/admin/recognisers/mine/download")
        state = settled(c)
        assert not state["downloaded"] and "not open to this token" in state["download"]["error"]
        hub.encoder_sha = "0" * 64
        c.post("/admin/recognisers/mine/download", json={"github_token": TOKEN})
        state = settled(c)
        assert not state["downloaded"] and "another encoder" in state["download"]["error"]
        assert TOKEN not in json.dumps(state)


def test_an_adapter_needs_a_model_it_can_go_into(tmp_path: Path) -> None:
    pins = pins_file(tmp_path, {"other.bin": b"x"})
    for table, why in (({}, "needs a model"), ({"model": "m"}, "a GigaAM model's")):
        asr = Settings(
            models=pins,
            recognisers={"mine": {"use": "tests.fakes:Counting", "adapter": "a/b/c", **table}},
        )
        with pytest.raises((SpeechError, AdapterError), match=why):
            app_with(tmp_path, asr)
