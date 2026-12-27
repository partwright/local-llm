"""Adds a LoRA to an int8 ONNX encoder as nodes of its graph, since sherpa-onnx loads no adapter:
`output + scale * up(down(input))` beside each adapted projection. The ONNX file is walked as plain
protobuf and copied piece by piece, so the phone needs neither the onnx package nor the model's
240 MB in memory."""

from __future__ import annotations

import json
import mmap
import re
import struct
import sys
from array import array
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

# Field numbers and wire types of onnx.proto.
MODEL_GRAPH, GRAPH_NODE, GRAPH_INITIALIZER = 7, 1, 5
NODE_INPUT, NODE_OUTPUT, NODE_NAME, NODE_OP = 1, 2, 3, 4
TENSOR_DIMS, TENSOR_TYPE, TENSOR_NAME, TENSOR_RAW = 1, 2, 8, 9
FLOAT = 1  # TensorProto.DataType
VARINT, FIXED64, BYTES, FIXED32 = 0, 1, 2, 5
CHUNK = 16 << 20
SIDES = ("down", "up")
SAFETENSORS_FLOAT = "F32"


class GraftError(ValueError):
    pass


Buffer = bytes | mmap.mmap


def _varint(data: Buffer, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[at]
        value |= (byte & 0x7F) << shift
        at += 1
        if byte < 0x80:
            return value, at
        shift += 7


def _encoded(value: int) -> bytes:
    out = bytearray()
    while value > 0x7F:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _field(number: int, payload: bytes) -> bytes:
    return _encoded(number << 3 | BYTES) + _encoded(len(payload)) + payload


def _fields(data: Buffer, start: int, end: int) -> Iterator[tuple[int, int, int, int]]:
    """Each field's number, where its tag begins, and its payload's bounds."""
    at = start
    while at < end:
        tag_at = at
        tag, at = _varint(data, at)
        wire = tag & 7
        if wire == BYTES:
            size, at = _varint(data, at)
            payload = at
            at += size
        elif wire == VARINT:
            payload = at
            _, at = _varint(data, at)
        elif wire in (FIXED32, FIXED64):
            payload = at
            at += 4 if wire == FIXED32 else 8
        else:
            raise GraftError(f"wire type {wire}: not an ONNX file")
        if at > end:
            raise GraftError("the ONNX file is cut short")
        yield tag >> 3, tag_at, payload, at


@dataclass
class Node:
    start: int  # of its tag in the file
    body: int
    end: int
    name: str = ""
    op: str = ""
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()


def _node(data: Buffer, start: int, body: int, end: int) -> Node:
    node = Node(start, body, end)
    for number, _, a, z in _fields(data, body, end):
        if number == NODE_INPUT:
            node.inputs += (data[a:z].decode(),)
        elif number == NODE_OUTPUT:
            node.outputs += (data[a:z].decode(),)
        elif number == NODE_NAME:
            node.name = data[a:z].decode()
        elif number == NODE_OP:
            node.op = data[a:z].decode()
    return node


def _new_node(op: str, inputs: list[str], output: str) -> bytes:
    body = b"".join(_field(NODE_INPUT, i.encode()) for i in inputs)
    body += _field(NODE_OUTPUT, output.encode()) + _field(NODE_NAME, output.encode())
    return _field(GRAPH_NODE, body + _field(NODE_OP, op.encode()))


def _renamed_output(data: Buffer, node: Node, output: str) -> bytes:
    body = b"".join(
        _field(NODE_OUTPUT, output.encode()) if number == NODE_OUTPUT else bytes(data[tag:z])
        for number, tag, _, z in _fields(data, node.body, node.end)
    )
    return _field(GRAPH_NODE, body)


@dataclass(frozen=True)
class Matrix:
    rows: int
    cols: int
    values: array[float]

    def transposed(self, scale: float = 1.0) -> Matrix:
        """PyTorch keeps a layer's weight as output x input; MatMul after the input wants the
        other way round."""
        out = array("f")
        for col in range(self.cols):
            out.extend(self.values[col :: self.cols])
        if scale != 1.0:
            out = array("f", (v * scale for v in out))
        return Matrix(self.cols, self.rows, out)

    def initializer(self, name: str) -> bytes:
        body = b"".join(
            _encoded(TENSOR_DIMS << 3 | VARINT) + _encoded(d) for d in (self.rows, self.cols)
        )
        body += _encoded(TENSOR_TYPE << 3 | VARINT) + _encoded(FLOAT)
        raw = _little(self.values).tobytes()
        body += _field(TENSOR_NAME, name.encode()) + _field(TENSOR_RAW, raw)
        return _field(GRAPH_INITIALIZER, body)


def _little(values: array[float]) -> array[float]:
    if sys.byteorder == "big":
        values = array("f", values)
        values.byteswap()
    return values


def read_weights(path: Path) -> dict[str, tuple[Matrix, Matrix]]:
    """A safetensors file as {layer: (down, up)}."""
    data = path.read_bytes()
    try:
        (size,) = struct.unpack("<Q", data[:8])
        tensors = json.loads(data[8 : 8 + size])
        tensors.pop("__metadata__", None)
        layers: dict[str, dict[str, Matrix]] = {}
        for name, t in tensors.items():
            layer, side, _ = name.rsplit(".", 2)
            rows, cols = t["shape"]
            a, z = t["data_offsets"]
            raw = data[8 + size + a : 8 + size + z]
            if t["dtype"] != SAFETENSORS_FLOAT or len(raw) != 4 * rows * cols or side not in SIDES:
                raise GraftError(f"{path.name}: {name} is no float32 down or up matrix")
            layers.setdefault(layer, {})[side] = Matrix(rows, cols, _little(array("f", raw)))
    except (struct.error, ValueError, KeyError, TypeError, AttributeError) as e:
        raise GraftError(f"{path.name} is not an adapter: {e}") from e
    pairs = {}
    for layer, sides in layers.items():
        if len(sides) != len(SIDES) or sides["down"].rows != sides["up"].cols:
            raise GraftError(f"{path.name}: {layer} lacks a matching down and up")
        pairs[layer] = (sides["down"], sides["up"])
    if not pairs:
        raise GraftError(f"{path.name} holds no layers")
    return pairs


def _scope(layer: str) -> str:
    """`encoders.0.layers.1.self_attn.out_proj` as the exporter names its nodes."""
    return "/" + re.sub(r"\.(?!\d)", "/", layer) + "/"


class _Graph:
    def __init__(self, data: Buffer) -> None:
        graphs = [f for f in _fields(data, 0, len(data)) if f[0] == MODEL_GRAPH]
        if len(graphs) != 1:
            raise GraftError("not an ONNX model with one graph")
        _, self.tag, self.body, self.end = graphs[0]
        self.nodes = [
            _node(data, tag, a, z)
            for number, tag, a, z in _fields(data, self.body, self.end)
            if number == GRAPH_NODE
        ]
        self.maker = {o: n for n in self.nodes for o in n.outputs}
        self.users: dict[str, list[Node]] = {}
        for n in self.nodes:
            for i in n.inputs:
                self.users.setdefault(i, []).append(n)

    def layer(self, layer: str) -> tuple[str, Node]:
        """An adapted layer's float input, and the node whose output is the layer's: the Add of
        its bias."""
        scope = _scope(layer)
        found = [n for n in self.nodes if n.op.startswith("MatMul") and scope in n.name]
        if len(found) != 1:
            raise GraftError(f"{layer}: {len(found)} products in the graph, not one")
        x = found[0].inputs[0]
        if found[0].op == "MatMulInteger":
            x = self.maker[x].inputs[0]  # what DynamicQuantizeLinear quantised
        at = found[0]
        while at.op != "Add":
            users = self.users.get(at.outputs[0], [])
            if len(users) != 1 or scope not in users[0].name:
                raise GraftError(f"{layer}: no bias after its product")
            at = users[0]
        return x, at


def graft(encoder: Path, weights: Path, scale: float, out: Path) -> int:
    """Writes `encoder` with the adapter added to `out`; the number of layers adapted."""
    pairs = read_weights(weights)
    with encoder.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        graph = _Graph(data)
        swaps: dict[int, tuple[Node, bytes]] = {}
        tensors = []
        for i, (layer, (down, up)) in enumerate(sorted(pairs.items())):
            x, last = graph.layer(layer)
            if last.start in swaps:
                raise GraftError(f"{layer}: adapted twice")
            t = f"lora_{i}"
            tensors.append(down.transposed().initializer(f"{t}_down"))
            tensors.append(up.transposed(scale).initializer(f"{t}_up"))
            nodes = [
                _renamed_output(data, last, f"{t}_base"),
                _new_node("MatMul", [x, f"{t}_down"], f"{t}_a"),
                _new_node("MatMul", [f"{t}_a", f"{t}_up"], f"{t}_b"),
                _new_node("Add", [f"{t}_base", f"{t}_b"], last.outputs[0]),
            ]
            swaps[last.start] = (last, b"".join(nodes))
        _write(data, graph, swaps, b"".join(tensors), out)
    return len(pairs)


def _write(
    data: mmap.mmap, graph: _Graph, swaps: dict[int, tuple[Node, bytes]], tail: bytes, out: Path
) -> None:
    grown = sum(len(new) - (node.end - node.start) for node, new in swaps.values())
    size = graph.end - graph.body + grown + len(tail)
    with out.open("wb") as f:

        def copy(start: int, end: int) -> None:
            for at in range(start, end, CHUNK):
                f.write(data[at : min(at + CHUNK, end)])

        copy(0, graph.tag)
        f.write(_encoded(MODEL_GRAPH << 3 | BYTES) + _encoded(size))
        at = graph.body
        for start in sorted(swaps):
            node, new = swaps[start]
            copy(at, start)
            f.write(new)
            at = node.end
        copy(at, graph.end)
        f.write(tail)
        copy(graph.end, len(data))
