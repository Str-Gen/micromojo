# /// script
# dependencies = ["tinygrad"]
#
# [tool.uv.sources]
# tinygrad = { path = "../tinygrad", editable = true }
# ///
"""Compare a generated ONNX graph and external weights with tinygrad."""

import argparse
import math
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

import tinygrad
from tinygrad import Tensor, dtypes
from tinygrad.helpers import Context
from tinygrad.nn.onnx import OnnxRunner
from tinygrad.nn.state import safe_load

ROOT = Path(__file__).resolve().parents[1]


def varint(value):
    value %= 1 << 64
    data = bytearray()
    while value >= 128:
        data.append((value & 127) | 128)
        value >>= 7
    return bytes(data + bytes([value]))


def integer(field, value):
    return varint(field * 8) + varint(value)


def blob(field, data):
    if isinstance(data, str):
        data = data.encode()
    return varint(field * 8 + 2) + varint(len(data)) + data


def float32(field, value):
    return varint(field * 8 + 5) + struct.pack("<f", value)


def tensor_type(name, shape, dtype=1):
    dims = b"".join(blob(1, blob(2, dim) if isinstance(dim, str) else integer(1, dim)) for dim in shape)
    return blob(1, name) + blob(2, blob(1, integer(1, dtype) + blob(2, dims)))


def initializer(name, shape, values, *, packed=False):
    raw = struct.pack("<" + "f" * len(values), *values)
    return b"".join(integer(1, dim) for dim in shape) + integer(2, 1) + blob(8, name) + blob(4 if packed else 9, raw)


def external_weight(location, offset, length):
    payload = integer(1, 4) + integer(1, 2) + integer(2, 1) + blob(8, "head") + integer(14, 1)
    return payload + b"".join(blob(13, blob(1, key) + blob(2, str(value))) for key, value in [
        ("location", location), ("offset", offset), ("length", length),
    ])


def node(op, inputs, output, domain="", **attrs):
    data = b"".join(blob(1, inp) for inp in inputs) + blob(2, output) + blob(4, op)
    if domain:
        data += blob(7, domain)
    for key, value in attrs.items():
        payload = float32(2, value) + integer(20, 1) if isinstance(value, float) else integer(3, value) + integer(20, 2)
        data += blob(5, blob(1, key) + payload)
    return data


def write_models(path):
    weight = initializer("w", (4, 3), [i / 8 - 0.75 for i in range(12)], packed=True)
    bias = initializer("b", (4,), [0.5, -0.25, 0.125, 0.25])
    divisor = initializer("divisor", (), [1.25], packed=True)
    location = "weights.bin"
    prefix = b"unused bytes"
    head = external_weight(location, len(prefix), 32)
    params = struct.pack("<8f", -0.5, 0.5, -0.25, 0.75, 0.125, -0.5, 0.875, 0.25)
    (path / location).write_bytes(prefix + params + b"unused suffix")
    gemm = node("Gemm", ("x", "w", "b"), "affine", alpha=0.5, beta=0.75, transB=1)
    relu = node("Relu", ("affine",), "hidden")
    nodes = [
        gemm, relu,
        node("Tanh", ("hidden",), "tanh"),
        node("Sigmoid", ("hidden",), "sigmoid"),
        node("Sub", ("tanh", "sigmoid"), "difference"),
        node("Mul", ("difference", "hidden"), "product"),
        node("Exp", ("product",), "exponential"),
        node("Div", ("exponential", "divisor"), "features"),
        node("MatMul", ("features", "head"), "raw"),
        node("Add", ("raw", "shift"), "logits"),
        node("Softmax", ("logits",), "probs"),
        node("Softmax", ("logits",), "column_probs", axis=-2),
        node("Identity", ("b",), "original_bias"),
    ]
    x = tensor_type("x", ("batch", 3))
    shift = tensor_type("shift", ("batch", 2))
    w_input = tensor_type("w", (4, 3))
    outputs = [tensor_type(name, ("batch", 2)) for name in ("logits", "probs", "column_probs")]
    outputs += [tensor_type("hidden", ("batch", 4)), tensor_type("original_bias", (4,))]

    def build(*, ops=nodes, weights=(weight, bias, divisor, head), version=18, inputs=(x, shift, w_input)):
        graph = b"".join(blob(1, op) for op in ops) + blob(2, "offline FP32 inference")
        graph += b"".join(blob(5, initializer) for initializer in weights)
        graph += b"".join(blob(11, value) for value in inputs)
        graph += b"".join(blob(12, value) for value in outputs)
        return integer(1, 8) + blob(7, graph) + blob(8, integer(2, version))

    model = build()
    files = {
        "model": model,
        "truncated": model[:-1],
        "overflow": b"\xff" * 9 + b"\x02",
        "type": build(inputs=(tensor_type("x", ("batch", 3), dtype=7), shift, w_input)),
        "opset": build(version=12),
        "op": build(ops=[gemm, node("Sin", ("affine",), "hidden"), *nodes[2:]]),
        "domain": build(ops=[gemm, node("Relu", ("affine",), "hidden", domain="custom"), *nodes[2:]]),
        "input": build(ops=[gemm, node("Relu", ("wrong",), "hidden"), *nodes[2:]]),
        "output": build(ops=[gemm, relu, *nodes[2:], node("Identity", ("b",), "hidden")]),
        "attribute": build(ops=[node("Gemm", ("x", "w", "b"), "affine", transA=2), *nodes[1:]]),
        "payload": build(weights=(weight[:-4], bias, divisor, head)),
        "external-range": build(weights=(weight, bias, divisor, external_weight(location, 99, 32))),
        "external-path": build(weights=(weight, bias, divisor, external_weight("../weights.bin", 0, 32))),
    }
    for name, data in files.items():
        (path / f"{name}.onnx").write_bytes(data)


def compare(directory):
    runner = OnnxRunner(directory / "model.onnx")
    rows = 3
    feeds = {
        "x": Tensor([[float(i - 2) / 8, (i + 5) / 4, (3 - i) / 2] for i in range(rows)]),
        "shift": Tensor([[(i + 1) / 16, (-i - 3) / 32] for i in range(rows)]),
    }
    expected = runner(feeds)
    actual = safe_load(directory / "result.safetensors")
    assert expected.keys() == actual.keys()
    observations = 0
    for name, tensor in expected.items():
        result = actual[name].to("CPU")
        assert result.dtype == tensor.dtype == dtypes.float32
        assert result.shape == tensor.shape
        for a, b in zip(result.flatten().tolist(), tensor.flatten().tolist(), strict=True):
            assert math.isclose(a, b, rel_tol=3e-5, abs_tol=2e-6), (name, a, b)
            observations += 1
    print(f"PASS ONNX opset 18, {len(actual)} FP32 outputs ({observations} values) and 12 rejected models")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="also compare the native GPU path")
    parser.add_argument("--runner", type=Path, help="use a compiled tests/test_onnx.mojo executable")
    args = parser.parse_args()
    if not Path(tinygrad.__file__).resolve().is_relative_to(ROOT / "tinygrad"):
        parser.exit(1, "tinygrad must be the local checkout in tinygrad/ (run with uv run --script)\n")
    command = [str(args.runner.resolve())] if args.runner else [
        "pixi", "run", "--locked", "mojo", "run", "-I", ".", "tests/test_onnx.mojo"
    ]
    with TemporaryDirectory(prefix="mojograd-onnx-") as tmp, Context(DEV="CPU"):
        directory = Path(tmp)
        write_models(directory)
        for backend in ("cpu", "gpu") if args.gpu else ("cpu",):
            subprocess.run([*command, tmp, backend], cwd=ROOT, check=True)
            compare(directory)


if __name__ == "__main__":
    main()
