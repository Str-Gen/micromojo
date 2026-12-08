# /// script
# dependencies = ["tinygrad"]
#
# [tool.uv.sources]
# tinygrad = { path = "../tinygrad", editable = true }
# ///
"""Build offline GGUF files and compare native archive results."""

import argparse
from pathlib import Path
import random
import struct
import subprocess
from tempfile import TemporaryDirectory

import tinygrad
from tinygrad.helpers import Context
from tinygrad.llm.gguf import gguf_load
from tinygrad.nn.state import safe_load

ROOT = Path(__file__).resolve().parents[1]
QUANTS = {2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34),
          12: (256, 144), 13: (256, 176), 14: (256, 210), 23: (256, 136),
          41: (128, 18)}


def text(value):
    data = value.encode() if isinstance(value, str) else value
    return struct.pack("<Q", len(data)) + data


def field(kind, value):
    if kind == 8:
        return text(value)
    if kind == 9:
        subtype, values = value
        return struct.pack("<IQ", subtype, len(values)) + b"".join(field(subtype, v) for v in values)
    return struct.pack("<" + "BbHhIif?  Qqd"[kind], value)


def build(entries, metadata=(), *, alignment=32, format_version=3, offsets=None):
    data = b""
    buf = bytearray(struct.pack("<4sIQQ", b"GGUF", format_version, len(entries), len(metadata)))
    for key, kind, value in metadata:
        buf += text(key) + struct.pack("<I", kind) + field(kind, value)
    for i, (name, shape, kind, payload) in enumerate(entries):
        data += bytes(-len(data) % alignment)
        offset = offsets[i] if offsets is not None else len(data)
        buf += text(name) + struct.pack("<I", len(shape))
        buf += struct.pack(f"<{len(shape)}QIQ", *reversed(shape), kind, offset)
        data += payload
    return bytes(buf) + bytes(-len(buf) % alignment) + data


def quant_blocks(kind, blocks, rng):
    _, size = QUANTS[kind]
    data = bytearray()
    for i in range(blocks):
        block = bytearray(rng.randbytes(size))
        scale = -0.140625 if i % 2 else 0.21875
        if kind == 14:
            struct.pack_into("<e", block, 208, scale)
        else:
            struct.pack_into("<e", block, 0, scale)
            if kind in (3, 7, 12, 13):
                struct.pack_into("<e", block, 2, -scale / 4)
        data += block
    return bytes(data)


def write_archives(directory):
    native = [
        (0, "I", (0, 0x80000000, 0x7fc01234, 0x3f800000, 0xbf000000, 0xff800000)),
        (1, "H", (0x8000, 0x7e51, 0x7c00)),
        (24, "b", (-128, 0, 127)),
        (25, "h", (-(1 << 15), 0, (1 << 15) - 1)),
        (26, "i", (-(1 << 31), 0, (1 << 31) - 1)),
        (27, "q", (-(1 << 63), (1 << 60) + 1, (1 << 63) - 1)),
        (28, "Q", (0x8000000000000000, 0x7ff8000000000025, 0x3ff0000000000000)),
        (30, "H", (0x8000, 0x7fc2, 0x3f80)),
    ]
    first = [(f"native-{kind}", (len(values),), kind, struct.pack("<" + fmt * len(values), *values))
             for kind, fmt, values in native]
    first[0] = (first[0][0], (2, 3), *first[0][2:])
    rng = random.Random(21)
    second = [(f"quant-{kind}", (2, 2, width), kind, quant_blocks(kind, 4, rng))
              for kind, (width, _) in QUANTS.items()]
    fields = [("general.name", 8, "Tiny archive ☃"), ("general.alignment", 4, 64),
              ("split.count", 2, 2), ("split.no", 2, 0), ("signed", 3, -123),
              ("wide", 10, (1 << 64) - 1), ("double", 12, -0.125),
              ("flag", 7, True), ("empty", 9, (5, ())),
              ("strings", 9, (8, ("", "é😃"))), ("integers", 9, (5, (10, -20)))]
    (directory / "weights-00001-of-00002.gguf").write_bytes(build(first, fields, alignment=64, format_version=2))
    (directory / "weights-00002-of-00002.gguf").write_bytes(build(second, [("split.count", 2, 2), ("split.no", 2, 1)]))
    valid = build(first[:1])
    malformed = {
        "bad-magic": b"FUGG" + valid[4:],
        "bad-version": valid[:4] + struct.pack("<I", 4) + valid[8:],
        "short-header": valid[:23],
        "bad-count": valid[:8] + struct.pack("<Q", (1 << 64) - 1) + valid[16:],
        "bad-align": build(first[:1], [("general.alignment", 4, 3)]),
        "invalid-utf8": build(first[:1], [("name", 8, b"\xff")]),
        "overlap": build(first[:2], offsets=(0, 0)),
        "out-of-file": valid[:-1],
        "bad-block": build([("bad", (2, 16), 8, quant_blocks(8, 1, rng))]),
        "duplicate-key": build(first[:1], [("name", 8, "a"), ("name", 8, "b")]),
        "duplicate-tensor": build(first[:1] * 2),
        "missing-00001-of-00002": build(first[:1], [("split.count", 4, 2)]),
        "wrong-00002-of-00002": build(first[:1], [("split.count", 4, 2), ("split.no", 4, 1)]),
    }
    for name, blob in malformed.items():
        (directory / f"{name}.gguf").write_bytes(blob)


def bytes_of(tensor):
    return bytes(tensor.to("CPU").contiguous().realize()._buffer().as_memoryview())


def check_archives(directory):
    metadata, expected = gguf_load(directory / "weights-00001-of-00002.gguf")
    actual = safe_load(directory / "weights-result.safetensors")
    assert expected.keys() == actual.keys()
    assert metadata["wide"] == (1 << 64) - 1
    assert metadata["strings"] == ["", "é😃"]
    for name, tensor in expected.items():
        reference = bytes_of(tensor)
        result = bytes_of(actual[name])
        assert (actual[name].shape, actual[name].dtype) == (tensor.shape, tensor.dtype), name
        if result != reference:
            actual_values, expected_values = actual[name].to("CPU").flatten().tolist(), tensor.flatten().tolist()
            first = next((i for i, (a, b) in enumerate(zip(actual_values, expected_values)) if a != b), None)
            detail = (first, actual_values[first], expected_values[first]) if first is not None else "same numerical values"
            raise AssertionError(f"{name}: payload bits differ ({detail})")
    print(f"PASS GGUF v2/v3 split archive, {len(actual)} exact tensor payloads and 13 malformed files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="also compare the native GPU path")
    parser.add_argument("--runner", type=Path, help="use a compiled tests/test_gguf.mojo executable")
    args = parser.parse_args()
    if not Path(tinygrad.__file__).resolve().is_relative_to(ROOT / "tinygrad"):
        parser.exit(1, "tinygrad must be the local checkout in tinygrad/ (run with uv run --script)\n")
    command = [str(args.runner.resolve())] if args.runner else [
        "pixi", "run", "--locked", "mojo", "run", "-I", ".", "tests/test_gguf.mojo"
    ]
    with TemporaryDirectory(prefix="mojograd-gguf-") as tmp, Context(DEV="CPU"):
        directory = Path(tmp)
        write_archives(directory)
        for backend in ("cpu", "gpu") if args.gpu else ("cpu",):
            subprocess.run([*command, tmp, backend], cwd=ROOT, check=True)
            check_archives(directory)


if __name__ == "__main__":
    main()
