# /// script
# dependencies = ["tinygrad==0.14.0"]
# ///
"""Build offline GGUF files and compare native archive and inference results."""

import argparse
from importlib.metadata import version
import math
import os
from pathlib import Path
import random
import struct
import subprocess
from tempfile import TemporaryDirectory

from tinygrad import Tensor, dtypes
from tinygrad.helpers import Context
from tinygrad.llm.gguf import gguf_load
from tinygrad.nn.state import safe_load

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ("Hi!  there  1234\r\n\t   ", "I'M don't\nagain?!", "//, a<|im_end|>z", "one  two \tthree")
PROMPT = "hi<|bos|> there"
QUANTS = {2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34),
          12: (256, 144), 13: (256, 176), 14: (256, 210), 23: (256, 136),
          39: (32, 17), 41: (128, 18)}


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
        if kind == 39:
            block[0] = (0, 1, 127, 128)[i % 4]
            block[1] = 0x08  # negative and positive zero
        elif kind == 14:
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


def write_model(directory, arch):
    llama = arch == "llama"
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    escaped = iter(range(256, 512))
    tokens = [chr(b if b in direct else next(escaped)) for b in range(256)]
    tokens += ["hi", "Ġthe", "re", "Ġthere", "I'M", "123", "<|bos|>", "<|eos|>", "<|im_end|>"]
    dim, hidden, heads, kv_heads, width = 32, 48, 4, 2, 8
    rope = width if arch == "qwen2" else 4
    metadata = [
        ("general.architecture", 8, arch),
        ("tokenizer.ggml.pre", 8, "llama3" if llama else "qwen2"),
        ("tokenizer.ggml.tokens", 9, (8, tokens)),
        ("tokenizer.ggml.token_type", 9, (5, [1] * 262 + [3] * 3)),
        ("tokenizer.ggml.bos_token_id", 4, 262),
        ("tokenizer.ggml.eos_token_id", 4, 263),
        ("tokenizer.ggml.add_bos_token", 7, llama),
    ]
    metadata += [(f"{arch}.{key}", 4, value) for key, value in {
        "block_count": 2, "context_length": 24, "embedding_length": dim, "feed_forward_length": hidden,
        "attention.head_count": heads, "attention.head_count_kv": kv_heads,
        "attention.key_length": width, "rope.dimension_count": rope,
    }.items()]
    metadata += [(f"{arch}.attention.layer_norm_rms_epsilon", 6, 1e-5), (f"{arch}.rope.freq_base", 6, 10000.0)]
    rng = random.Random({"llama": 21, "qwen2": 24, "qwen3": 42}[arch])
    entries = []

    def weight(name, shape, kind=0, center=0, scale=0.12):
        count = math.prod(shape)
        if kind == 8:
            payload = b"".join(struct.pack("<e32b", 0.00390625, *(rng.randrange(-31, 32) for _ in range(32)))
                               for _ in range(count // 32))
        else:
            fmt = "e" if kind == 1 else "f"
            payload = struct.pack(f"<{count}{fmt}", *(center + rng.uniform(-scale, scale) for _ in range(count)))
        entries.append((name + ".weight", shape, kind, payload))

    weight("token_embd", (len(tokens), dim), 8)
    weight("output_norm", (dim,), 1, center=1)
    if not llama:
        weight("output", (len(tokens), dim), 1)
    for i in range(2):
        p = f"blk.{i}."
        weight(p + "attn_norm", (dim,), center=1)
        weight(p + "ffn_norm", (dim,), center=1)
        for label, rows in (("q", heads * width), ("k", kv_heads * width), ("v", kv_heads * width)):
            weight(p + "attn_" + label, (rows, dim), 8 if label == "q" else 1)
            if not llama:
                bias = struct.pack(f"<{rows}f", *(rng.uniform(-0.04, 0.04) for _ in range(rows)))
                entries.append((p + "attn_" + label + ".bias", (rows,), 0, bias))
                if arch == "qwen3" and label in ("q", "k"):
                    weight(p + "attn_" + label + "_norm", (width,), center=1)
        weight(p + "attn_output", (dim, heads * width))
        weight(p + "ffn_gate", (hidden, dim), 8)
        weight(p + "ffn_up", (hidden, dim))
        weight(p + "ffn_down", (dim, hidden))
    (directory / f"{arch}.gguf").write_bytes(build(entries, metadata))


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


def logits(model, tokens, position):
    x = model.token_embd(Tensor([tokens], dtype=dtypes.int32)).float()
    for block in model.blk:
        x = block(x, position)
    return model.output(model.output_norm(x[:, -1:])).flatten().tolist()


def close(actual, expected, name):
    assert len(actual) == len(expected)
    for i, (a, b) in enumerate(zip(actual, expected)):
        assert math.isclose(a, b, rel_tol=2e-4, abs_tol=2e-5), (name, i, a, b)


def check_model(directory, arch, tokenizer_class, transformer_class):
    # Materializing the reference weights preserves the same FP16 rounding
    # boundaries as native eager loading on the CPU renderer.
    model, metadata = transformer_class.from_gguf(directory / f"{arch}.gguf", max_context=24, realize=True)
    tokenizer = tokenizer_class.from_gguf_kv(metadata)
    actual = {name: tensor.to("CPU").tolist()
              for name, tensor in safe_load(directory / f"{arch}-result.safetensors").items()}
    prompt = tokenizer.encode(PROMPT)
    assert actual["prompt"] == prompt
    samples = [tokenizer.encode(sample) for sample in SAMPLES]
    assert actual["boundaries"] == list(map(len, samples))
    assert actual["samples"] == [token for sample in samples for token in sample]
    outputs = {
        "prefill": logits(model, prompt, 0),
        "decode1": logits(model, [121], len(prompt)),
        "decode2": logits(model, [122], len(prompt) + 1),
        "full1": logits(model, prompt + [121], 0),
        "full2": logits(model, prompt + [121, 122], 0),
        "reset": logits(model, [4, 5], 0),
    }
    for name, expected in outputs.items():
        close(actual[name], expected, f"{arch}.{name}")
    close(actual["decode1"], actual["full1"], f"{arch}.first cached versus full")
    close(actual["decode2"], actual["full2"], f"{arch}.second cached versus full")
    close(actual["reset"], actual["fresh"], f"{arch}.reset versus fresh")
    print(f"PASS {arch} tokenizer and {len(outputs)} x {len(outputs['prefill'])} logits")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="also compare the native GPU path")
    parser.add_argument("--runner", type=Path, help="use a compiled tests/test_gguf.mojo executable")
    args = parser.parse_args()
    if version("tinygrad") != "0.14.0":
        parser.exit(1, "the oracle requires tinygrad 0.14.0\n")
    command = [str(args.runner.resolve())] if args.runner else [
        "pixi", "run", "--locked", "mojo", "run", "-I", ".", "tests/test_gguf.mojo"
    ]
    os.environ["HALF"] = "1"
    try:
        from tinygrad.llm.cli import SimpleTokenizer
        from tinygrad.llm.model import Transformer
    except ModuleNotFoundError as exc:
        if exc.name != "tinygrad.llm.kernels":
            raise
        parser.exit(1, "put the pinned tinygrad source tree on PYTHONPATH for the LLM kernels package\n")
    with TemporaryDirectory(prefix="mojograd-gguf-") as tmp, Context(DEV="CPU"):
        directory = Path(tmp)
        write_archives(directory)
        for arch in ("llama", "qwen2", "qwen3"):
            write_model(directory, arch)
        for backend in ("cpu", "gpu") if args.gpu else ("cpu",):
            subprocess.run([*command, tmp, backend], cwd=ROOT, check=True)
            check_archives(directory)
            for arch in ("llama", "qwen2", "qwen3"):
                check_model(directory, arch, SimpleTokenizer, Transformer)


if __name__ == "__main__":
    main()
