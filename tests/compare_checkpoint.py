# /// script
# dependencies = ["tinygrad==0.14.0"]
# ///
"""Exchange binary state with the pinned tinygrad oracle and replay one update."""

import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from tinygrad import Tensor, dtypes, nn
from tinygrad.helpers import Context
from tinygrad.nn.state import get_state_dict, load_state_dict, safe_load, safe_save

from replay_support import check_gpu_placement

ROOT = Path(__file__).resolve().parents[1]
WEIGHT = [[0.2, -0.3, 0.4], [0.1, 0.5, -0.25]]
RNG_KEY = "rng.threefry.v1"
EXTRA_KEY = 'key"\\\n☃😃'


def write_fixtures(directory):
    # Port the signed/unsigned, BF16, and other concrete types in
    # TestSafetensors.test_save_all_dtypes and test_load_supported_types.
    integer_types = {
        "I8": dtypes.int8, "U8": dtypes.uint8, "I16": dtypes.int16, "U16": dtypes.uint16,
        "I32": dtypes.int32, "U32": dtypes.uint32, "I64": dtypes.int64, "U64": dtypes.uint64,
    }
    tensors = {tag: Tensor([dtype.min, 0, dtype.max], dtype=dtype)
               for tag, dtype in integer_types.items()}
    tensors |= {
        "BOOL": Tensor([False, True, False], dtype=dtypes.bool),
        "F16": Tensor([0x8000, 0x3c00, 0x7e41], dtype=dtypes.uint16).bitcast(dtypes.float16),
        "BF16": Tensor([0x8000, 0x3f80, 0x7fc1], dtype=dtypes.uint16).bitcast(dtypes.bfloat16),
        "F32": Tensor([0x80000000, 0x3f000000, 0x7fc01234], dtype=dtypes.uint32).bitcast(dtypes.float32),
        "F64": Tensor([0x8000000000000000, 0x3ff0000000000000, 0x7ff8000000000042],
                      dtype=dtypes.uint64).bitcast(dtypes.float64),
        EXTRA_KEY: Tensor([[3.25], [-1.5]], dtype=dtypes.float32),
        "scalar": Tensor(-3.5, dtype=dtypes.float32),
    }
    exchange = directory / "upstream.safetensors"
    safe_save(tensors, str(exchange), {"description": "state 😃"})
    # The pinned writer attempts to allocate even a zero-byte DISK tensor.
    data = exchange.read_bytes()
    start = 8 + struct.unpack_from("<Q", data)[0]
    header = json.loads(data[8:start])
    length = len(data) - start
    header[""] = {"dtype": "I32", "shape": [2, 0, 3], "data_offsets": [length, length]}
    write_archive(exchange, json.dumps(header), data[start:])
    (directory / "protected").mkdir()
    (directory / "raw").write_bytes(struct.pack("<7i", 999, *range(6)))
    raw = Tensor(directory / "raw")[4:].bitcast(dtypes.int32).reshape(2, 3)
    assert raw.tolist() == [[0, 1, 2], [3, 4, 5]]
    assert raw.to("CPU")[:, 1:].T.tolist() == [[1, 4], [2, 5]]

    # TestNN.test_load_state_dict and test_load_conv_num_batches_tracked,
    # with deterministic weights and the archive's length-one counter.
    conv = nn.Conv2d(3, 5, 3)
    state = {"weight": (Tensor.arange(135).float() / 32).reshape(5, 3, 3, 3),
             "bias": Tensor([0.25, -2, 3, -4, 5], dtype=dtypes.float32)}
    safe_save(state, str(directory / "conv.safetensors"))
    load_state_dict(conv, safe_load(directory / "conv.safetensors"), verbose=False)
    assert get_state_dict(conv)["weight"].tolist() == state["weight"].tolist()

    norm = nn.BatchNorm(1, track_running_stats=False)
    state = {"weight": Tensor.ones(1), "bias": Tensor.zeros(1),
             "num_batches_tracked": Tensor([7], dtype=dtypes.int64)}
    safe_save(state, str(directory / "norm.safetensors"))
    load_state_dict(norm, safe_load(directory / "norm.safetensors"), verbose=False)
    assert norm.num_batches_tracked.shape == () and norm.num_batches_tracked.item() == 7

    changed = {"weight": Tensor.zeros(5, 3, 3, 3)}
    safe_save(changed, str(directory / "partial.safetensors"))
    safe_save(changed | {"bias": Tensor.zeros(2)}, str(directory / "bad-shape.safetensors"))
    safe_save({RNG_KEY: Tensor([203, 0, 2, 0, 0], dtype=dtypes.uint64)},
              str(directory / "invalid-rng.safetensors"))

    entry = '"t":{"dtype":"I32","shape":[1],"data_offsets":[0,4]}'
    invalid = {
        "duplicate": ("{" + entry + "," + entry + "}", b"\0" * 4),
        "gap": ("{" + entry.replace("[0,4]", "[4,8]") + "}", b"\0" * 8),
        "overlap": ("{" + entry + "," + entry.replace('"t"', '"u"') + "}", b"\0" * 4),
        "bad-dtype": ("{" + entry.replace('"I32"', '"F8_E4M3"') + "}", b"\0" * 4),
        "bad-escape": ('{"\\uD800":' + entry.split(":", 1)[1] + "}", b"\0" * 4),
        "bad-empty": ("{" + entry + ',"e":{"dtype":"U8","shape":[0],"data_offsets":[1,1]}}', b"\0" * 4),
        "trailing": ("{" + entry + "}?", b"\0" * 4),
    }
    (directory / "short").write_bytes(b"\0" * 7)
    for name, (header, payload) in invalid.items():
        write_archive(directory / name, header, payload)


def write_archive(path, header, payload):
    header = header.encode()
    header = header.ljust((len(header) + 7) // 8 * 8, b" ")
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)


def archive_bytes(path):
    data = path.read_bytes()
    start = 8 + struct.unpack_from("<Q", data)[0]
    header = json.loads(data[8:start])
    metadata = header.pop("__metadata__", {})
    entries = {
        name: (entry["dtype"], entry["shape"],
               data[start + entry["data_offsets"][0]:start + entry["data_offsets"][1]])
        for name, entry in header.items()
    }
    return metadata, entries


def check_exchange(directory, *, metal):
    meta, expected = archive_bytes(directory / "upstream.safetensors")
    actual_meta, actual = archive_bytes(directory / "mojo.safetensors")
    expected["view"] = ("I32", [2, 2], struct.pack("<4i", 1, 4, 2, 5))
    if metal:
        del expected["F64"]
    assert actual_meta == meta
    assert actual == expected
    oracle = safe_load(directory / "mojo.safetensors")
    tag_to_dtype = nn.state.safe_dtypes
    for key, (tag, shape, raw) in expected.items():
        tensor = oracle[key]
        assert tensor.dtype == tag_to_dtype[tag] and list(tensor.shape) == shape, key
        if raw:
            assert bytes(tensor.flatten().bitcast(dtypes.uint8).tolist()) == raw, key
    assert not list(directory.glob(".mojograd-save.*")), "temporary checkpoint leaked"
    return len({tag for tag, _, _ in expected.values()})


def make_reference(lr):
    model = SimpleNamespace(linear=nn.Linear(3, 2, bias=False), norm=nn.BatchNorm(2))
    model.linear.weight.assign(Tensor(WEIGHT, dtype=dtypes.float32))
    adam = nn.optim.AdamW([model.norm.weight, model.norm.bias],
                          lr=lr, b1=0.8, b2=0.9, weight_decay=0.02, fused=False)
    muon = nn.optim.Muon([model.linear.weight], lr=0.015, weight_decay=0.03,
                          momentum=0.7, ns_steps=2, fused=False)
    return model, nn.optim.OptimizerGroup(adam, muon)


def reference_state(model, group):
    state = get_state_dict(model, prefix="model.")
    adam, muon = group[0], group[1]
    for i, opt in enumerate((adam, muon)):
        state[f"optimizer.{i}.lr"] = opt.lr
    for category, tensors in (("first", adam.m), ("second", adam.v),
                              ("beta_power", [adam.b1_t, adam.b2_t])):
        state.update({f"optimizer.0.{category}.{i}": tensor for i, tensor in enumerate(tensors)})
    state["optimizer.1.momentum.0"] = muon.b[0]
    return state


def reference_step(model, group):
    with Context(TRAINING=1):
        group.zero_grad()
        x = Tensor([[1, 2, -1], [0.5, -0.5, 1], [-1, 1, 3], [2, 0, -2]])
        y = Tensor([[1, -0.5], [0.25, 0], [-1, 0.75], [0, 2]])
        prediction = model.norm(model.linear(x)).dropout(0.25)
        error = prediction - y
        loss = (error * error).mean()
        loss.backward()
        # Observe the eager step boundary before mutable leaves are updated.
        Tensor.realize(prediction, loss, model.norm.running_mean, model.norm.running_var,
                       model.norm.num_batches_tracked, *(p.grad for p in group.params))
        group.step()
    return {"prediction": prediction, "loss": loss}


def save_reference_checkpoint(directory):
    model, group = make_reference(0.025)
    Tensor.manual_seed(203)
    Tensor.rand(3).realize()
    reference_step(model, group)
    group[0].lr.assign(Tensor([0.017])).realize()
    key, seed = Tensor._device_seeds["CPU"].tolist()
    low, high = Tensor._device_rng_counters["CPU"].tolist()
    state = reference_state(model, group)
    state[RNG_KEY] = Tensor([seed, key, low | high << 32, 0, 0], dtype=dtypes.uint64)
    safe_save(state, str(directory / "reference-checkpoint.safetensors"))
    return reference_result(model, group)


def reference_result(model, group):
    outputs = reference_step(model, group)
    state = reference_state(model, group) | outputs | {"next_cpu_draw": Tensor.rand(9)}
    state |= {f"grad.{i}": p.grad for i, p in enumerate(group.params)}
    return {key: tensor.contiguous().realize() for key, tensor in state.items()}


def reference_from_native(path):
    loaded = safe_load(path)
    model, group = make_reference(0.75)
    for name, destination in reference_state(model, group).items():
        source = loaded[name].to("CPU")
        assert destination.dtype == source.dtype
        destination.assign(source.reshape(destination.shape)).realize()
    seed, key, offset, gpu_key, gpu_offset = loaded[RNG_KEY].tolist()
    assert gpu_key == gpu_offset == 0
    Tensor.manual_seed(seed)
    Tensor._device_seeds["CPU"] = Tensor([key, seed], dtype=dtypes.uint32)
    Tensor._device_rng_counters["CPU"] = Tensor([offset & 0xFFFFFFFF, offset >> 32], dtype=dtypes.uint32)
    return reference_result(model, group)


def check_result(path, expected):
    actual = safe_load(path)
    assert actual.keys() == expected.keys()
    for name, tensor in expected.items():
        observed = actual[name]
        assert observed.dtype == tensor.dtype, name
        assert observed.shape == tensor.shape or (
            name.endswith(".lr") and observed.shape == () and tensor.shape == (1,)
        ), name
        for a, b in zip(observed.flatten().tolist(), tensor.flatten().tolist(), strict=True):
            if not tensor.dtype == dtypes.float32 or name.startswith("next_") or name.endswith(".lr"):
                assert a == b, (name, a, b)
            else:
                assert math.isclose(a, b, abs_tol=3e-6, rel_tol=3e-5), (name, a, b)
    return len(expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--target-accelerator", help="Mojo target for GPU replay (default sm_120)")
    parser.add_argument("--gpu-api", help="require this MAX API (metal enables the Metal dtype scope)")
    parser.add_argument("--runner", type=Path, help="use a compiled tests/test_checkpoint.mojo executable")
    args = parser.parse_args()
    if args.target_accelerator and (not args.gpu or args.runner):
        parser.error("--target-accelerator requires --gpu and is incompatible with --runner")
    if args.gpu_api and not args.gpu:
        parser.error("--gpu-api requires --gpu")
    assert version("tinygrad") == "0.14.0", "requires the tinygrad 0.14.0 oracle"
    backend = "gpu" if args.gpu else "cpu"
    with TemporaryDirectory(prefix="mojograd-checkpoint-") as temporary, Context(DEV="CPU"):
        directory = Path(temporary)
        write_fixtures(directory)
        expected = save_reference_checkpoint(directory)
        target = ["--target-accelerator", args.target_accelerator or "sm_120"] if args.gpu else []
        command = [str(args.runner.resolve())] if args.runner else [
            "pixi", "run", "--locked", "mojo", "run", "-I", ".", *target, "tests/test_checkpoint.mojo"
        ]
        # Keep build and runtime diagnostics on stderr, including initialization failures.
        result = subprocess.run([*command, temporary, backend], cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True)
        print(result.stdout, end="", flush=True)
        check_gpu_placement(result.stdout, int(args.gpu), args.gpu_api)
        metal = args.gpu_api == "metal"
        dtypes_exchanged = check_exchange(directory, metal=metal)
        raw = archive_bytes(directory / "uninterrupted.safetensors")
        assert raw == archive_bytes(directory / "resumed.safetensors")
        print(f"{backend.upper()} PASS bidirectional safetensors ({dtypes_exchanged} dtypes), tagged state and raw file views")
        if metal:
            print("METAL PASS FP64 safetensors placement rejected")
        print(f"{backend.upper()} PASS exact training resume ({len(raw[1])} tensors)")
        if not args.gpu:
            size = check_result(directory / "exchanged.safetensors", expected)
            from_native = reference_from_native(directory / "checkpoint.safetensors")
            check_result(directory / "uninterrupted.safetensors", from_native)
            check_result(directory / "uninterrupted.safetensors", expected)
            print(f"CPU PASS tinygrad ↔ Mojo next-update exchange ({size} tensors per comparison)")


if __name__ == "__main__":
    main()
