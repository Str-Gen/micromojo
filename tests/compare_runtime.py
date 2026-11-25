# /// script
# dependencies = ["tinygrad==0.14.0"]
# ///
"""Compare native copy/execute and mapped-file contracts with tinygrad 0.14.0."""

import argparse
import json
import subprocess
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from tinygrad import Device, Tensor, dtypes
from tinygrad.helpers import Context

ROOT = Path(__file__).resolve().parents[1]


def arithmetic(device):
    source = Tensor(list(range(-65, 66)), dtype=dtypes.float32, device=device).realize()
    duplicate = source.clone().realize()
    source[130].assign(-1).realize()
    output = (duplicate + duplicate).relu().realize()
    ints = Tensor([16777217, -2147483647, 0, 8, 11], dtype=dtypes.int32, device=device)
    flags = Tensor([True, False, True], dtype=dtypes.bool, device=device)
    assert output.device == Device.canonicalize(device)
    Device[device].synchronize()
    return {
        "fp32": output.to("CPU").tolist(),
        "int32": ints[::-1].to("CPU").tolist(),
        "bool": [int(x) for x in flags[1:].to("CPU").tolist()],
    }


def disk_contract(directory):
    path = directory / "created.bin"
    disk = Tensor.empty(32, device=f"DISK:{path}", dtype=dtypes.uint8).realize()
    view = disk[8:24].bitcast(dtypes.int32).reshape(2, 2)
    seed = Tensor([[16777217, -3], [-2147483647, 9]], dtype=dtypes.int32, device="CPU")
    view.assign(seed.T).realize()
    assert view.dtype == dtypes.int32 and view.shape == (2, 2)
    snapshot = view.to("CPU").realize()
    snapshot[0, 0].assign(12).realize()
    assert view.tolist() == [[16777217, -2147483647], [-3, 9]]
    assert disk.tolist() == list(path.read_bytes())
    copy_path = directory / "copy.bin"
    duplicate = Tensor.empty(2, 2, device=f"DISK:{copy_path}", dtype=dtypes.int32)
    duplicate.assign(view.to("CPU")).realize()
    assert duplicate.tolist() == view.tolist()

    path = directory / "existing.bin"
    data = Tensor(path)
    view = data[3:8195][4094:4098].bitcast(dtypes.float16)[1:2]
    view.assign(Tensor([1.5], dtype=dtypes.float16, device="CPU")).realize()
    assert view.to("CPU").tolist() == [1.5]
    assert data[4099:4101].tolist() == [0, 62]

    path = directory / "empty.bin"
    path.touch()
    empty = Tensor(path)
    assert empty.shape == (0,) and empty.dtype == dtypes.uint8


def null_contract():
    source = Tensor([-1, 2, -3, 4], dtype=dtypes.float32, device="NULL").realize()
    output = (source + source).relu()
    schedule = output.schedule_linear()
    count = len(schedule.src)
    assert count == 1
    with Context(NULL_ALLOW_COPYOUT=0):
        try:
            output.realize().to("CPU").tolist()
        except RuntimeError as error:
            assert "no copyout on NULL" in str(error)
        else:
            raise AssertionError("NULL accepted a tensor readback")
    return count


def compare(args, directory):
    mojo = directory / "mojo"
    oracle = directory / "oracle"
    for target in (mojo, oracle):
        target.mkdir()
        (target / "existing.bin").write_bytes(bytes(range(256)) * 33)

    runner = args.runner
    if runner is None:
        runner = directory / "test_runtime"
        subprocess.run(
            ["pixi", "run", "--locked", "mojo", "build", "-I", ".",
             "tests/test_runtime.mojo", "-o", str(runner)],
            cwd=ROOT, check=True,
        )
    with Context(DEV="CPU"):
        expected = arithmetic("CPU")
        assert arithmetic("PYTHON") == expected, "PYTHON differs from CPU"
        print("PASS tinygrad PYTHON copy and execution against CPU", flush=True)
        expected["dispatch_groups"] = null_contract()
        disk_contract(oracle)
        if args.oracle_device:
            if Device.canonicalize(args.oracle_device).split(":")[0] == "METAL":
                assert dtypes.float64 not in Device[args.oracle_device].renderer.supported_dtypes()
            for name, values in arithmetic(args.oracle_device).items():
                assert values == expected[name], f"{args.oracle_device} {name} mismatch"
            print(f"PASS tinygrad {args.oracle_device} copy and execution against CPU", flush=True)

    cmd = [str(runner.resolve()), str(mojo)]
    if args.gpu_api:
        cmd += ["gpu", args.gpu_api]
    result = subprocess.check_output(cmd, cwd=ROOT, text=True)
    placement, *observations = result.splitlines()
    if args.gpu_api:
        actual_kind, actual_api, name = placement.split("\t")
        assert actual_kind == "gpu" and actual_api == args.gpu_api and name, placement
    else:
        assert placement == "cpu", placement
    seen = set()
    for observation in observations:
        key, value = observation.split("\t", 1)
        assert key not in seen, f"duplicate observation {key}"
        assert json.loads(value) == expected[key], f"{key} mismatch"
        seen.add(key)
    assert seen == expected.keys(), f"missing observations: {expected.keys() - seen}"
    print(f"PASS {placement} copy and execution, and NULL dispatch count")
    for file in ("created.bin", "copy.bin", "existing.bin", "empty.bin"):
        assert (mojo / file).read_bytes() == (oracle / file).read_bytes(), file
    print("PASS mapped DISK allocation, alias assignment and synchronization (4 exact files)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, help="prebuilt test_runtime binary")
    parser.add_argument("--gpu-api", help="require GPU execution via this MAX API, e.g. cuda")
    parser.add_argument("--oracle-device", help="also exercise another tinygrad runtime, e.g. CUDA")
    args = parser.parse_args()
    if version("tinygrad") != "0.14.0":
        parser.error("the oracle requires tinygrad 0.14.0")
    if args.gpu_api and args.runner is None:
        parser.error("--gpu-api requires a runner built for the target accelerator")
    with TemporaryDirectory() as directory:
        compare(args, Path(directory))


if __name__ == "__main__":
    main()
