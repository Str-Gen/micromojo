from std.sys import argv
from std.testing import assert_equal, assert_false, assert_raises, assert_true

from mojograd import (
    DiskTensor,
    DeferredTensor,
    GPU,
    RNG,
    Slice,
    Tensor,
    TypedTensor,
)
from mojograd import inspect_schedule


def disk_contract(directory: String, device: Optional[GPU]) raises:
    var path = directory + "/created.bin"
    var disk = DiskTensor[.uint8].create(path, [32])
    assert_equal(disk.materialize().values(), List[UInt8](length=32, fill=0))
    var view = disk.shrink([(8, 24)]).bitcast[.int32]().reshape([2, 2])
    assert_equal(view.dtype(), DType.int32)
    assert_equal(view.shape(), [2, 2])
    assert_true(view.shares_storage(disk))
    var seed = TypedTensor[.int32](
        [16777217, -3, -2147483647, 9], [2, 2], device=device
    ).permute([1, 0])
    view.assign(seed)
    view.synchronize()
    var snapshot = view.materialize(device=device)
    assert_equal(snapshot.is_gpu(), Bool(device))
    assert_equal(snapshot.values(), [16777217, -2147483647, -3, 9])
    snapshot.set_element(0, 12)
    assert_equal(view.materialize().values(), [16777217, -2147483647, -3, 9])

    var reader = DiskTensor[.int32](path, [2, 2], offset=8)
    assert_equal(reader.materialize().values(), view.materialize().values())
    var duplicate = DiskTensor[.int32].create(directory + "/copy.bin", [2, 2])
    duplicate.assign(reader.materialize())
    duplicate.synchronize()
    assert_false(duplicate.shares_storage(reader))
    assert_equal(duplicate.materialize().values(), view.materialize().values())
    with assert_raises(contains="read-only"):
        reader.assign(seed)
    with assert_raises(contains="equal shapes"):
        view.assign(seed.reshape([4]))
    with assert_raises(contains="must be contiguous"):
        _ = view.shrink([(0, 2), (0, 1)])
    with assert_raises(contains="outside the file"):
        _ = DiskTensor[.int32](path, [7], offset=8)
    with assert_raises(contains="byte range"):
        _ = DiskTensor[.int32](path, [Int.MAX])
    with assert_raises(contains="unable to publish"):
        _ = DiskTensor[.uint8].create(path, [64])
    assert_equal(reader.materialize().values(), [16777217, -2147483647, -3, 9])
    assert_equal(
        DiskTensor[.float16](path, [0], offset=32).materialize().shape(), [0]
    )
    assert_equal(
        DiskTensor[.uint8]
        .create(directory + "/empty.bin", [0])
        .materialize()
        .values(),
        [],
    )

    # The initial file is written by the oracle harness. This mapping starts
    # inside a page and the writable alias reaches a later page.
    var long_path = directory + "/existing.bin"
    var outer = DiskTensor[.uint8](long_path, [8192], offset=3, writable=True)
    var alias = outer.shrink([(4094, 4098)]).bitcast[.float16]()
    var late = alias.shrink([(1, 2)])
    late.assign(TypedTensor[.float16]([1.5], [1], device=device))
    late.synchronize()
    var reopened = DiskTensor[.float16](long_path, [1], offset=4099)
    assert_equal(reopened.materialize().values(), [1.5])
    assert_equal(outer.shrink([(4096, 4098)]).materialize().values(), [0, 62])


def arithmetic_contract(device: Optional[GPU]) raises:
    var input = List[Float32](capacity=131)
    for i in range(-65, 66):
        input.append(Float32(i))
    var source = Tensor(input^, [131]).to(device)
    var duplicate = source.clone()
    assert_equal(duplicate.is_gpu(), Bool(device))
    assert_false(duplicate.shares_storage(source))
    source.set_element(130, -1)
    var output = (duplicate + duplicate).relu()
    assert_equal(output.is_gpu(), Bool(device))

    var ints = (
        TypedTensor[.int32](
            [16777217, -2147483647, 0, 8, 11], [5], device=device
        )
        .slice([Slice(step=-1)])
        .contiguous()
    )
    var bits = (
        TypedTensor[.bool]([True, False, True], [3], device=device)
        .slice([Slice(1, 3)])
        .contiguous()
    )
    assert_equal(ints.is_gpu(), Bool(device))
    assert_equal(bits.is_gpu(), Bool(device))
    if case .Some(gpu) = device:
        var pending = gpu.execution_stats()
        assert_true(pending.host_to_device >= 3)
        assert_true(pending.device_to_device >= 1)
        assert_true(pending.kernel_launches >= 4)
        assert_equal(pending.device_to_host, 0)
        assert_true(pending.peak_live_bytes >= 131 * 4)
        gpu.synchronize()

    print("fp32", output.values(), sep="\t")
    print("int32", ints.values(), sep="\t")
    var flags = List[Int]()
    for flag in bits.values():
        flags.append(Int(flag))
    print("bool", flags, sep="\t")
    if case .Some(gpu) = device:
        assert_true(gpu.execution_stats().device_to_host >= 3)


def float64_contract(device: Optional[GPU]) raises:
    var wide = TypedTensor[.float64]([16777217.0, -2.0], [2])
    var reverse_view = wide.slice([Slice(step=-1)]).contiguous()
    wide.set_element(0, 0)
    assert_equal(reverse_view.values(), [-2.0, 16777217.0])
    if case .Some(gpu) = device:
        if gpu.api() == "metal":
            with assert_raises(contains="Metal does not support float64"):
                _ = reverse_view.to(gpu.copy())
            with assert_raises(contains="Metal does not support float64"):
                _ = TypedTensor[.float64]([], [0], device=gpu.copy())
            var narrow = TypedTensor[.float32].scalar(0, device=gpu.copy())
            with assert_raises(contains="Metal does not support float64"):
                _ = narrow.cast[.float64]()
            var bits = TypedTensor[.uint64].scalar(0, device=gpu.copy())
            with assert_raises(contains="Metal does not support float64"):
                _ = bits.bitcast[.float64]()
            var rng = RNG(1337)
            var control = RNG(1337)
            with assert_raises(contains="Metal does not support float64"):
                _ = rng.rand[.float64]([3], device=gpu.copy())
            assert_equal(rng.rand([3]).values(), control.rand([3]).values())
            with assert_raises(contains="Metal does not support float64"):
                _ = rng.randn[.float64]([0], device=gpu.copy())
            with assert_raises(contains="Metal does not support float64"):
                _ = rng.normal[.float64]([3], device=gpu.copy())
            assert_equal(
                rng.rand([3], device=gpu.copy()).values(),
                control.rand([3], device=gpu.copy()).values(),
            )


def inspect_contract() raises:
    var x = DeferredTensor(Tensor([-1, 2, -3, 4], [4]))
    var y = (x + x).relu()
    var first = inspect_schedule([y.copy()])
    var second = inspect_schedule([y.copy()])
    assert_equal(len(first.groups), 1)
    assert_equal(first.groups[0], second.groups[0])
    assert_equal(len(first.groups[0]), 2)
    for index in first.groups[0]:
        assert_false(second.nodes[index].realized)
    print("dispatch_groups", len(second.groups), sep="\t")


def main() raises:
    var args = argv()
    if len(args) != 2 and len(args) != 4:
        raise Error("usage: test_runtime <fixture-directory> [gpu <MAX API>]")
    var device: Optional[GPU] = None
    if len(args) == 4:
        if args[2] != "gpu":
            raise Error("expected gpu mode")
        var gpu = GPU()
        assert_equal(gpu.api(), String(args[3]))
        assert_true(Bool(gpu.name()))
        print("gpu", gpu.api(), gpu.name(), sep="\t")
        device = gpu^
    else:
        print("cpu", sep="\t")
    arithmetic_contract(device)
    if case .Some(gpu) = device:
        assert_equal(gpu.execution_stats().live_bytes, 0)
    float64_contract(device)
    disk_contract(String(args[1]), device)
    inspect_contract()
