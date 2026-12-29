"""Compare Flywheel windows and resident RGB batches through the same JEPA step."""

from std.math import ceildiv, isfinite
from std.sys import argv
from std.testing import assert_equal
from std.time import perf_counter_ns

from flywheel import DeviceWindow, FileWindows, ReadMethod
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from micromojo import AdamW, Device, LAMB, RNG
from jepa import PatchGrid, patchify
from jepa_pair import Shard
from ramp_common import F32


def _patch_rgb(
    src: ImmPointer[Byte, ImmUntrackedOrigin],
    dst: MutPointer[Float32, MutUntrackedOrigin],
    count: Int64,
    width: Int64,
):
    # A row of four RGB pixels fits in three consecutive 4-byte words.
    var i = global_idx.x
    if i < Int(count):
        var side = Int(width)
        var row, word = divmod(i, 3)
        var patch, dy = divmod(row, 4)
        var grid_row, col = divmod(patch, side)
        var offset = ((grid_row * 4 + dy) * side + col) * 3 + word
        var v = src.unsafe_offset(offset * 4).unsafe_load[width=4, alignment=4]().cast[.float32]()
        dst.unsafe_offset(i * 4).unsafe_store[alignment=16](v * (1.0 / 128) - 1)


def decode(ctx: DeviceContext[], data: DeviceBuffer[.uint8], x: F32, side: Int) raises:
    var count = len(data) // 4
    ctx.enqueue_function[_patch_rgb](
        data, x.node[].buf[], Int64(count), Int64(side), grid_dim=ceildiv(count, 256), block_dim=256
    )


def compare(a: Shard, b: Shard, first: LAMB, second: LAMB, train: Bool) raises:
    assert_equal(a.x.values(), b.x.values())
    for i in range(len(a.result[])):
        if not isfinite(a.result[][i].square().mean().item()):
            raise Error("nonfinite JEPA output")
        assert_equal(a.result[][i].values(), b.result[][i].values())
    if train:
        for i in range(len(first.params)):
            assert_equal(first.params[i].grad().values(), second.params[i].grad().values())
            assert_equal(first.params[i].values(), second.params[i].values())
            assert_equal(first.m[i].values(), second.m[i].values())
            assert_equal(first.v[i].values(), second.v[i].values())
        for i in range(len(a.frozen)):
            assert_equal(a.frozen[i].values(), b.frozen[i].values())


def measure(
    d: Device, mut source: FileWindows, resident: DeviceBuffer[.uint8], side: Int, batch: Int, width: Int, train: Bool,
    *, redraw: Bool = False,
) raises:
    var ctx = d.gpu_context()
    var grid = PatchGrid(1, side, side)
    var size = batch * grid.size() * 48
    var steps = len(resident) // size
    var left = Shard(d, grid, 0, batch, batch, width)
    var right = Shard(d, grid, 0, batch, batch, width)
    var first = AdamW(left.model.parameters(), lr=1e-4)
    var second = AdamW(right.model.parameters(), lr=1e-4)

    def compute(shard: Shard) raises {imm}:
        if train:
            shard.compute()
        else:
            with d.no_grad():
                shard.result[].append(shard.model.encoder(shard.x))

    def one() raises {imm}:
        compute(left)

    def two() raises {imm}:
        compute(right)

    var a = d.capture(one)
    var b = d.capture(two)
    var left_draws = RNG(718)
    var right_draws = RNG(718)
    var label = "train" if train else "encoder"
    if redraw:
        label = "train-redraw"
    for window in range(8):
        for turn in range(2):
            var stream = turn != window % 2
            var pos = 0

            def consume(
                device: DeviceContext[], window: DeviceWindow
            ) raises {mut pos, mut first, mut second, mut left_draws, mut right_draws, imm}:
                ref data = window.bytes
                if window.offset != pos or not len(data) or len(data) % size:
                    raise Error("expected consecutive whole RGB batches")
                pos += len(data)
                for start in range(0, len(data), size):
                    var rgb = data.create_sub_buffer[.uint8](start, size)
                    if stream:
                        decode(device, rgb, right.x, side)
                        if redraw:
                            right.model.mask.resample_tubes(grid, side // 2, right_draws)
                        b.replay()
                        if train:
                            right.update(second)
                    else:
                        decode(device, rgb, left.x, side)
                        if redraw:
                            left.model.mask.resample_tubes(grid, side // 2, left_draws)
                        a.replay()
                        if train:
                            left.update(first)

            d.synchronize()
            var start = perf_counter_ns()
            if stream:
                source.for_each(ctx, consume)
            else:
                consume(ctx, DeviceWindow(0, resident))
                d.synchronize()
            var elapsed = perf_counter_ns() - start
            assert_equal(pos, len(resident))
            if window:
                print(
                    label, batch, grid.size(), steps, String(source.method()) if stream else "resident",
                    window, Float64(elapsed) / 1000 / Float64(steps), sep=",",
                )
        if window == 0 or window == 7:
            if redraw:
                assert_equal(left_draws.state, right_draws.state)
                assert_equal(left.model.mask.target.values(), right.model.mask.target.values())
            compare(left, right, first, second, train)


def main() raises:
    var args = argv()
    var side = Int(args[2]) if len(args) > 2 else 14
    var batch = Int(args[3]) if len(args) > 3 else 4
    var batches = Int(args[5]) if len(args) > 5 else 1
    var width = Int(args[6]) if len(args) > 6 else 128
    var redraw = len(args) == 8 and args[7] == "--redraw"
    if (
        not (2 <= len(args) <= 7 or redraw)
        or side < 2 or side % 2 or min(batch, batches, width) <= 0 or width % 64
    ):
        raise Error(
            "usage: jepa-stream raw.rgb [even grid side] [batch] [auto|uring|pread|mmap] "
            "[batches per read] [encoder width, multiple of 64] [--redraw]"
        )
    if batch > (1 << 30) // 48 // side // side // batches:
        raise Error("Flywheel windows must fit in 1 GiB")
    var size = batch * side * side * 48
    var method = ReadMethod.parse(args[4]) if len(args) > 4 else ReadMethod.auto
    var source = FileWindows(args[1], method=method, window_bytes=size * batches)
    if source.size() == 0 or source.size() % size:
        raise Error("input must contain whole batches of 4*side by 4*side RGB images")
    var d = Device.gpu(cache_bytes=256 << 20)
    var ctx = d.gpu_context()
    source.attach(ctx)
    var bytes: List[Byte]
    with open(args[1], "r") as f:
        bytes = f.read_bytes()
    assert_equal(len(bytes), source.size())
    var resident = d.upload(bytes)

    def verify(
        device: DeviceContext[], window: DeviceWindow
    ) raises {imm}:
        var offset = window.offset
        ref data = window.bytes
        assert_equal(len(data), min(size * batches, len(bytes) - offset))
        var images = len(data) // size * batch
        var x = F32.full([images, side * side, 48], 0, d)
        decode(device, data, x, side)
        var pixels = [Float32(bytes[offset + i]) / 128 - 1 for i in range(len(data))]
        var nhwc = F32(pixels, [images, side * 4, side * 4, 3], d)
        assert_equal(x.values(), patchify(nhwc, 4).values())

    source.for_each(ctx, verify)
    var kind = String(source.transfer_kind())
    if len(args) > 6:
        kind += String(t",{width}")
    print("verified", batch, side * side, source.size() // size, batches, source.method(), kind, sep=",")
    for train in [False, True]:
        measure(d, source, resident, side, batch, width, train)
    if redraw:
        measure(d, source, resident, side, batch, width, True, redraw=True)
