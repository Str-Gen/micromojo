"""Feed disjoint RGB images to two JEPA replicas sharing a single reader."""

from std.sys import argv
from std.tempfile import TemporaryDirectory
from std.testing import assert_equal
from std.time import perf_counter_ns

from flywheel import BatchFeed, ReadMethod, Sample, SampleInfo
from max.gpu.host import DeviceBuffer, DeviceContext
from micromojo import AdamW, Device
from gradient_pair import GradientPair
from jepa import PatchGrid
from jepa_batches import (
    RGB,
    disk_bytes,
    evict,
    mark,
    open_reader,
    percentile,
    trace,
    verify_feed,
)
from jepa_pair import Shard
from jepa_stream import compare, decode


def measure(
    a: Device,
    b: Device,
    rgb: RGB,
    layout: String,
    width: Int,
    passes: Int,
    method: ReadMethod,
    cold: Bool,
    same: Bool,
    profile: Bool,
    group: Int,
) raises:
    var ca = a.gpu_context()
    var cb = b.gpu_context()
    var n = rgb.batch // 2
    var m = rgb.batch - n
    var grid = PatchGrid(1, rgb.side, rgb.side)
    var left = Shard(a, grid, 0, n, rgb.batch, width)
    var right = Shard(b, grid, n, rgb.batch, rgb.batch, width)
    var ref_a = Shard(a, grid, 0, n, rgb.batch, width)
    var ref_b = Shard(b, grid, n, rgb.batch, rgb.batch, width)
    var first = AdamW(left.model.parameters(), lr=1e-4)
    var second = AdamW(right.model.parameters(), lr=1e-4)
    var base_a = AdamW(ref_a.model.parameters(), lr=1e-4)
    var base_b = AdamW(ref_b.model.parameters(), lr=1e-4)
    var link = "staged" if same else "auto"
    var pair = GradientPair(first.params, second.params, method=link)
    var control = GradientPair(base_a.params, base_b.params, method=link)
    assert_equal(pair.uses_peer(), control.uses_peer())

    def one() raises {imm left}:
        left.compute()

    def two() raises {imm right}:
        right.compute()

    def three() raises {imm ref_a}:
        ref_a.compute()

    def four() raises {imm ref_b}:
        ref_b.compute()

    var run_a = a.capture(one)
    var run_b = b.capture(two)
    var check_a = a.capture(three)
    var check_b = b.capture(four)
    var data_a = a.upload(rgb.data)
    var data_b = b.upload(rgb.data)
    rgb.verify_patches(a, data_a)
    rgb.verify_patches(b, data_b)
    ref paths = rgb.paths(layout)
    if cold:
        evict(paths)
    var reader = open_reader(paths, method, group * m * rgb.stride)
    # Two alternating slots per device. The idle pair can prepare new
    # input during backward without touching the live callbacks' storage.
    var feed_a = BatchFeed(ca, reader, slots=1)
    var feed_b = BatchFeed(cb, reader, slots=1)
    var next_a = BatchFeed(ca, reader, slots=1)
    var next_b = BatchFeed(cb, reader, slots=1)
    var req_a = rgb.plan(layout, 0, n)
    var req_b = rgb.plan(layout, n, m)
    # Check every byte against its global sample position on each device.
    verify_feed(rgb, reader, feed_a, req_a, 0, n, group)
    verify_feed(rgb, reader, feed_b, req_b, n, m, group)
    print(
        "verified pair",
        layout,
        rgb.steps,
        n,
        m,
        "group",
        group,
        "peer",
        pair.uses_peer(),
        "transfer",
        feed_a.transfer_kind(),
        feed_b.transfer_kind(),
        "overlap",
        feed_a.overlaps(),
        feed_b.overlaps(),
    )
    var stamps_a = ca.enqueue_create_buffer[.int64](
        2 * rgb.steps if profile else 1
    )
    var stamps_b = cb.enqueue_create_buffer[.int64](
        2 * rgb.steps if profile else 1
    )

    for trial in range(passes + 1):
        for turn in range(2):
            var stream = turn != trial % 2
            var times = List[Int](capacity=rgb.steps)
            var waits_a = List[Int](capacity=rgb.steps)
            var waits_b = List[Int](capacity=rgb.steps)
            var last = 0

            def prepare(
                mut feed: BatchFeed,
                requests: List[Sample],
                begin: Int,
                count: Int,
                mut waits: List[Int],
            ) raises {mut reader, imm}:
                var end = min(begin + group, rgb.steps)
                var t = perf_counter_ns()
                var ahead = min(end + group, rgb.steps)
                feed.prepare(
                    reader,
                    Span(requests)[begin * count : end * count],
                    following=Span(requests)[end * count : ahead * count],
                )
                waits.append(perf_counter_ns() - t)

            def update(
                x: DeviceBuffer[.uint8], y: DeviceBuffer[.uint8]
            ) raises {
                mut next_a,
                mut next_b,
                mut waits_a,
                mut waits_b,
                mut times,
                mut last,
                mut pair,
                mut control,
                mut first,
                mut second,
                mut base_a,
                mut base_b,
                imm,
            }:
                var step = len(times)
                if profile:
                    mark(ca, stamps_a, 2 * step)
                if stream:
                    decode(ca, x, left.x, rgb.side)
                    run_a.replay()
                    if profile:
                        mark(cb, stamps_b, 2 * step)
                    decode(cb, y, right.x, rgb.side)
                    run_b.replay()
                    # These graphs are asynchronous. Prepare before the
                    # gradient exchange waits for both graphs.
                    var position = step % group
                    var following = step - position + group
                    if following < rgb.steps:
                        if position == 0:
                            prepare(next_a, req_a, following, n, waits_a)
                        if position == min(group - 1, 1):
                            prepare(next_b, req_b, following, m, waits_b)
                    pair.average(n, m)
                    left.update(first)
                    right.update(second)
                else:
                    decode(ca, x, ref_a.x, rgb.side)
                    check_a.replay()
                    if profile:
                        mark(cb, stamps_b, 2 * step)
                    decode(cb, y, ref_b.x, rgb.side)
                    check_b.replay()
                    control.average(n, m)
                    ref_a.update(base_a)
                    ref_b.update(base_b)
                if profile:
                    mark(ca, stamps_a, 2 * step + 1)
                    mark(cb, stamps_b, 2 * step + 1)
                var now = perf_counter_ns()
                times.append(now - last)
                last = now

            a.synchronize()
            b.synchronize()
            if stream and cold and trial:
                if reader.method() == .mmap:
                    # Release the last shard mapping before eviction.
                    reader = open_reader(paths, method, group * m * rgb.stride)
                evict(paths)
            var before = disk_bytes()
            var start = perf_counter_ns()
            last = start
            if stream:
                prepare(feed_a, req_a, 0, n, waits_a)
                prepare(feed_b, req_b, 0, m, waits_b)
                for begin in range(0, rgb.steps, group):
                    var end = min(begin + group, rgb.steps)

                    def receive_a(
                        ctx: DeviceContext[],
                        parts: List[SampleInfo],
                        data_a: DeviceBuffer[.uint8],
                    ) raises {mut feed_b, imm}:
                        assert_equal(len(parts), (end - begin) * n)
                        assert_equal(ctx == ca, True)

                        def receive_b(
                            other: DeviceContext[],
                            samples: List[SampleInfo],
                            data_b: DeviceBuffer[.uint8],
                        ) raises {imm}:
                            assert_equal(len(samples), (end - begin) * m)
                            assert_equal(other == cb, True)
                            # Both buffers are live throughout this callback.
                            # Only the I/O is grouped, never an optimizer step.
                            for i in range(end - begin):
                                var x = data_a.create_sub_buffer[.uint8](
                                    i * n * rgb.stride, n * rgb.stride
                                )
                                var y = data_b.create_sub_buffer[.uint8](
                                    i * m * rgb.stride, m * rgb.stride
                                )
                                update(x, y)

                        feed_b.consume(receive_b)

                    feed_a.consume(receive_a)
                    swap(feed_a, next_a)
                    swap(feed_b, next_b)
                next_a.synchronize()
                next_b.synchronize()
                feed_a.synchronize()
                feed_b.synchronize()
                assert_equal(len(waits_a), (rgb.steps + group - 1) // group)
                assert_equal(len(waits_b), len(waits_a))
            else:
                for step in range(rgb.steps):
                    var offset = step * rgb.batch * rgb.stride
                    var x = data_a.create_sub_buffer[.uint8](
                        offset, n * rgb.stride
                    )
                    var y = data_b.create_sub_buffer[.uint8](
                        offset + n * rgb.stride, m * rgb.stride
                    )
                    update(x, y)
                a.synchronize()
                b.synchronize()
            assert_equal(len(times), rgb.steps)
            var elapsed = perf_counter_ns() - start
            var physical = disk_bytes() - before
            if trial:
                var first_a = waits_a[0] if stream else 0
                var first_b = waits_b[0] if stream else 0
                var first_step = times[0]
                var drain = elapsed - (last - start)
                sort(Span(times))
                sort(Span(waits_a))
                sort(Span(waits_b))
                print(
                    layout,
                    String(reader.method()) if stream else "resident",
                    trial,
                    elapsed,
                    Float64(rgb.steps * rgb.batch) * 1e9 / Float64(elapsed),
                    physical,
                    percentile(times, 50),
                    percentile(times, 95),
                    percentile(times, 99),
                    percentile(waits_a, 50) if stream else 0,
                    percentile(waits_a, 95) if stream else 0,
                    percentile(waits_a, 99) if stream else 0,
                    percentile(waits_b, 50) if stream else 0,
                    percentile(waits_b, 95) if stream else 0,
                    percentile(waits_b, 99) if stream else 0,
                    first_a,
                    first_b,
                    first_step,
                    drain,
                    sep=",",
                )
                if profile:
                    # Each device has its own clock. Keep each delta local.
                    trace(ca, stamps_a, rgb.steps)
                    trace(cb, stamps_b, rgb.steps)
        assert_equal(
            ref_a.model.mask.target.values(), left.model.mask.target.values()
        )
        assert_equal(
            ref_b.model.mask.target.values(), right.model.mask.target.values()
        )
        compare(ref_a, left, base_a, first, True)
        compare(ref_b, right, base_b, second, True)
        for i in range(len(first.params)):
            assert_equal(first.params[i].values(), second.params[i].values())
    if case .some(ref reason) = reader.fallback_reason():
        print("fallback", reason)
    var loss = (
        left.result[][2].item() * Float32(n)
        + right.result[][2].item() * Float32(m)
    ) / Float32(rgb.batch)
    print(
        "exact pair",
        layout,
        (passes + 1) * rgb.steps,
        "updates per replica",
        "loss",
        loss,
    )


def main() raises:
    var args = argv()
    if len(args) < 9 or len(args) > 12:
        raise Error(
            "jepa-batch-pair DIR SIDE GLOBAL_BATCH WIDTH STEPS PASSES warm|cold"
            " METHOD [--group=N] [--same-device] [--profile]"
        )
    var same = False
    var profile = False
    var group = 0
    for option in args[9:]:
        if option == "--same-device" and not same:
            same = True
        elif option.startswith("--group=") and not group:
            group = Int(option.removeprefix("--group="))
            if group <= 0:
                raise Error("group must be positive")
        elif option == "--profile" and not profile:
            profile = True
        else:
            raise Error(t"invalid option {option}")
    var side = Int(args[2])
    var batch = Int(args[3])
    var width = Int(args[4])
    var steps = Int(args[5])
    var passes = Int(args[6])
    var cold = args[7] == "cold"
    var method = ReadMethod.parse(args[8])
    if (
        (profile and steps < 2)
        or (not cold and args[7] != "warm")
        or batch < 2
        or batch > 8192
        or width <= 0
        or width % 64
        or passes < 1
    ):
        raise Error("invalid pair configuration")
    var tmp = TemporaryDirectory(dir=String(args[1]))
    try:
        var rgb = RGB(tmp.name, side, batch, steps)
        var larger = batch - batch // 2
        if not group:
            # Each preparation has only one backward pass to hide behind.
            # Keep the lookahead short even if many images fit in a slot.
            group = min(
                steps,
                max(1, min(8 // larger, (8 << 20) // larger // rgb.stride)),
            )
        if group > steps or group > 4096 // larger:
            raise Error("group exceeds step count or sample budget")
        var a = Device.gpu(0, cache_bytes=256 << 20)
        var b = Device.gpu(0 if same else 1, cache_bytes=256 << 20)
        print(
            a.name(), b.name(), "same device", same, "RGB bytes", len(rgb.data)
        )
        print(
            "layout,method,trial,elapsed_ns,samples_s,read_bytes,step50,step95,step99,a50,a95,a99,b50,b95,b99,a_first_ns,b_first_ns,first_step_ns,drain_ns"
        )
        for layout in ["loose", "indexed"]:
            measure(
                a,
                b,
                rgb,
                layout,
                width,
                passes,
                method,
                cold,
                same,
                profile,
                group,
            )
    finally:
        tmp.__exit__()
