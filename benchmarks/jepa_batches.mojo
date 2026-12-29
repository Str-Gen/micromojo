"""Exact resident and disk-backed JEPA training over three RGB layouts."""

from std.ffi import external_call
from std.io import RawFileDescriptor
from std.sys import argv
from std.tempfile import TemporaryDirectory
from std.testing import assert_equal, assert_true
from std.time import perf_counter_ns

from flywheel import (
    BatchFeed,
    BatchReader,
    DeviceBatch,
    DeviceWindow,
    FileWindows,
    HostWindow,
    ReadMethod,
    Sample,
)
from max.gpu.host import DeviceBuffer, DeviceContext
from micromojo import AdamW, Device, RNG
from jepa import PatchGrid, patchify
from jepa_pair import Shard
from jepa_stream import compare, decode
from ramp_common import F32


def stamp(times: MutPointer[Int64, MutUntrackedOrigin], index: Int64):
    # SAFETY: one thread, two timestamps per step within the trace allocation.
    times.unsafe_offset(Int(index))[] = Int64(perf_counter_ns())


def mark(ctx: DeviceContext[], times: DeviceBuffer[.int64], index: Int) raises:
    ctx.enqueue_function[stamp](times, Int64(index), grid_dim=1, block_dim=1)


def trace(ctx: DeviceContext[], times: DeviceBuffer[.int64], steps: Int) raises:
    var window = HostWindow[.int64](ctx, 2 * steps)
    var result = window^.download(ctx, times).wait()
    var host = result.span()
    var duration = List[Int](capacity=steps)
    var gaps = List[Int](capacity=steps)
    for i in range(1, steps):
        duration.append(Int(host[2 * i + 1] - host[2 * i - 1]))
        gaps.append(Int(host[2 * i] - host[2 * i - 1]))
    sort(Span(duration))
    sort(Span(gaps))
    print(
        "device_ns",
        "step",
        percentile(duration, 50),
        percentile(duration, 95),
        percentile(duration, 99),
        "between",
        percentile(gaps, 50),
        percentile(gaps, 95),
        percentile(gaps, 99),
    )


def disk_bytes() raises -> Int:
    with open("/proc/self/io", "r") as f:
        var contents = f.read()
        for line in contents.split("\n"):
            if line.startswith("read_bytes: "):
                return Int(line.removeprefix("read_bytes: "))
    raise Error("Missing read_bytes")


def evict(paths: List[String]) raises:
    for path in paths:
        with open(path, "r") as f:
            var fd = RawFileDescriptor(f)._raw()
            # POSIX_FADV_DONTNEED applies only to this private fixture.
            if external_call["fsync", Int32](fd) or external_call[
                "posix_fadvise", Int32
            ](fd, Int(0), Int(0), Int32(4)):
                raise Error("Cannot evict RGB file")


def pixel(i: Int) -> Byte:
    var x = UInt32(i) * 2654435761 + 718
    return Byte((x ^ (x >> 15)) * 2246822519 >> 24)


def image_bytes(side: Int, batch: Int, steps: Int) raises -> Int:
    if (
        side < 2
        or side % 2
        or batch <= 0
        or steps <= 0
        or batch > 65536 // steps
        or side > (1 << 29) // 48 // side // batch // steps
    ):
        raise Error(
            "Use an even grid, positive batches, <=65536 images and <=512 MiB"
            " of RGB"
        )
    return side * side * 48


def open_reader(
    paths: List[String], method: ReadMethod, payload: Int
) raises -> BatchReader:
    # Exercise the out-of-the-box path unless the requested group needs more.
    if payload > 8 << 20:
        return BatchReader(paths.copy(), method=method, batch_bytes=payload)
    if method == .auto:
        return BatchReader(paths.copy())
    return BatchReader(paths.copy(), method=method)


struct RGB(Movable):
    """The same logical images, loose or interleaved into four indexed shards.
    """

    var side: Int
    var batch: Int
    var steps: Int
    var stride: Int
    var data: List[Byte]
    var single: List[String]
    var loose: List[String]
    var indexed: List[String]

    def __init__(
        out self, root: String, side: Int, batch: Int, steps: Int
    ) raises:
        self.side = side
        self.batch = batch
        self.steps = steps
        self.stride = image_bytes(side, batch, steps)
        var n = steps * batch
        self.data = List[Byte](
            length=n * self.stride, fill_with=lambda i: pixel(i)
        )
        self.single = [String(t"{root}/all.rgb")]
        self.loose = []
        self.indexed = []
        with open(self.single[0], "w") as f:
            f.write_all(Span(self.data))
        for i in range(n):
            var path = String(t"{root}/{i}.rgb")
            with open(path, "w") as f:
                f.write_all(
                    Span(self.data)[i * self.stride : (i + 1) * self.stride]
                )
            self.loose.append(path^)
        for file in range(4):
            var path = String(t"{root}/shard{file}.rgb")
            with open(path, "w") as f:
                for i in range(file, n, 4):
                    f.write_all(
                        Span(self.data)[i * self.stride : (i + 1) * self.stride]
                    )
            self.indexed.append(path^)

    def paths(self, layout: String) raises -> ref[self] List[String]:
        match layout:
            case "single":
                return self.single
            case "loose":
                return self.loose
            case "indexed":
                return self.indexed
            case _:
                raise Error("Choose single, loose or indexed")

    def plan(self, layout: String, first: Int, count: Int) -> List[Sample]:
        """Select this replica's contiguous part of each global batch."""
        var requests = List[Sample](capacity=count * self.steps)
        for step in range(self.steps):
            for j in range(first, first + count):
                var i = step * self.batch + j
                if layout == "loose":
                    requests.append(Sample(i))
                else:
                    requests.append(
                        Sample(i % 4, i // 4 * self.stride, self.stride)
                    )
        return requests^

    def verify_patches(self, d: Device, resident: DeviceBuffer[.uint8]) raises:
        # Check the complete logical stream in bounded FP32 chunks.
        var chunk = max(1, (4 << 20) // self.stride)
        var images = len(self.data) // self.stride
        for first in range(0, images, chunk):
            var n = min(chunk, images - first)
            var start = first * self.stride
            var x = F32.full([n, self.side * self.side, 48], 0, d)
            var rgb = resident.create_sub_buffer[.uint8](start, n * self.stride)
            decode(d.gpu_context(), rgb, x, self.side)
            var pixels = [
                Float32(self.data[start + i]) / 128 - 1 for i in range(len(rgb))
            ]
            var nhwc = F32(pixels, [n, self.side * 4, self.side * 4, 3], d)
            assert_equal(x.values(), patchify(nhwc, 4).values())


def verify_feed(
    rgb: RGB,
    mut reader: BatchReader,
    mut feed: BatchFeed,
    requests: List[Sample],
    first: Int,
    count: Int,
    group: Int,
) raises:
    var results = List[Byte](length=len(requests) * rgb.stride, fill=0)
    var seen = 0

    def check(
        ctx: DeviceContext[], batch: DeviceBatch[_]
    ) raises {mut seen, mut results, imm}:
        ref parts = batch.samples
        ref data = batch.bytes
        var start = seen * rgb.stride
        assert_true(len(parts) <= len(requests) - seen)
        assert_equal(len(data), len(parts) * rgb.stride)
        for i in range(len(parts)):
            var part = parts[i]
            assert_equal(part.file, requests[seen].file)
            assert_equal(part.offset, requests[seen].offset)
            assert_equal(part.start, i * rgb.stride)
            assert_equal(part.count, rgb.stride)
            seen += 1
        # Each callback has a disjoint destination until the final drain.
        ctx.enqueue_copy(Span(results)[start : start + len(data)], data)

    feed.for_each(reader, requests, count * group, check)
    assert_equal(seen, count * rgb.steps)
    for step in range(rgb.steps):
        var offset = (step * rgb.batch + first) * rgb.stride
        for i in range(count * rgb.stride):
            if results[step * count * rgb.stride + i] != rgb.data[offset + i]:
                raise Error(t"wrong RGB step {step}, byte {i}")


def percentile(values: List[Int], p: Int) -> Int:
    return values[(len(values) - 1) * p // 100]


def measure(
    d: Device,
    rgb: RGB,
    resident: DeviceBuffer[.uint8],
    layout: String,
    method: ReadMethod,
    width: Int,
    group: Int,
    passes: Int,
    cold: Bool,
    profile: Bool,
) raises:
    var ctx = d.gpu_context()
    var grid = PatchGrid(1, rgb.side, rgb.side)
    var size = rgb.stride * rgb.batch
    var left = Shard(d, grid, 0, rgb.batch, rgb.batch, width)
    var right = Shard(d, grid, 0, rgb.batch, rgb.batch, width)
    var first = AdamW(left.model.parameters(), lr=1e-4)
    var second = AdamW(right.model.parameters(), lr=1e-4)

    def one() raises {imm left}:
        left.compute()

    def two() raises {imm right}:
        right.compute()

    var a = d.capture(one)
    var b = d.capture(two)
    var left_draws = RNG(718)
    var right_draws = RNG(718)
    var requests = List[Sample]()
    if layout != "single":
        requests = rgb.plan(layout, 0, rgb.batch)
    ref paths = rgb.paths(layout)
    if cold:
        evict(paths)
    var setup = perf_counter_ns()
    var source: Optional[FileWindows] = None
    var reader: Optional[BatchReader] = None
    var feed: Optional[BatchFeed] = None

    def open_windows() raises {imm} -> FileWindows:
        var windows = FileWindows(
            paths[0], method=method, window_bytes=size * group
        )
        windows.attach(ctx)
        return windows^

    if layout == "single":
        source = open_windows()
    else:
        var files = open_reader(paths, method, size * group)
        feed = BatchFeed(ctx, files)
        reader = files^
    setup = perf_counter_ns() - setup
    if case .some(ref files) = reader:
        if case .some(ref gpu) = feed:
            verify_feed(rgb, files, gpu, requests, 0, rgb.batch, group)
            print(
                "feed",
                layout,
                "overlap",
                gpu.overlaps(),
                "slot_bytes",
                files.batch_bytes(),
            )
    else:
        var host = List[Byte](length=len(rgb.data), fill=0)
        var received = 0

        def verify(
            ctx: DeviceContext[], window: DeviceWindow
        ) raises {mut host, mut received}:
            var offset = window.offset
            ref data = window.bytes
            assert_equal(offset, received)
            assert_true(len(data) <= len(host) - received)
            ctx.enqueue_copy(Span(host)[offset : offset + len(data)], data)
            received += len(data)

        if case .some(ref windows) = source:
            windows.for_each(ctx, verify)
        assert_equal(received, len(host))
        assert_equal(host, rgb.data)
    print(
        "verified",
        layout,
        method,
        rgb.side,
        rgb.batch,
        width,
        rgb.steps,
        group,
        "setup_ns",
        setup,
    )
    var times = ctx.enqueue_create_buffer[.int64](
        2 * rgb.steps if profile else 1
    )
    for trial in range(passes + 1):
        for turn in range(2):
            var stream = turn != trial % 2
            var pos = 0
            var waits = List[Int](capacity=rgb.steps)
            var steps = List[Int](capacity=rgb.steps)
            var last = 0
            var actual = String("resident")
            var kind = String("device")

            def consume(
                device: DeviceContext[], window: DeviceWindow
            ) raises {
                mut pos,
                mut waits,
                mut steps,
                mut last,
                mut first,
                mut second,
                mut left_draws,
                mut right_draws,
                imm,
            }:
                ref data = window.bytes
                if window.offset != pos or not len(data) or len(data) % size:
                    raise Error("expected consecutive complete batches")
                waits.append(perf_counter_ns() - last)
                pos += len(data)
                for start in range(0, len(data), size):
                    var part = data.create_sub_buffer[.uint8](start, size)
                    if profile:
                        mark(device, times, 2 * len(steps))
                    if stream:
                        decode(device, part, right.x, rgb.side)
                        right.model.mask.resample_tubes(
                            grid, rgb.side // 2, right_draws
                        )
                        b.replay()
                        right.update(second)
                    else:
                        decode(device, part, left.x, rgb.side)
                        left.model.mask.resample_tubes(
                            grid, rgb.side // 2, left_draws
                        )
                        a.replay()
                        left.update(first)
                    if profile:
                        mark(device, times, 2 * len(steps) + 1)
                    var now = perf_counter_ns()
                    steps.append(now - last)
                    last = now

            d.synchronize()
            if stream and cold and trial:
                # A live mapping can keep the file resident. A single
                # staged window can even retain the entire input.
                if layout == "single":
                    if group == rgb.steps or source.value().method() == .mmap:
                        source = None
                elif reader.value().method() == .mmap:
                    reader = open_reader(paths, method, size * group)
                evict(paths)
                if layout == "single" and not source:
                    source = open_windows()
            var before = disk_bytes()
            var cpu = external_call["clock", Int]()
            var t = perf_counter_ns()
            last = t
            if not stream:
                consume(ctx, DeviceWindow(0, resident))
                d.synchronize()
            elif case .some(ref windows) = source:
                windows.for_each(ctx, consume)
                actual = String(windows.method())
                kind = String(windows.transfer_kind())
            elif case .some(ref files) = reader:
                guard case .some(ref gpu) = feed else:
                    raise Error("missing GPU feed")
                var sent = 0

                def send(
                    device: DeviceContext[], batch: DeviceBatch[_]
                ) raises {mut sent, imm consume}:
                    consume(device, DeviceWindow(sent, batch.bytes))
                    sent += len(batch.bytes)

                gpu.for_each(files, requests, rgb.batch * group, send)
                actual = String(files.method())
                kind = String(gpu.transfer_kind())
            var elapsed = perf_counter_ns() - t
            var cpu_us = external_call["clock", Int]() - cpu
            var physical = disk_bytes() - before
            assert_equal(pos, len(resident))
            assert_equal(len(steps), rgb.steps)
            if trial:
                # Keep startup and the final drain distinct from the steady
                # state without adding any clocks inside the training loop.
                var first_wait = waits[0]
                var first_submit = steps[0]
                var drain = elapsed - (last - t)
                sort(Span(waits))
                sort(Span(steps))
                print(
                    layout,
                    method,
                    actual,
                    kind,
                    trial,
                    elapsed,
                    Float64(rgb.batch * rgb.steps) * 1e9 / Float64(elapsed),
                    physical,
                    len(waits),
                    percentile(waits, 50),
                    percentile(waits, 95),
                    percentile(waits, 99),
                    percentile(steps, 50),
                    percentile(steps, 95),
                    percentile(steps, 99),
                    cpu_us,
                    first_wait,
                    first_submit,
                    drain,
                    sep=",",
                )
                if profile:
                    trace(ctx, times, rgb.steps)
        assert_equal(left_draws.state, right_draws.state)
        assert_equal(
            left.model.mask.target.values(), right.model.mask.target.values()
        )
        compare(left, right, first, second, True)
    if case .some(ref files) = reader:
        print("reads", layout, files.stats())
        if case .some(ref reason) = files.fallback_reason():
            print("fallback", reason)
    elif case .some(ref windows) = source:
        print("feed", layout, "overlap", windows.overlaps())
        if case .some(ref reason) = windows.fallback_reason():
            print("fallback", reason)
    print(
        "exact",
        layout,
        method,
        (passes + 1) * rgb.steps,
        "loss",
        left.result[][2].item(),
    )


def main() raises:
    var args = argv()
    var profile = len(args) == 11 and args[10] == "--profile"
    if len(args) != 10 and not profile:
        raise Error(
            "jepa-batches DIR SIDE BATCH WIDTH STEPS GROUP PASSES warm|cold"
            " auto|pread|uring|direct|mmap [--profile]"
        )
    var side = Int(args[2])
    var batch = Int(args[3])
    var width = Int(args[4])
    var steps = Int(args[5])
    var group = Int(args[6])
    var passes = Int(args[7])
    var method = ReadMethod.parse(args[9])
    var cold = args[8] == "cold"
    if (
        (profile and steps < 2)
        or (not cold and args[8] != "warm")
        or width <= 0
        or width % 64
        or group < 1
        or group > steps
        or batch > 4096 // group
        or passes < 1
    ):
        raise Error("invalid training configuration")
    var bytes = image_bytes(side, batch, steps) * batch * group
    if method == .direct:
        var page = max(4096, Int(external_call["getpagesize", Int32]()))
        if bytes % page:
            raise Error(
                t"Single-file direct windows require GROUP * BATCH * SIDE² * 48"
                t" to be a multiple of {page}, got {bytes}"
            )
    var tmp = TemporaryDirectory(dir=String(args[1]))
    try:
        var rgb = RGB(tmp.name, side, batch, steps)
        var d = Device.gpu(cache_bytes=256 << 20)
        var resident = d.upload(rgb.data)
        rgb.verify_patches(d, resident)
        print(d.name(), "RGB bytes", len(resident), args[8])
        print(
            "layout,requested,actual,transfer,trial,elapsed_ns,samples_s,read_bytes,deliveries,wait50,wait95,wait99,submit50,submit95,submit99,cpu_us,first_wait_ns,first_submit_ns,drain_ns"
        )
        for layout in ["single", "loose", "indexed"]:
            measure(
                d,
                rgb,
                resident,
                layout,
                method,
                width,
                group,
                passes,
                cold,
                profile,
            )
    finally:
        tmp.__exit__()
