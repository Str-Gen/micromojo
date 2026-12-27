"""Time one-row biased projections. Check every column after changing the input."""

from std.memory import ArcPointer
from std.testing import assert_equal
from std.time import perf_counter_ns

from micromojo import Device, Tensor

comptime F = Tensor[.float32]


def measure[compute: DType, tb: Bool](d: Device, n: Int, k: Int) raises:
    # All products and partial sums are exact in FP32, and all inputs
    # already fit BF16. Check the two storage orders independently.
    var w = F([Float32((j * 7) % 23 - 11) / 32 for j in range(k * n)], [n if tb else k, k if tb else n], d)
    var b = F([Float32(j % 7 - 3) / 128 for j in range(n)], [n], d)
    var x = F([Float32((i * 3) % 11 - 5) / 32 for i in range(k)], [1, k], d)
    var y = ArcPointer(List[F]())

    def work() raises {imm}:
        y[].append(x.matmul[compute](w, transpose_b=tb, bias=b.copy()))

    var graph = d.capture(work)
    x.assign(x * -1)
    graph.replay()
    var values = y[][0].values()
    for j in range(n):
        var check = Float32(j % 7 - 3) / 128
        for i in range(k):
            var a = Float32(5 - (i * 3) % 11) / 32
            var at = j * k + i if tb else i * n + j
            check += a * (Float32((at * 7) % 23 - 11) / 32)
        assert_equal(values[j], check)

    var reps = 256 if k * n <= (1 << 20) else 32
    var precision = "fp32" if compute == DType.float32 else "bf16"
    for window in range(8):
        d.synchronize()
        var start = perf_counter_ns()
        for _ in range(reps):
            graph.replay()
        d.synchronize()
        var elapsed = perf_counter_ns() - start
        if window:
            print(n, k, precision, "NT" if tb else "NN", window, Float64(elapsed) / 1000 / Float64(reps), sep=",")


def main() raises:
    var d = Device.gpu(cache_bytes=128 << 20)
    for n, k in [
        (10, 16), (64, 128), (513, 255), (257, 513), (512, 256),
        (256, 512), (1024, 1024), (3072, 1024), (4096, 4096),
    ]:
        measure[.float32, True](d, n, k)
        measure[.bfloat16, True](d, n, k)
        measure[.bfloat16, False](d, n, k)
