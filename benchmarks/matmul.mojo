"""Compare synchronized FP32 matmul latency with MAX on NVIDIA GPUs."""

from std.sys import argv, has_accelerator
from std.time import perf_counter_ns
from layout import TileTensor, row_major
from linalg.matmul import matmul as max_matmul

from mojograd import GPU, Tensor


def _ones(rows: Int, cols: Int) -> List[Float32]:
    return List[Float32](length=rows * cols, fill=1)


def _check(value: Float32, k: Int) raises:
    if value != Float32(k):
        raise Error(t"matmul produced {value} where {k} was expected")


def _mojograd[
    m: Int, k: Int, n: Int
](iterations: Int, device: Optional[GPU]) raises:
    var left = _ones(m, k)
    var right = _ones(k, n)
    var a: Tensor
    var b: Tensor
    if case .Some(gpu) = device:
        a = Tensor.on_gpu(gpu, left, [m, k])
        b = Tensor.on_gpu(gpu, right, [k, n])
    else:
        a = Tensor(left^, [m, k])
        b = Tensor(right^, [k, n])
    for value in (a @ b).values():
        _check(value, k)
    var start = perf_counter_ns()
    for _ in range(iterations):
        var c = a @ b
        if case .Some(gpu) = device:
            gpu._ctx[].synchronize()
        _ = c^
    var elapsed = perf_counter_ns() - start
    print(t"mojograd ns_per_call={Float64(elapsed) / Float64(iterations)}")


def _max[m: Int, k: Int, n: Int](iterations: Int, device: GPU) raises:
    ref ctx = device._ctx[]
    var a = ctx.enqueue_create_buffer[.float32](m * k)
    var b = ctx.enqueue_create_buffer[.float32](k * n)
    a.enqueue_fill(1)
    b.enqueue_fill(1)
    var a_tile = TileTensor(a, row_major[m, k]())
    var b_tile = TileTensor(b, row_major[k, n]())
    var elapsed = 0
    for i in range(iterations + 1):
        var start = perf_counter_ns()
        var c = ctx.enqueue_create_buffer[.float32](m * n)
        max_matmul[target="gpu"](
            TileTensor(c, row_major[m, n]()),
            a_tile.as_imm(),
            b_tile.as_imm(),
            ctx,
        )
        ctx.synchronize()
        if i == 0:
            with c.map_to_host() as mapped:
                for j in range(m * n):
                    _check(mapped[j], k)
        _ = c^
        if i > 0:
            elapsed += perf_counter_ns() - start
    print(
        t"max tf32_allowed=true"
        t" ns_per_call={Float64(elapsed) / Float64(iterations)}"
    )


def _run[m: Int, k: Int, n: Int](backend: String, iterations: Int) raises:
    print(t"shape={m},{k},{n} iterations={iterations} dtype=float32")
    if backend == "cpu":
        _mojograd[m, k, n](iterations, None)
        return
    comptime if has_accelerator():
        var device = GPU()
        if backend == "gpu":
            _mojograd[m, k, n](iterations, device^)
        else:
            _max[m, k, n](iterations, device)


def main() raises:
    var args = argv()
    if len(args) != 4:
        raise Error(
            "usage: matmul_bench {cpu|gpu|max-gpu} {odd|square} iterations"
        )
    var backend = String(args[1])
    if backend not in ("cpu", "gpu", "max-gpu"):
        raise Error("invalid matmul benchmark backend")
    comptime if not has_accelerator():
        if backend != "cpu":
            raise Error("Mojo could not detect a GPU")
    var iterations = Int(String(args[3]))
    if iterations <= 0 or iterations == Int.MAX:
        raise Error("invalid matmul benchmark iteration count")
    match args[2]:
        case "odd":
            _run[257, 193, 129](backend, iterations)
        case "square":
            _run[512, 512, 512](backend, iterations)
        case _:
            raise Error("invalid matmul benchmark shape")
