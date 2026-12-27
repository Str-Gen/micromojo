"""Fixed-buffer replay with changing input data, weights, moments and gradients."""

from micromojo import gpu_target_available
from std.testing import assert_equal, assert_raises
from micromojo import AdamW, Device, RNG, Tensor, cross_entropy
from micromojo.nn import gelu

comptime F = Tensor[.float32]


def increment(x: MutPointer[Float32, MutUntrackedOrigin]):
    x[] += 1


def check[dt: DType](device: Device) raises:
    var rng = RNG(80)
    var x = rng.uniform([67, 769], -1, 1, device, requires_grad=False)
    var w = rng.uniform([769, 19], -0.03, 0.03, device)
    var eager = F(w.values(), w.shape(), device, requires_grad=True)
    var a = AdamW([w.copy()])
    var b = AdamW([eager.copy()])
    var labels = Tensor[.int32]([Int32(i % 19) for i in range(67)], [67], device)
    var output = F.full([67, 19], 0, device)

    def forward(weight: F) raises {imm} -> F:
        var z = gelu(x.matmul[dt](weight))
        return z + z.square()

    def train() raises {imm}:
        var y = forward(w)
        output.assign(y)
        cross_entropy(y, labels).backward()

    var graph = device.capture(train)
    for _ in range(3):
        x.assign(x * 0.75 + 0.05)
        # Reuse the eager cache between replays to expose borrowed scratch.
        var pressure = [F.full(output.shape(), Float64(j), device) for j in range(16)]
        graph.replay()
        b.zero_grad()
        var y = forward(eager)
        cross_entropy(y, labels).backward()
        assert_equal(y.values(), output.values())
        assert_equal(w.grad().values(), eager.grad().values())
        a.step()
        b.step()
        assert_equal(w.values(), eager.values())
        assert_equal(a.m[0].values(), b.m[0].values())
        assert_equal(a.v[0].values(), b.v[0].values())
        for j in range(len(pressure)):
            assert_equal(pressure[j].max().item(), Float32(j))
    print("recording PASS", device.name(), dt)


def main() raises:
    def empty() raises {imm}:
        pass

    with assert_raises():
        _ = Device().capture(empty)
    comptime if gpu_target_available():
        var d = Device.gpu(cache_bytes=16 << 20)
        if d.gpu_context().api() != "cuda" and d.gpu_context().api() != "hip":
            with assert_raises():
                _ = d.capture(empty)
            return

        def fail() raises {imm}:
            raise Error("intentional build failure")

        with assert_raises():
            _ = d.capture(fail)

        def host_read() raises {imm}:
            _ = F.full([1], 0, d).item()

        with assert_raises():
            _ = d.capture(host_read)
        # A saved context still refers to the original stream. Look up
        # the active context in the closure and overwrite any earlier result.
        var cell = F.full([], 0, d)

        def custom() raises {imm}:
            d.gpu_context().enqueue_function[increment](cell.node[].buf[], grid_dim=1, block_dim=1)

        var record = d.capture(custom)
        cell.assign(F.full([], 17, d))
        record.replay()
        record.replay()
        assert_equal(cell.item(), Float32(19))
        # Also exercise natural destruction of the graph and device cache.
        check[.float32](d)
        check[.bfloat16](d)
