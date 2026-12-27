"""Empirical characteristic functions and their input derivatives at fixed frequencies."""

from std.math import cos, sin
from layout import Coord
from micromojo import Tensor

comptime F = Tensor[.float32]


def _backward(y: F, dy: F, inputs: List[F]) raises -> List[Optional[F]]:
    ref data = inputs[0]
    var dx = F.unsafe_empty(data.device(), data.shape())
    var x, g = data.unsafe_ptr(), dx.unsafe_ptr()
    var t, seed = inputs[1].unsafe_ptr(), dy.unsafe_ptr()
    var n, width = data.shape()[1], data.shape()[2]
    var count, half = inputs[1].numel(), y.numel() // 2
    var scale = Float32(1 / Float64(n))

    def apply[w: Int, al: Int = 1](c: Coord) {var}:
        # A sample receives contributions from every frequency in its
        # channel. Recompute phases from the saved input and fixed grid.
        comptime for j in range(w):
            var i = Int(c[0]) + j
            var start = (i // (width * n) * width + i % width) * count
            var value = x[unsafe_offset=i]
            var acc = Float32(0)
            for k in range(count):
                var freq = t[unsafe_offset=k]
                var angle = value * freq
                var a = seed[unsafe_offset=start + k]
                var b = seed[unsafe_offset=start + k + half]
                acc += freq * (b * cos(angle) - a * sin(angle))
            g[unsafe_offset=i] = acc * scale

    data.device().launch(data.numel(), apply, cost=count * 8)
    return [dx^, None]


def fourier_mean(data: F, frequencies: F) raises -> F:
    """Mean cosine and sine of data times each fixed frequency.

    Map [batch, samples, channels] to [2, batch, channels, frequencies].
    Differentiate with respect to the samples only.
    """
    var shape = data.shape()
    if (len(shape) != 3 or not data.numel() or frequencies.ndim() != 1
        or not frequencies.numel() or frequencies.requires_grad() or frequencies.device() != data.device()):
        raise Error("need nonempty data and a fixed frequency vector on the same stream")
    var batches, n, width = shape[0], shape[1], shape[2]
    var count = frequencies.numel()
    var y = F.unsafe_empty(data.device(), [2, batches, width, count])
    var x, t, out = data.unsafe_ptr(), frequencies.unsafe_ptr(), y.unsafe_ptr()
    var half = y.numel() // 2
    var scale = Float32(1 / Float64(n))

    def apply[w: Int, al: Int = 1](c: Coord) {var}:
        # Neighboring workers read consecutive channels at each sample.
        # Each worker owns one real and one imaginary output.
        comptime for j in range(w):
            var worker = Int(c[0]) + j
            var group, channel = divmod(worker, width)
            var batch, k = divmod(group, count)
            var freq = t[unsafe_offset=k]
            var a, b = Float32(0), Float32(0)
            for i in range(n):
                var angle = x[unsafe_offset=(batch * n + i) * width + channel] * freq
                a += cos(angle)
                b += sin(angle)
            var index = (batch * width + channel) * count + k
            out[unsafe_offset=index] = a * scale
            out[unsafe_offset=index + half] = b * scale

    data.device().launch(half, apply, cost=n * 8)
    return y.with_vjp([data.copy(), frequencies.copy()], _backward)
