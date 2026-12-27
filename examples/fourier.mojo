"""Empirical characteristic functions and their input derivatives at fixed frequencies."""

from std.math import cos, sin
from std.sys.info import is_nvidia_gpu
from layout import Coord
from max.gpu.host import DeviceAttribute, DeviceContext
from max.gpu.primitives import warp
from micromojo import Tensor, gpu_target_available

comptime F = Tensor[.float32]


@inline(.always)
def _phase(x: Float32) -> Tuple[Float32, Float32]:
    # Small systematic errors in the native GPU trig instructions
    # survive averaging. On [-1, 1] the first omitted cosine and sine
    # terms are bounded by 1/12! and 1/13!. Share x² and use the same
    # phases for the moments and the VJP.
    comptime if is_nvidia_gpu():
        if abs(x) <= 1:
            var z = x * x
            var c = Float32(1 / 40320) - z * Float32(1 / 3628800)
            var s = Float32(1 / 362880) - z * Float32(1 / 39916800)
            c = Float32(1 / 24) + z * (Float32(-1 / 720) + z * c)
            s = Float32(1 / 120) + z * (Float32(-1 / 5040) + z * s)
            return (1 + z * (-0.5 + z * c), x + x * z * (Float32(-1 / 6) + z * s))
    return (cos(x), sin(x))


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
                var ca, sa = _phase(angle)
                acc += freq * (b * ca - a * sa)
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

    # Split long sample axes until there are two 256-thread blocks per SM.
    # Keep adjacent channels together, even on a narrow grid. A single
    # channel per warp can turn every load into a separate transaction.
    var columns, chunks = 1, 1
    comptime if gpu_target_available():
        if data.device().is_gpu:
            columns = DeviceContext[].default_device_info.warp_size
            var gpu = data.device().gpu_context().device()
            var target = 512 * gpu.get_attribute(DeviceAttribute.MULTIPROCESSOR_COUNT)
            while columns > 2 and n >= chunks * 128 and half * chunks < target:
                columns //= 2
                chunks *= 2
    var span = (n + chunks - 1) // chunks

    def apply[lanes: Int](row: Int, lane: Int) {var}:
        var worker = row * columns + (lane & (columns - 1))
        var start = lane // columns * span
        var a, b = Float32(0), Float32(0)
        var group, channel = divmod(worker, width)
        var batch, k = divmod(group, count)
        if worker < half:
            var freq = t[unsafe_offset=k]
            for i in range(start, min(start + span, n)):
                var angle = x[unsafe_offset=(batch * n + i) * width + channel] * freq
                var ca, sa = _phase(angle)
                a += ca
                b += sa
        # All lanes participate. Sum adjacent sample ranges first, so
        # the two halves of an aligned batch only meet in the last add.
        comptime if lanes > 1:
            var stride = columns
            while stride < lanes:
                a += warp.shuffle_xor(a, UInt32(stride))
                b += warp.shuffle_xor(b, UInt32(stride))
                stride *= 2
        if lane < columns and worker < half:
            var index = (batch * width + channel) * count + k
            out[unsafe_offset=index] = a * scale
            out[unsafe_offset=index + half] = b * scale

    data.device().rows((half + columns - 1) // columns, n * 8, apply)
    return y.with_vjp([data.copy(), frequencies.copy()], _backward)
