"""SplitMix64 for host draws and indexed device sampling."""

from std.math import cos, iota, log, sin, sqrt, tau
from layout import Coord
from .device import Device
from .tensor import Tensor


struct RNG(Movable):
    """Indexed and sequential draws from the same SplitMix64 sequence."""

    comptime STEP = UInt64(0x9E3779B97F4A7C15)

    var state: UInt64

    def __init__(out self, seed: Int = 0):
        self.state = UInt64(seed)

    @staticmethod
    def at[w: Int = 1](seed: UInt64, index: Int) -> SIMD[DType.uint64, w]:
        """Consecutive draws independent of lane width and launch order."""
        var z = iota[DType.uint64, w](UInt64(index) + 1) * Self.STEP + seed
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB
        return z ^ (z >> 31)

    def next(mut self) -> UInt64:
        var value = Self.at(self.state, 0)
        self.state += Self.STEP
        return value

    def random(mut self) -> Float64:
        """Uniform on [0, 1)."""
        return Float64(self.next() >> 11) * (1.0 / Float64(1 << 53))

    def uniform(
        mut self, var shape: List[Int], low: Float64, high: Float64, device: Device, *, requires_grad: Bool = True
    ) raises -> Tensor[DType.float32]:
        return self._draw[False](shape^, device, requires_grad, low, high - low)

    def normal(
        mut self, var shape: List[Int], device: Device, *, requires_grad: Bool = True
    ) raises -> Tensor[DType.float32]:
        """Standard normal draws. The last unused Box-Muller value is discarded at odd sizes."""
        return self._draw[True](shape^, device, requires_grad, 0, 1)

    def _draw[normal: Bool](
        mut self, var shape: List[Int], device: Device, track: Bool, low: Float64, span: Float64,
    ) raises -> Tensor[DType.float32]:
        # Preserve the 53-bit uniform stream, including on devices without FP64.
        var target = device.copy() if device.supports[.float64]() else Device()
        var result = Tensor[.float32].unsafe_empty(target, shape^)
        var n, p, seed = result.numel(), result.unsafe_ptr(), self.state
        comptime scale = 1.0 / Float64(1 << 53)
        comptime if normal:
            def sample[w: Int, al: Int = 1](c: Coord) {var}:
                comptime for j in range(w):
                    var i = 2 * (Int(c[0]) + j)
                    var u = (RNG.at[2](seed, i) >> 11).cast[DType.float64]() * scale
                    var radius = sqrt(-2 * log(1 - max(scale, u[0])))
                    var angle = Float32(tau * u[1])
                    p[unsafe_offset=i] = Float32(radius) * cos(angle)
                    if i + 1 < n:
                        p[unsafe_offset=i + 1] = Float32(radius) * sin(angle)

            target.launch[.float64]((n + 1) // 2, sample, cost=16)
            self.state += UInt64(n + n % 2) * Self.STEP
        else:
            def fill[w: Int, al: Int = 1](c: Coord) {var}:
                var i = Int(c[0])
                var u = (RNG.at[w](seed, i) >> 11).cast[DType.float64]() * scale
                p.unsafe_offset(i).unsafe_store((u * span + low).cast[DType.float32]())

            # Keep short CPU fills on one worker. Waking a second worker
            # can cost more than generating the entire tensor.
            target.launch[.float64, gpu_width=2](n, fill, cost=0 if n < 65536 else 1)
            self.state += UInt64(n) * Self.STEP
        result.node[].tracked = track
        return result.to(device)

    def permutation(mut self, n: Int) -> List[Int]:
        var order = [i for i in range(n)]
        for i in reversed(range(1, n)):
            var j = Int(self.next() % UInt64(i + 1))
            order.swap_elements(i, j)
        return order^
