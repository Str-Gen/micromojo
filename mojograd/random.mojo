"""Seeded host RNG for initialization and shuffling."""

from .device import Device
from .tensor import Tensor


struct RNG(Movable):
    """SplitMix64. Draws on the host, so every device sees the same values."""

    var state: UInt64

    def __init__(out self, seed: Int = 0):
        self.state = UInt64(seed)

    def next(mut self) -> UInt64:
        self.state += 0x9E3779B97F4A7C15
        var z = self.state
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB
        return z ^ (z >> 31)

    def random(mut self) -> Float64:
        """Uniform on [0, 1)."""
        return Float64(self.next() >> 11) * (1.0 / Float64(1 << 53))

    def uniform(
        mut self, var shape: List[Int], low: Float64, high: Float64, device: Device, *, requires_grad: Bool = True
    ) raises -> Tensor[DType.float32]:
        var n = 1
        for d in shape:
            n *= d
        var values = List[Float32](capacity=n)
        for _ in range(n):
            values.append(Float32(low + (high - low) * self.random()))
        return Tensor[DType.float32](values, shape^, device, requires_grad=requires_grad)

    def permutation(mut self, n: Int) -> List[Int]:
        var order = [i for i in range(n)]
        for i in reversed(range(1, n)):
            var j = Int(self.next() % UInt64(i + 1))
            order.swap_elements(i, j)
        return order^
