"""Check indexed device draws against scalar SplitMix64 and Box-Muller."""

from std.math import cos, log, sin, sqrt, tau
from std.memory import bitcast
from std.testing import assert_equal, assert_raises, assert_true
from micromojo import Device, RNG, gpu_target_available


def check(d: Device) raises:
    var actual = RNG(197)
    var host = RNG(197)
    with assert_raises():
        _ = actual.uniform([-1], -1, 1, d)
    with assert_raises():
        _ = actual.normal([1, -1], d)
    for n in [0, 1, 3, 5, 16, 33, 513, 8195, 129031]:
        for low, high in [(Float64(-1), Float64(1)), (-0.02, 0.02), (-3.765, 5.231), (0.25, 0.25)]:
            var x = actual.uniform([1, n], low, high, d)
            assert_equal(x.shape(), [1, n])
            assert_true(x.requires_grad() and x.device() == d)
            for value in x.values():
                var expected = Float32(low + (high - low) * host.random())
                assert_equal(bitcast[.uint32](value), bitcast[.uint32](expected))
            assert_equal(actual.state, host.state)

        var y = actual.normal([n], d, requires_grad=False)
        assert_equal(y.shape(), [n])
        assert_true(not y.requires_grad() and y.device() == d)
        var values = y.values()
        for i in range(0, n, 2):
            var radius = sqrt(-2 * log(1 - host.random()))
            var angle = tau * host.random()
            assert_true(abs(Float64(values[i]) - radius * cos(angle)) < 3e-6)
            if i + 1 < n:
                assert_true(abs(Float64(values[i + 1]) - radius * sin(angle)) < 3e-6)
        assert_equal(actual.state, host.state)
    assert_equal(actual.next(), host.next())
    print("Random draws PASS", d.name())


def main() raises:
    check(Device())
    comptime if gpu_target_available():
        check(Device.gpu())
