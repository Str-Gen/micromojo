"""Check the Apple target's RNG dtype validation without opening a GPU."""

from std.sys.info import CompilationTarget
from std.testing import assert_equal, assert_raises

from mojograd import RNG


def main() raises:
    comptime assert (
        CompilationTarget.default_accelerator().is_apple_gpu()
    ), "build for an Apple accelerator to test its dtype restrictions"
    var rng = RNG(1337)
    var initial = rng.snapshot()._words()
    with assert_raises(contains="Metal does not support float64"):
        _ = rng._uniform_values[.float64](3, True)
    assert_equal(rng.snapshot()._words(), initial)

    # Keep testing CPU FP64 within the same build, and reject zero-size Metal draws.
    var cpu = rng.rand[.float64]([3])
    assert_equal(cpu.is_gpu(), False)
    assert_equal(len(cpu.values()), 3)
    var after_cpu = rng.snapshot()._words()
    with assert_raises(contains="Metal does not support float64"):
        _ = rng._normal_values[.float64](0, True)
    with assert_raises(contains="Metal does not support float64"):
        _ = rng._normal_values[.float64](3, True)
    assert_equal(rng.snapshot()._words(), after_cpu)
    print("PASS Apple target FP64 RNG validation and unchanged counters")
