"""Check CPU and accelerator consumers using a compiled package."""

from micromojo import __version__, Device, Tensor, gpu_target_available
from std.testing import assert_equal, assert_raises, assert_true


def check(device: Device) raises:
    var x = Tensor[.float32]([1, 2, 3], [3], device, requires_grad=True)
    var loss = x.square().sum()
    assert_equal(loss.item(), 14)
    assert_true(x.is_leaf() and x.requires_grad())
    assert_true(not loss.is_leaf())
    assert_true(loss.detach().is_leaf())
    loss.backward()
    var expected: List[Float32] = [2, 4, 6]
    assert_equal(x.grad().values(), expected)

    var y = Tensor[.float32]([1, 2, 3, 4, 5, 6], [2, 3], device, requires_grad=True)
    var gram = y.matmul(y, transpose_b=True)
    expected = [14, 32, 32, 77]
    assert_equal(gram.values(), expected)
    gram.sum().backward()
    expected = [10, 14, 18, 10, 14, 18]
    assert_equal(y.grad().values(), expected)
    print("Package consumer passed on", device.name())


def main() raises:
    assert_equal(__version__, "0.1.0")
    check(Device())
    comptime if gpu_target_available():
        with assert_raises():
            _ = Device().gpu_context()
        check(Device.gpu())
    else:
        with assert_raises():
            _ = Device.gpu()
