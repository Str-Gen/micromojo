"""Seeded VJPs and graph ownership."""

from std.sys import has_accelerator
from std.testing import assert_equal, assert_raises, assert_true
from micromojo import Device, Tensor

comptime F = Tensor[.float32]


def identity_vjp(y: F, seed: F, inputs: List[F]) raises -> List[Optional[F]]:
    return [seed.copy()]


def bad_shape(y: F, seed: F, inputs: List[F]) raises -> List[Optional[F]]:
    return [seed.sum()]


def bad_cycle(y: F, seed: F, inputs: List[F]) raises -> List[Optional[F]]:
    return [y.copy()]


def saved_vjp(y: F, seed: F, inputs: List[F]) raises -> List[Optional[F]]:
    # d(x * c)/dx for a unit seed, with a frozen c.
    return [inputs[1].copy(), None]


def isolation(device: Device) raises:
    var a = F.full([2], 2, device, requires_grad=True)
    var b = F.full([2], 3, device, requires_grad=True)
    var zero = F.full([2], 0, device)
    (a.reshape([1, 2]) + b.reshape([1, 2])).square().sum().backward()
    a.grad().assign(zero)
    assert_equal(b.grad().values(), [10.0, 10.0])
    a.zero_grad()
    var c = F.full([2], 7, device)
    (a * c).with_vjp([a.copy(), c.copy()], saved_vjp).sum().backward()
    a.grad().assign(zero)
    assert_equal(c.values(), [7.0, 7.0])


def custom(device: Device) raises:
    var x = F([1, 2], [2], device, requires_grad=True)
    var y = x.square()
    var seed = F([0.75, -1.5], [2], device)
    # Replacing the derivative must leave the original graph intact.
    var attached = y.with_vjp([x.copy()], identity_vjp)
    attached.backward(seed)
    assert_equal(x.grad().values(), seed.values())
    x.zero_grad()
    y.backward(seed)
    assert_equal(x.grad().values(), [1.5, -6.0])
    with assert_raises():
        y.with_vjp([x.copy(), x.copy()], identity_vjp).backward(seed)
    with assert_raises():
        y.with_vjp([x.copy()], bad_shape).backward(seed)
    with assert_raises():
        y.with_vjp([x.copy()], bad_cycle).backward(seed)
    assert_equal(x.grad().values(), [1.5, -6.0])
    with device.no_grad():
        assert_true(not y.with_vjp([x.copy()], identity_vjp).requires_grad())
    if device.is_gpu:
        with assert_raises():
            _ = y.with_vjp([x.to(Device())], identity_vjp)


def check(device: Device) raises:
    isolation(device)
    # Drop a temporary device with a populated cache. Memcheck catches
    # a context released before the buffers that enqueue frees on it.
    isolation(Device(gpu=device.is_gpu, cache_bytes=1 << 20))
    custom(device)
    print("fusion PASS", device.name())


def main() raises:
    check(Device())
    comptime if has_accelerator():
        check(Device.gpu())
