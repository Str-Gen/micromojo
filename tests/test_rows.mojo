"""Compare row kernels with unfused equations on full and partial vectors."""

from micromojo import gpu_target_available
from std.testing import assert_equal, assert_raises, assert_true
from micromojo import Device, RNG, Tensor
from micromojo.nn import cross_entropy, layer_norm, l2_norm, log_softmax, rms_norm, softmax

comptime F = Tensor[.float32]
comptime I = Tensor[.int32]


def compare(x: F, y: F, reference: F, seed: F) raises:
    x.zero_grad()
    y.backward(seed)
    var dx = x.grad()
    x.zero_grad()
    reference.backward(seed)
    for pair in [(y.copy(), reference.copy()), (dx.copy(), x.grad())]:
        assert_equal(pair[0].shape(), pair[1].shape())
        var a = pair[0].values()
        var b = pair[1].values()
        for i in range(len(a)):
            assert_true(abs(a[i] - b[i]) <= 2e-5 + 2e-4 * abs(b[i]), String(t"{i}: {a[i]} vs {b[i]}"))


def check(device: Device) raises:
    var rng = RNG(921)
    # Nonadjacent values within a contiguous tensor. Include a split
    # reduction, singleton axes and a partial final vector.
    for rows in [1, 32, 513, 4103]:
        var x = rng.uniform([2, rows, 1, 3, 17], -1, 1, device)
        var flat = x.reshape([2, rows, 51]).transpose(1, 2)
        var seed = rng.uniform([2, 1, 3, 17], -1, 1, device, requires_grad=False)
        compare(x, x.mean(1), flat.mean(-1).reshape(seed.shape()), seed)
        compare(x, x.max(1), flat.max(-1).reshape(seed.shape()), seed)
    for rows in [256, 257, 512, 1024, 1025, 2049]:
        # Check the transition between one block and a second reduction.
        var m = F([Float32(i % 11 - 5) for i in range(rows * 35)], [rows, 35], device)
        var sums = m.sum(0).values()
        for col in range(35):
            var expected = 0
            for r in range(rows):
                expected += (r * 35 + col) % 11 - 5
            assert_equal(sums[col], Float32(expected))
    for shape in [[257, 3, 5], [2, 4099, 3], [2, 3, 7169], [2, 1, 1]]:
        var a = rng.uniform([shape[0], shape[1], shape[2]], -1, 1, device)
        for axis in range(3):
            var y = a.mean(axis)
            var seed = rng.uniform(y.shape(), -1, 1, device, requires_grad=False)
            compare(a, y, a.sum(axis) / Float64(shape[axis]), seed)
        var z = a.mean()
        compare(a, z, a.sum() / Float64(a.numel()), F.full([], 3.25, device))
    with assert_raises():
        _ = F.full([2, 0], 0, device).mean(1)
    for n in [1, 2, 7, 16, 31, 32, 63, 64, 65, 127, 128, 129, 256, 257, 511, 512, 513, 1024, 4099, 32001]:
        var x = rng.uniform([2, 3, n], -2, 2, device)
        var g = rng.uniform(x.shape(), -1, 1, device, requires_grad=False)
        var centered = x - x.mean(-1, keepdim=True)
        var shifted = x - x.detach().max(-1, keepdim=True)
        var log_p = shifted - shifted.exp().sum(-1, keepdim=True).log()
        compare(x, log_softmax(x), log_p, g)
        compare(x, softmax(x), log_p.exp(), g)
        compare(x, softmax(x, 1), log_softmax(x, 1).exp(), g)
        compare(x, rms_norm(x), x / (x.square().mean(-1, keepdim=True) + 1e-5).sqrt(), g)
        compare(x, layer_norm(x), centered / (centered.square().mean(-1, keepdim=True) + 1e-5).sqrt(), g)
        compare(x, l2_norm(x), x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt(), g)
        var labels = I([0, -1, Int32(n - 1), 0, Int32(n), 0], [2, 3], device)
        var expected = -(log_p * labels.one_hot(n)).sum(-1).mean()
        compare(x, cross_entropy(x, labels), expected, F.full([], -1.7, device))
    var logits = F([1e7, 1e7, 1e7, -1e7], [2, 2], device, requires_grad=True)
    assert_equal(softmax(logits).values(), [0.5, 0.5, 1, 0])
    var loss = cross_entropy(logits, I([0, 0], [2], device))
    assert_true(abs(loss.item() - 0.34657359) < 1e-6)
    loss.backward()
    assert_equal(logits.grad().values(), [-0.25, 0.25, 0, 0])
    with assert_raises():
        _ = cross_entropy(F.full([2, 0], 0, device), I([0, 1], [2], device))
    print("row reductions PASS", device.name())


def main() raises:
    check(Device())
    comptime if gpu_target_available():
        check(Device.gpu())
