"""One Linear / cross-entropy / AdamW step with BF16 matrix operands."""

from std.sys import has_accelerator
from std.testing import assert_equal, assert_true
from micromojo import AdamW, Device, Linear, RNG, Tensor, cross_entropy
from micromojo.nn import log_softmax

comptime F32 = Tensor[.float32]


def rounded(x: F32) raises -> F32:
    return x.cast[.bfloat16]().cast[.float32]()


def close(actual: F32, expected: F32, tolerance: Float32 = 1e-6) raises:
    assert_equal(actual.shape(), expected.shape())
    var a = actual.values()
    var b = expected.values()
    for i in range(len(a)):
        assert_true(abs(a[i] - b[i]) < tolerance)


def check(device: Device) raises:
    var rng = RNG(42)
    var layer = Linear(5, 3, device, rng)
    var x = rng.uniform([2, 5], -1, 1, device)
    var labels = Tensor[.int32]([1, 2], [2], device)
    var baseline_rng = RNG(42)
    var baseline = Linear(5, 3, device, baseline_rng)
    var y = x.detach()
    var opt = AdamW(layer.parameters(), lr=3e-3)
    var reference = AdamW(baseline.parameters(), lr=3e-3)
    var logits = layer[.bfloat16](x)
    var loss = cross_entropy(logits, labels)
    var expected = cross_entropy(baseline(y), labels)
    opt.zero_grad()
    reference.zero_grad()
    loss.backward()
    expected.backward()
    close(loss, expected, 2e-3)

    # Original GEMM and explicit cross-entropy derivative. Bias sees unrounded dY.
    var inputs = rounded(x)
    var weights = rounded(layer.weight)
    var scores = inputs.matmul(weights, transpose_b=True) + layer.bias.detach()
    close(logits, scores)
    var dy = (log_softmax(scores).exp() - labels.one_hot(3)) / 2
    close(layer.bias.grad(), dy.sum(0))
    close(x.grad(), rounded(dy) @ weights)
    close(layer.weight.grad(), rounded(dy).matmul(inputs, transpose_a=True))

    opt.step()
    reference.step()
    for i in range(len(opt.params)):
        var g = opt.params[i].grad()
        close(g, reference.params[i].grad(), 2e-3)
        close(opt.m[i], g * 0.1, 1e-8)
        close(opt.v[i], g.square() * 0.001, 1e-9)
        close(opt.params[i], reference.params[i], 1e-6)
    # Distinct batches, non-square tiles and every storage orientation.
    var a = rng.uniform([2, 3, 17], -1, 1, device, requires_grad=False)
    var b = rng.uniform([2, 17, 5], -1, 1, device, requires_grad=False)
    var product = rounded(a) @ rounded(b)
    for ta in [False, True]:
        for tb in [False, True]:
            var left = a.transpose() if ta else a.copy()
            var right = b.transpose() if tb else b.copy()
            close(left.matmul[.bfloat16](right, transpose_a=ta, transpose_b=tb), product)

    print("PASS", device.name(), "BF16 loss", loss.item(), "FP32 loss", expected.item())


def main() raises:
    check(Device())
    comptime if has_accelerator():
        check(Device.gpu())
