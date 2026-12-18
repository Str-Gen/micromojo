"""One Linear / cross-entropy / AdamW step with BF16 matrix operands."""

from std.memory import bitcast
from std.sys import has_accelerator
from std.testing import assert_equal, assert_raises, assert_true
from micromojo import AdamW, Device, Linear, RNG, Tensor, cross_entropy
from micromojo.nn import log_softmax

comptime F32 = Tensor[.float32]


def rounded(x: F32) raises -> F32:
    # Independent reference for round-to-nearest-even on the finite test data.
    var values = x.values()
    for i in range(len(values)):
        var bits = bitcast[.uint32](values[i])
        var rounded_bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
        values[i] = bitcast[.float32](rounded_bits)
    return F32(values, x.shape(), x.device())


def close(actual: F32, expected: F32, tolerance: Float32 = 1e-6) raises:
    assert_equal(actual.shape(), expected.shape())
    var a = actual.values()
    var b = expected.values()
    for i in range(len(a)):
        if not (abs(a[i] - b[i]) < tolerance):
            raise Error(String(t"element {i}: {a[i]} vs {b[i]}"))


def broadcast[compute: DType](device: Device) raises:
    """Use only pointwise products and sums for the forward and two VJP oracles."""
    var rng = RNG(715)
    var a = rng.uniform([2, 1, 3, 5], -1, 1, device)
    var b = rng.uniform([4, 7, 5], -1, 1, device)
    var bias = rng.uniform([7], -1, 1, device)
    var dy = rng.uniform([2, 4, 3, 7], -1, 1, device, requires_grad=False)
    var x = (rounded(a) if compute == .bfloat16 else a.detach()).reshape([2, 1, 3, 1, 5])
    var w = (rounded(b) if compute == .bfloat16 else b.detach()).reshape([1, 4, 1, 7, 5])
    var g = (rounded(dy) if compute == .bfloat16 else dy.copy()).reshape([2, 4, 3, 7, 1])
    var y = a.matmul[compute](b, transpose_b=True, bias=bias.copy())
    close(y, (x * w).sum(-1) + bias.detach(), 2e-5)
    y.backward(dy)
    close(a.grad(), (g * w).sum(3).sum(1, keepdim=True), 2e-5)
    close(b.grad(), (g * x).sum(0).sum(1), 2e-5)
    close(bias.grad(), dy.reshape([-1, 7]).sum(0), 2e-5)


def bias_only(device: Device) raises:
    var b = F32([0.123456, -0.456789, 0.0], [3], device, requires_grad=True)
    for k in [0, 7, 64]:
        var x = F32.full([2, 2, k], 0.25, device)
        var w = F32.full([k, 3], 0.5, device)
        var g = F32([Float32(i) for i in range(12)], [2, 2, 3], device)
        b.zero_grad()
        var y = x.matmul[.bfloat16](w, bias=b.copy())
        close(y, (x @ w) + b.detach())
        y.backward(g)
        close(b.grad(), F32([18, 22, 26], [3], device))
        with device.no_grad():
            assert_true(not x.matmul(w, bias=b.copy()).requires_grad())
        with assert_raises():
            _ = x.matmul(w, bias=b.reshape([1, 3]))
        with assert_raises():
            _ = x.matmul(w, bias=F32.full([4], 0, device))
        if device.is_gpu:
            with assert_raises():
                _ = x.matmul(w, bias=F32.full([3], 0, Device()))


def check(device: Device) raises:
    var ties = F32([1.00390625, 1.01171875, -1.00390625, -1.01171875], [2, 2], device)
    close(ties.cast[.bfloat16]().cast[.float32](), rounded(ties))
    close(ties.matmul[.bfloat16](ties), rounded(ties) @ rounded(ties))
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

    broadcast[.float32](device)
    broadcast[.bfloat16](device)
    bias_only(device)
    var tiny = rng.uniform([129, 1, 1], -1, 1, device, requires_grad=False)
    close(tiny.matmul[.bfloat16](tiny), rounded(tiny).square())
    var empty = F32.full([3, 0], 0, device)
    var zeros = empty.matmul[.bfloat16](F32.full([0, 5], 0, device))
    close(zeros, F32.full([3, 5], 0, device))
    print("PASS", device.name(), "BF16 loss", loss.item(), "FP32 loss", expected.item())


def main() raises:
    check(Device())
    comptime if has_accelerator():
        check(Device.gpu())
