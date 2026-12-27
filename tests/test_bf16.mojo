"""One Linear / cross-entropy / AdamW step with BF16 matrix operands."""

from std.memory import ArcPointer, bitcast
from max.gpu.host.info import default_accelerator
from micromojo import gpu_target_available
from std.testing import assert_equal, assert_raises, assert_true
from micromojo import AdamW, Conv2d, Device, Linear, RNG, Tensor, cross_entropy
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
    var residual = rng.uniform(dy.shape(), -1, 1, device)
    var z = a.detach().matmul[compute](b.detach(), transpose_b=True, bias=residual.copy())
    close(z, (x * w).sum(-1) + residual.detach(), 2e-5)
    z.backward(dy)
    assert_equal(residual.grad().values(), dy.values())


def residual_block[compute: DType](device: Device) raises:
    # The skip input is also the left operand. Its two gradient paths
    # must add, and only the product rounds its incoming gradient.
    var rng = RNG(26)
    var x = rng.uniform([2, 33, 64], -1, 1, device)
    var w = rng.uniform([64, 64], -0.5, 0.5, device)
    var dy = rng.uniform(x.shape(), -1, 1, device, requires_grad=False)
    var a = rounded(x) if compute == .bfloat16 else x.detach()
    var b = rounded(w) if compute == .bfloat16 else w.detach()
    var g = rounded(dy) if compute == .bfloat16 else dy.copy()
    var y = x.matmul[compute](w, bias=x.copy())
    close(y, (a @ b) + x.detach(), 2e-5)
    y.backward(dy)
    close(x.grad(), g.matmul(b, transpose_b=True) + dy, 2e-5)
    close(w.grad(), a.reshape([-1, 64]).matmul(g.reshape([-1, 64]), transpose_a=True), 2e-5)
    with assert_raises():
        _ = x.matmul[compute](w, bias=x.reshape([66, 64]))
    with assert_raises():
        _ = x.matmul[compute](w, bias=x.reshape([2, 64, 33]))


def products(device: Device, m: Int, n: Int, k: Int) raises:
    """Compare every stored element, including transpose, batch and tile boundaries."""
    var rng = RNG(7)
    var x = rng.uniform([2, m, k], -0.5, 0.5, device)
    var w = rng.uniform([2, k, n], -0.5, 0.5, device)
    var dy = rng.uniform([2, m, n], -0.5, 0.5, device, requires_grad=False)
    var output = rounded(x) @ rounded(w)
    var dx = rounded(dy).matmul(rounded(w), transpose_b=True)
    var dw = rounded(x).matmul(rounded(dy), transpose_a=True)
    var bias = rng.uniform([n], -0.5, 0.5, device)
    var db = dy.reshape([-1, n]).sum(0)
    for ta in [False, True]:
        for tb in [False, True]:
            x.zero_grad()
            w.zero_grad()
            var left = x.transpose() if ta else x.copy()
            var right = w.transpose() if tb else w.copy()
            # The FP32 epilogue may run in the final split-K reduction.
            # Add the bias once per output even for partial rows and columns.
            with device.no_grad():
                var plain = left.matmul(right, transpose_a=ta, transpose_b=tb)
                var biased = left.matmul(right, transpose_a=ta, transpose_b=tb, bias=bias.copy())
                close(biased, plain + bias)
                close(left.matmul(right, transpose_a=ta, transpose_b=tb, bias=dy.copy()), plain + dy)
                var mixed = left.matmul[.bfloat16](right, transpose_a=ta, transpose_b=tb, bias=dy.copy())
                close(mixed, output + dy, 2e-5)
            var result = left.matmul[.bfloat16](right, transpose_a=ta, transpose_b=tb)
            close(result, output, 2e-5)
            result.backward(dy)
            close(x.grad(), dx, 2e-5)
            close(w.grad(), dw, 2e-5)
            x.zero_grad()
            w.zero_grad()
            bias.zero_grad()
            var shifted = left.matmul[.bfloat16](right, transpose_a=ta, transpose_b=tb, bias=bias.copy())
            close(shifted, output + bias.detach(), 2e-5)
            shifted.backward(dy)
            close(x.grad(), dx, 2e-5)
            close(w.grad(), dw, 2e-5)
            close(bias.grad(), db, 2e-5)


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
            close(x.matmul[.bfloat16](w, bias=g.copy()), (x @ w) + g)
        with assert_raises():
            _ = x.matmul(w, bias=b.reshape([1, 3]))
        with assert_raises():
            _ = x.matmul(w, bias=F32.full([4], 0, device))
        if device.is_gpu:
            with assert_raises():
                _ = x.matmul(w, bias=F32.full([3], 0, Device()))


def convolution(device: Device, batch: Int, size: Int) raises:
    var rng = RNG(83)
    var x = rng.uniform([batch, 3, 5, 6], -1, 1, device)
    var layer = Conv2d(3, 7, size, device, rng, padding=size // 2)
    var y = layer[.bfloat16](x)
    var seed = rng.uniform(y.shape(), -1, 1, device, requires_grad=False)
    y.backward(seed)
    var dx = x.grad()
    x.zero_grad()
    var columns = x.im2col((size, size), padding=size // 2)
    var a = rounded(columns)
    var w = rounded(layer.weight.reshape([7, -1]))
    var g = seed.permute([0, 2, 3, 1]).reshape([-1, 7])
    var output = a.matmul(w, transpose_b=True) + layer.bias.detach()
    close(y.permute([0, 2, 3, 1]).reshape([-1, 7]), output, 2e-5)
    close(layer.weight.grad().reshape([7, -1]), rounded(g).matmul(a, transpose_a=True), 2e-5)
    close(layer.bias.grad(), g.sum(0), 2e-5)
    columns.backward(rounded(g) @ w)
    close(x.grad(), dx, 2e-5)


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
    residual_block[.float32](device)
    residual_block[.bfloat16](device)
    broadcast[.bfloat16](device)
    # Adjacent columns, a partially occupied team and two distinct rows.
    products(device, 1, 13, 65)
    products(device, 1, 513, 255)
    products(device, 2, 97, 257)
    products(device, 1, 260, 131)
    products(device, 4, 516, 255)
    products(device, 8, 128, 256)
    # Short aligned products leave some warps idle in the final K iteration.
    products(device, 16, 32, 16)
    products(device, 32, 144, 48)
    products(device, 64, 48, 128)
    products(device, 96, 112, 144)
    products(device, 128, 128, 128)
    products(device, 67, 65, 101)
    products(device, 64, 128, 256)
    # Whole 32×32 packing tiles, distinct dimensions and two batch offsets.
    products(device, 128, 256, 320)
    # Four-lane inputs with partial packing tiles. The two batches must
    # use the padded strides for products and the original ones for bias.
    products(device, 68, 96, 44)
    products(device, 196, 384, 76)
    products(device, 464, 672, 36)
    products(device, 212, 148, 60)
    # Only the innermost source dimension needs four-lane alignment.
    # Exercise it independently for both operand orientations.
    products(device, 135, 192, 68)
    products(device, 196, 128, 77)
    products(device, 216, 129, 72)
    products(device, 73, 99, 193)
    products(device, 421, 387, 193)
    # Independently padded batch strides on the wider Tensor Core tiles.
    products(device, 767, 959, 17)
    bias_only(device)
    convolution(device, 1, 1)
    convolution(device, 2, 3)
    var tiny = rng.uniform([129, 1, 1], -1, 1, device, requires_grad=False)
    close(tiny.matmul[.bfloat16](tiny), rounded(tiny).square())
    var empty = F32.full([3, 0], 0, device)
    var zeros = empty.matmul[.bfloat16](F32.full([0, 5], 0, device))
    close(zeros, F32.full([3, 5], 0, device))
    print("PASS", device.name(), "BF16 loss", loss.item(), "FP32 loss", expected.item())


def large_replay(d: Device) raises:
    # The weight gradient reduces 1920 entries, ending partway through
    # a four-stage ring on Hopper. Both operands change after capture.
    var rows, cols, depth = 1920, 1792, 2048
    # Each dyadic weight is exactly representable. A small perturbation
    # rounds away on conversion. Every subsequent sum fits in FP32.
    def operand(m: Int, n: Int, step: Int) raises {imm} -> F32:
        var data = [Float32(i * step % 31 - 15) / 32 for i in range(m * n)]
        return F32(data, [m, n], d)

    var a = operand(rows, depth, 7)
    var b = operand(cols, depth, 11)
    var g = operand(rows, cols, 13)
    var bias = operand(1, cols, 3).reshape([cols])
    var skip = F32.full(g.shape(), 0, d, requires_grad=True)
    var x = F32.full(a.shape(), 0, d, requires_grad=True)
    var w = F32.full(b.shape(), 0, d, requires_grad=True)
    var seed = g * 1.0009765625
    var y = ArcPointer(List[F32]())

    def compute() raises {imm}:
        var out = x.matmul[.bfloat16](w, transpose_b=True, bias=skip.copy())
        out.backward(seed)
        y[].append(out.detach())
        with d.no_grad():
            y[].append(x.matmul[.bfloat16](w, transpose_b=True, bias=bias.copy()))

    var graph = d.capture(compute)
    for sign in [1.0, -1.0]:
        x.assign(a * (sign * 1.0009765625))
        w.assign(b * 1.0009765625)
        skip.assign(seed * sign)
        graph.replay()
        var pred = (a * sign).matmul(b, transpose_b=True)
        var dx = g @ b
        var dw = g.matmul(a * sign, transpose_a=True)
        for actual, expected in [
            (y[][0].copy(), pred + skip.detach()), (y[][1].copy(), pred + bias),
            (x.grad(), dx^), (w.grad(), dw^), (skip.grad(), seed.copy()),
        ]:
            assert_equal(actual.shape(), expected.shape())
            assert_equal((actual - expected).square().sum().item(), Float32(0))

    comptime if default_accelerator()._is_sm_8x() or default_accelerator()._is_sm_120x():
        # Two complete grids of 128² outputs with padding only along K.
        # Distinct batches expose incorrect offsets into either packed input.
        var left = operand(2 * 1280, 1031, 3).reshape([2, 1280, 1031])
        var right = operand(2 * 1031, 1152, 5).reshape([2, 1031, 1152])
        var difference = left.matmul[.bfloat16](right) - (left @ right)
        assert_equal(difference.square().sum().item(), Float32(0))


def main() raises:
    check(Device())
    comptime if gpu_target_available():
        check(Device.gpu())
        comptime gpu = default_accelerator()
        comptime if gpu._is_sm_9x() or gpu._is_sm_8x() or gpu._is_sm_120x():
            large_replay(Device.gpu())
