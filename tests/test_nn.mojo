from micromojo import gpu_target_available
from std.testing import assert_equal, assert_true, assert_raises
from micromojo import BatchNorm, Conv2d, Device, LayerNorm, Linear, RMSNorm, RNG, Tensor
from micromojo.nn import (
    ExpertRoutes, batch_norm, bce_with_logits, dropout, elu, gelu, l1_loss, l2_norm, layer_norm, leaky_relu,
    log_softmax, max_pool2d, mish, mse_loss, poisson_nll, prelu, scaled_dot_product_attention,
    selu, sigmoid, silu, smooth_l1_loss, softplus, softsign, tanh,
)

comptime F32 = Tensor[.float32]


def close(x: F32, expected: List[Float32]) raises:
    var values = x.values()
    assert_equal(len(values), len(expected))
    for i in range(len(values)):
        assert_true(abs(values[i] - expected[i]) < 2e-5 * (1 + abs(expected[i])), String(t"{values[i]} vs {expected[i]}"))


def check_function(x: F32, y: F32, values: List[Float32], derivatives: List[Float32]) raises:
    close(y, values)
    x.zero_grad()
    y.sum().backward()
    close(x.grad(), derivatives)


def difference(a: Float32, b: Float32) -> Float32:
    return a - b


def maximum(device: Device) raises:
    var x = F32([-1, 2], [2, 1], device, requires_grad=True)
    var y = F32([1, 2, -1], [1, 3], device, requires_grad=True)
    var z = x.maximum(y)
    close(z, [1, 2, -1, 2, 2, 2])
    z.backward(F32([1, 2, 3, 4, 5, 6], [2, 3], device))
    close(x.grad(), [1.5, 12.5])
    close(y.grad(), [1, 4.5, 1.5])
    x.zero_grad()
    x.maximum(x).sum().backward()
    close(x.grad(), [1, 1])
    y.zero_grad()
    x.detach().maximum(y).sum().backward()
    close(y.grad(), [1, 1.5, 0.5])
    close(x.grad(), [1, 1])


def pointwise(device: Device) raises:
    # Exercise full SIMD vectors and a tail with distinct values in each lane.
    var data = [Float32(i - 16) for i in range(33)]
    var x = F32(data, [1, 33], device, requires_grad=True)
    close(silu(x.detach()), silu(x).values())
    var y = x.affine(2, 1).relu()
    check_function(
        x, y, [max(2 * v + 1, Float32(0)) for v in data],
        [Float32(2) if v >= 0 else Float32(0) for v in data],
    )
    var column = F32([1, 3], [2, 1], device)
    var mapped = x.map[difference](column)
    assert_equal(mapped.shape(), [2, 33])
    close(mapped, [Float32(i % 33 - 17 - 2 * (i // 33)) for i in range(66)])
    assert_true(not mapped.requires_grad())
    close(x.map[difference](x), [Float32(0) for _ in range(33)])
    if device.is_gpu:
        with assert_raises():
            _ = x.map[difference](F32.full([], 1, Device()))


def pointwise_conv(device: Device) raises:
    var x = F32([1, 2, 3, 4, 5, 6], [1, 2, 1, 3], device, requires_grad=True)
    var w = F32([1, 2, -1, 0, 0, 3], [3, 2, 1, 1], device, requires_grad=True)
    var b = F32([1, 2, -1], [3], device, requires_grad=True)
    var conv = Conv2d(w.copy(), b.copy(), 1, 0, 1)
    var y = conv(x)
    assert_equal(y.shape(), [1, 3, 1, 3])
    close(y, [10, 13, 16, 1, 0, -1, 11, 14, 17])
    y.sum().backward()
    close(x.grad(), [0, 0, 0, 5, 5, 5])
    close(w.grad(), [6, 15, 6, 15, 6, 15])
    close(b.grad(), [3, 3, 3])
    for p in [x.copy(), w.copy(), b.copy()]:
        p.zero_grad()
    var h = conv[combine=F32.add_relu](x)
    close(h, y.detach().relu().values())
    h.sum().backward()
    close(b.grad(), [3, 1, 3])
    close(w.grad(), [6, 15, 1, 4, 6, 15])
    close(x.grad(), [0, 1, 1, 5, 5, 5])
    var rng = RNG(42)
    var layer = Linear(2, 3, device, rng)
    var rows = x.reshape([2, 3]).transpose(0, 1)
    close(layer[combine=F32.add_relu](rows), layer(rows).relu().values())


def pooling(device: Device) raises:
    for height in [4, 5]:
        for stride in [1, 2]:
            var data = [Float32((i * 13 + i // 7) % 4) for i in range(2 * 3 * height * 6)]
            var x = F32(data, [2, 3, height, 6], device, requires_grad=True)
            var actual = max_pool2d(x, 2, stride)
            var windows = x.reshape([6, 1, height, 6]).im2col((2, 2), stride)
            var expected = windows.max(1).reshape(actual.shape())
            close(actual, expected.values())
            var seed = F32([Float32(i % 9 - 4) for i in range(actual.numel())], actual.shape(), device)
            expected.backward(seed)
            var grad = x.grad()
            x.zero_grad()
            actual.backward(seed)
            close(x.grad(), grad.values())
            x.zero_grad()
            var packed = max_pool2d[nhwc_input=True](x.permute([0, 2, 3, 1]), 2, stride)
            assert_equal(packed.shape(), actual.shape())
            close(packed, expected.values())
            packed.backward(seed)
            close(x.grad(), grad.values())
    with assert_raises():
        _ = max_pool2d(F32.full([1, 3], 0, device))


def activations(device: Device) raises:
    # Scalar references at saturation, either side of zero and the ramp’s chosen subgradient at zero.
    var x = F32([-1000, -1, 0, 1, 1000], [5], device, requires_grad=True)
    check_function(x, sigmoid(x), [0, 0.2689414, 0.5, 0.7310586, 1], [0, 0.1966119, 0.25, 0.1966119, 0])
    check_function(x, tanh(x), [-1, -0.761594, 0, 0.761594, 1], [0, 0.419974, 1, 0.419974, 0])
    # A naive (exp(2x) - 1) / (exp(2x) + 1) loses these FP32 inputs.
    var small = F32([-1e-8, 1e-8], [2], device, requires_grad=True)
    var near_zero = tanh(small)
    var tiny_values = near_zero.values()
    assert_true(abs(tiny_values[0] + 1e-8) < 1e-13)
    assert_true(abs(tiny_values[1] - 1e-8) < 1e-13)
    near_zero.sum().backward()
    close(small.grad(), [1, 1])
    check_function(x, softplus(x), [0, 0.313262, 0.693147, 1.313262, 1000], [0, 0.2689414, 0.5, 0.7310586, 1])
    close(silu(x.detach()), silu(x).values())
    check_function(x, silu(x), [0, -0.268941, 0, 0.731059, 1000], [0, 0.0723295, 0.5, 0.927671, 1])
    check_function(x, mish(x), [0, -0.303401, 0, 0.865098, 1000], [0, 0.0592168, 0.6, 1.049036, 1])
    check_function(x, gelu(x), [0, -0.158808, 0, 0.841192, 1000], [0, -0.082964, 0.5, 1.082964, 1])
    # Independent FP64 formula for the cubic tanh approximation.
    from std.math import tanh as reference_tanh
    var grid = [Float32(i - 128) / 16 for i in range(257)]
    var xs = F32(grid, [len(grid)], device, requires_grad=True)
    var ys = gelu(xs)
    ys.sum().backward()
    var values = ys.values()
    var slopes = xs.grad().values()
    for i in range(len(grid)):
        var u = Float64(grid[i])
        var z = reference_tanh(0.7978845608028654 * (u + 0.044715 * u * u * u))
        var dz = (1 - z * z) * 0.7978845608028654 * (1 + 3 * 0.044715 * u * u)
        assert_true(abs(Float64(values[i]) - 0.5 * u * (1 + z)) < 2e-6)
        assert_true(abs(Float64(slopes[i]) - 0.5 * (1 + z + u * dz)) < 2e-6)
    check_function(x, softsign(x), [-0.999001, -0.5, 0, 0.5, 0.999001], [1e-6, 0.25, 1, 0.25, 1e-6])
    check_function(x, elu(x), [-1, -0.632121, 0, 1, 1000], [0, 0.367879, 1, 1, 1])
    check_function(x, selu(x), [-1.7581, -1.11133, 0, 1.0507, 1050.7], [0, 0.646769, 1.7581, 1.0507, 1.0507])
    var slope = F32.full([], 0.2, device, requires_grad=True)
    check_function(x, prelu(x, slope), [-200, -0.2, 0, 1, 1000], [0.2, 0.2, 0, 1, 1])
    close(slope.grad(), [-1001])
    check_function(x, leaky_relu(x, 0.1), [-100, -0.1, 0, 1, 1000], [0.1, 0.1, 0, 1, 1])
    var edge = F32([-0.001, 0, 0.001], [3], device, requires_grad=True)
    check_function(edge, leaky_relu(edge, 0.1), [-0.0001, 0, 0.001], [0.1, 0, 1])
    check_function(edge, elu(edge), [-0.0009995, 0, 0.001], [0.9990005, 1, 1])
    if not device.supports[.float64]():
        with assert_raises():
            _ = Tensor[.float64].full([], 1e-10, device)
        return
    var tiny = Tensor[.float64].full([], 1e-10, device, requires_grad=True)
    var result = tanh(tiny)
    result.backward()
    assert_true(abs(result.item() - 1e-10) < 1e-16)
    assert_equal(tiny.grad().item(), Float64(1))


def channel_sums(device: Device) raises:
    # Check both sides of a partial column strip and the last row group.
    for rows in [16, 127, 128, 129, 255, 256, 257, 1024, 4097]:
        for cols in [2, 7, 8, 9, 17]:
            var data = [Int32((i * 3 + i // 7) % 31 - 14) for i in range(rows * cols)]
            var sums = List[Int32](length=cols, fill=0)
            for i in range(len(data)):
                sums[i % cols] += data[i]
            var x = Tensor[.int32](data, [rows, cols], device)
            assert_equal(x.sum(0).values(), sums)
            var f = x.cast[.float32]()
            close(f.mean(0), [Float32(v) / Float32(rows) for v in sums])

    # Non-square planes and a split reduction with a short last chunk.
    # The 17 channels exercise both full CPU SIMD groups and a tail.
    for shape in [[3, 17, 2, 7], [37, 17, 11, 13], [1, 3, 1, 19], [7, 1, 4, 1]]:
        var spatial = shape[2] * shape[3]
        var n = shape[0] * shape[1] * spatial
        var data = [Float32(i % 97 - 41) for i in range(n)]
        var expected = List[Float32](length=shape[1], fill=0)
        for i in range(n):
            expected[i // spatial % shape[1]] += data[i]
        var x = F32(data, [shape[0], shape[1], shape[2], shape[3]], device)
        close(x._sum([0, 2, 3], keepdim=False), expected)
        close(x.reshape([shape[0], shape[1], spatial])._sum([0, 2], keepdim=False), expected)
        var volume = x.reshape([shape[0], shape[1], 1, shape[2], shape[3]])
        close(volume._mean([0, 2, 3, 4]), [v / Float32(shape[0] * spatial) for v in expected])
        var bias = F32.full([1, shape[1], 1, 1], 0, device, requires_grad=True)
        (bias * x).sum().backward()
        close(bias.grad(), expected)

    # Reducing channels while keeping another axis must use the generic path.
    var other = F32([Float32(i) for i in range(12)], [2, 1, 3, 2], device)
    close(other._sum([0, 1, 3], keepdim=False), [14, 22, 30])
    close(other._sum([0, 2, 3], keepdim=False), [66])
    close(other.reshape([1, 2, 3, 2])._sum([0, 1, 2], keepdim=False), [30, 36])


def normalization(device: Device) raises:
    var x = F32([2, 2, -1, 1], [2, 2], device, requires_grad=True)
    var layer = LayerNorm(2, device)
    var seed = F32([1, 2, 3, 5], x.shape(), device)
    var y = layer(x)
    close(y, [0, 0, -0.999995, 0.999995])
    (y * seed).sum().backward()
    close(layer.scale.grad(), [-2.999985, 4.999975])
    close(layer.bias.grad(), [4, 7])
    close(x.grad(), [-158.11388, 158.11388, -1e-5, 1e-5])
    x.zero_grad()
    var rms = RMSNorm(2, device)
    (rms(x) * seed).sum().backward()
    close(rms.scale.grad(), [-1.999986, 6.999973])
    close(x.grad(), [-0.25, 0.25, 3.99997, 3.99999])
    var near = F32([-0.001, 0.001], [2], device, requires_grad=True)
    check_function(near, layer_norm(near), [-0.301511, 0.301511], [0, 0])
    check_function(near, l2_norm(near), [-0.57735, 0.57735], [577.3503, 577.3503])
    var z = x.reshape([1, 2, 1, 2])
    var bn = BatchNorm(2, device)
    x.zero_grad()
    close(batch_norm(z), y.values())
    close(layer_norm(x, axis=0, eps=0.75), [0.8660254, 0.5, -0.8660254, -0.5])
    close(batch_norm(x, eps=0.75), layer_norm(x, axis=0, eps=0.75).values())
    (bn(z, momentum=0.5) * seed.reshape(z.shape())).sum().backward()
    close(x.grad(), [-158.11388, 158.11388, -1e-5, 1e-5])
    close(bn.scale.grad(), [0, 1.99999])
    close(bn.bias.grad(), [3, 8])
    close(bn.running_mean, [1, 0])
    close(bn.running_var, [0.5, 1])
    close(bn(z, training=False), [1.4142, 1.4142, -0.999995, 0.999995])
    close(bn.running_mean, [1, 0])
    assert_equal(len(bn.parameters()), 2)
    assert_true(not bn.running_mean.requires_grad() and not bn.running_var.requires_grad())


def attention(device: Device, causal: Bool) raises:
    var rng = RNG(83)
    var q = rng.uniform([2, 3, 9], -1, 1, device)
    var k = rng.uniform([2, 3, 9], -1, 1, device)
    var v = rng.uniform([2, 3, 2], -1, 1, device)
    var seed = rng.uniform([2, 3, 2], -1, 1, device, requires_grad=False)

    # Keep the dense equation independent, with sqrt(9) = 3.
    var scores = q.matmul(k, transpose_b=True) / 3.0
    var actual: F32
    if causal:
        var mask = F32([0, -1e9, -1e9, 0, 0, -1e9, 0, 0, 0], [1, 3, 3], device)
        scores = scores + mask
        actual = scaled_dot_product_attention(q, k, v, mask=mask^)
    else:
        actual = scaled_dot_product_attention(q, k, v)
    var expected = log_softmax(scores).exp() @ v
    assert_equal(actual.shape(), expected.shape())
    close(actual, expected.values())

    (expected * seed).sum().backward()
    var dq = q.grad()
    var dk = k.grad()
    var dv = v.grad()
    q.zero_grad()
    k.zero_grad()
    v.zero_grad()
    (actual * seed).sum().backward()
    close(q.grad(), dq.values())
    close(k.grad(), dk.values())
    close(v.grad(), dv.values())


def losses(device: Device) raises:
    var x = F32([-1, 0, 1], [3], device, requires_grad=True)
    var target = F32([1, 0, 0], [3], device)
    check_function(x, mse_loss(x, target), [1.666667], [-1.333333, 0, 0.666667])
    check_function(x, l1_loss(x, target), [1], [-0.333333, 0, 0.333333])
    var edges = F32([-2, -1, -0.5, 0, 0.5, 1, 2], [7], device, requires_grad=True)
    check_function(
        edges, smooth_l1_loss(edges, F32.full([], 0, device)), [4.25 / 7],
        [-1.0 / 7, -1.0 / 7, -0.5 / 7, 0, 0.5 / 7, 1.0 / 7, 1.0 / 7],
    )
    check_function(x, poisson_nll(log_rate=x, target=target), [1.695387], [-0.210707, 0.333333, 0.906094])
    var z = F32([-1000, -0.001, 0, 0.001, 1000], [5], device, requires_grad=True)
    var labels = F32([1, 0, 1, 1, 0], [5], device)
    check_function(z, bce_with_logits(z, labels), [400.41569], [-0.2, 0.09995, -0.1, -0.09995, 0.2])
    var high = F32.full([], 20, device, requires_grad=True)
    var tail = bce_with_logits(logits=high, target=F32.full([], 1, device))
    tail.backward()
    assert_true(tail.item() > 2e-9 and high.grad().item() < -2e-9)
    if device.supports[.float64]():
        var tiny = Tensor[.float64].full([7], 1e-10, device, requires_grad=True)
        var error = mse_loss(tiny, Tensor[.float64].full([], 0, device))
        error.backward()
        assert_true(abs(error.item() - 1e-20) < 1e-34)
        assert_true(abs(tiny.grad().values()[6] - 2e-10 / 7) < 1e-24)

    # Compare both partials and broadcast reduction with the uncombined expressions.
    var rng = RNG(530)
    for cols in [1, 3, 257]:
        var a = rng.uniform([5, cols], -1, 1, device)
        var b = rng.uniform([1, cols], 0, 1, device)
        var seed = F32.full([], -2, device)
        var difference = a - b
        var excess = (difference.relu() + (-difference).relu() - 1).relu()
        var expected = [
            difference.square().mean(),
            (difference.relu() + (-difference).relu()).mean(),
            (difference.square() - excess.square()).mean() * 0.5,
            ((1 - b) * a.softplus() + b * (-a).softplus()).mean(),
            (a.exp() - b * a).mean(),
        ]
        var actual = [mse_loss(a, b), l1_loss(a, b), smooth_l1_loss(a, b), bce_with_logits(a, b), poisson_nll(a, b)]
        for i in range(len(expected)):
            close(actual[i], expected[i].values())
            a.zero_grad()
            b.zero_grad()
            expected[i].backward(seed)
            var da = a.grad()
            var db = b.grad()
            a.zero_grad()
            b.zero_grad()
            actual[i].backward(seed)
            close(a.grad(), da.values())
            close(b.grad(), db.values())


def expert_routes(device: Device) raises:
    # Every token selects expert 0, none selects 1, and 2 wins both tie breaks with 3.
    var logits = F32(
        [2, 0, 1, 1, 1, 0, 2, 0, 1, 0, 1, 1, 1, 0, 0, 2],
        [4, 4], device, requires_grad=True,
    )
    var routes = ExpertRoutes(logits)
    var offsets: List[Int32] = [0, 4, 4, 7, 8]
    assert_equal(routes.offsets.values(), offsets)
    var ids = routes.token_ids.values()
    var weights = routes.weights.values()
    var seen = List[Int](length=4, fill=0)
    var p = Float32(0.7310586)
    var first: List[Float32] = [p, 1 - p, 0.5, 1 - p]
    for i in range(8):
        var t = Int(ids[i])
        assert_true(0 <= t and t < 4)
        if i >= 4:
            assert_equal(i == 7, t == 3)
        seen[t] |= 1 if i < 4 else 2
        var expected = first[t] if i < 4 else 1 - first[t]
        assert_true(abs(weights[i] - expected) < 1e-6)
    assert_equal(seen, List[Int]([3, 3, 3, 3]))

    var x = F32([1, 2, 3, 4, 5, 6, 7, 8], [4, 2], device, requires_grad=True)
    var rows = x.gather(routes.token_ids) * routes.weights.reshape([-1, 1])
    close(rows.scatter_add(routes.token_ids, 4), x.values())
    # A nonuniform seed makes the packed weight permutation visible in backward.
    rows.narrow(0, 0, 4).sum().backward()
    close(x.grad(), [p, p, 1 - p, 1 - p, 0.5, 0.5, 1 - p, 1 - p])
    var d = p * (1 - p)
    close(logits.grad(), [3 * d, 0, -3 * d, 0, 7 * d, 0, -7 * d, 0, 2.75, 0, -2.75, 0, 15 * d, 0, 0, -15 * d])

    # Contend for just two cursors across many blocks, including a partial block.
    var n = 8193
    var skew = ExpertRoutes(F32.full([n, 5], 0, device))
    var bounds: List[Int32] = [0, Int32(n), Int32(2 * n), Int32(2 * n), Int32(2 * n), Int32(2 * n)]
    assert_equal(skew.offsets.values(), bounds)
    for e in range(2):
        var group = skew.token_ids.narrow(0, e * n, n)
        var hits = F32.full([n], 1, device).scatter_add(group, n)
        assert_equal((hits - 1).square().sum().item(), Float32(0))

    var empty = ExpertRoutes(F32([], [0, 3], device))
    var zeros: List[Int32] = [0, 0, 0, 0]
    assert_equal(empty.offsets.values(), zeros)
    assert_equal(empty.token_ids.numel(), 0)
    close(empty.weights, [])


def check_dropout(device: Device) raises:
    var x = F32.full([257], 1, device, requires_grad=True)
    var y = dropout(x, 0.25, training=True, seed=19)
    var rng = RNG(19)
    var expected = List[Float32]()
    for _ in range(x.numel()):
        expected.append(Float32(0) if rng.random() < 0.25 else Float32(4.0 / 3.0))
    close(y, expected)
    y.sum().backward()
    close(x.grad(), expected)
    close(dropout(x, 0.25, training=True, seed=19), expected)
    assert_true(dropout(x, 0.25, training=True, seed=20).values() != expected)
    assert_true(dropout(x, 0.25, training=False, seed=19).is_same(x))
    assert_true(dropout(x, 0, training=True, seed=19).is_same(x))
    with assert_raises():
        _ = dropout(x, 1, training=True, seed=19)

    # A zero output cannot tell us whether dropout kept a zero input.
    # Check replay with a nonuniform seed gradient and all 64 bits of RNG state.
    var seed = UInt64(0xDB2BE2D0129BB4A7)
    var values = [Float32(i % 5 - 2) for i in range(129)]
    var incoming = [Float32(i % 13 + 1) / 8 for i in range(129)]
    var z = F32(values, [3, 43], device, requires_grad=True)
    var outp = dropout(z, 0.125, training=True, seed=seed)
    assert_equal(len(outp.node[].parents), 1 if device.is_gpu else 2)
    var dy = F32(incoming, z.shape(), device)
    outp.backward(dy)
    for i in range(129):
        var scale = Float32(8.0 / 7.0) if RNG.at(seed, i) >> 61 else Float32(0)
        values[i] *= scale
        incoming[i] *= scale
    assert_equal(outp.values(), values)
    assert_equal(z.grad().values(), incoming)
    if not device.is_gpu:
        # Also exercise regeneration above the small CPU mask threshold.
        var n = (1 << 18) + 1
        var expanded = F32.full([n], 1, device, requires_grad=True)
        var big = dropout(expanded, 0.125, training=True, seed=seed)
        assert_equal(len(big.node[].parents), 1)
        big.sum().backward()
        var got = expanded.grad().values()
        for i in range(n):
            assert_equal(got[i], Float32(8.0 / 7.0) if RNG.at(seed, i) >> 61 else Float32(0))


def inference(device: Device) raises:
    var rng = RNG(157)
    var x = rng.uniform([2, 5, 8], -0.5, 0.5, device)
    var ids = Tensor[.int32]([1, 0], [2], device)
    var stream = device.copy()

    def forward() raises {imm} -> F32:
        var q = layer_norm(x.gather(ids))
        return scaled_dot_product_attention(q, q, q, causal=True)

    var training = forward()
    assert_true(training.requires_grad())
    with device.no_grad():
        with stream.no_grad():
            var gathered = x.gather(ids)
            assert_true(not gathered.requires_grad() and not gathered.node[].indices)
        var y = forward()
        assert_true(not y.requires_grad() and len(y.node[].parents) == 0)
        assert_equal(y.values(), training.values())
        assert_true(x.requires_grad())
        with assert_raises():
            y.sum().backward()
    with assert_raises():
        with stream.no_grad():
            raise Error("intentional error inside no_grad")
    assert_true(forward().requires_grad())
    training.sum().backward()
    assert_equal(x.grad().shape(), x.shape())


def projection(device: Device) raises:
    var rng = RNG(912)
    var layer = Linear(7, 5, device, rng)
    var x = rng.uniform([2, 1, 3, 7], -1, 1, device)
    var y = layer(x)
    assert_equal(y.shape(), [2, 1, 3, 5])
    var g = rng.uniform(y.shape(), -1, 1, device, requires_grad=False)
    y.backward(g)
    # A shared weight contracts every leading axis in its VJP, while
    # input and residual gradients keep the full four-dimensional shape.
    var a = x.detach().reshape([6, 7])
    var b = g.reshape([6, 5])
    close(y, (a @ layer.weight.transpose() + layer.bias).values())
    close(x.grad(), (b @ layer.weight).values())
    close(layer.weight.grad(), (b.transpose() @ a).values())
    close(layer.bias.grad(), b.sum(0).values())
    var w = rng.uniform([7, 5], -0.5, 0.5, device)
    var skip = rng.uniform(y.shape(), -0.5, 0.5, device)
    x.zero_grad()
    var outp = x.matmul(w, bias=skip.copy())
    assert_equal(outp.shape(), skip.shape())
    close(outp, (a @ w.detach() + skip.detach().reshape([6, 5])).values())
    outp.backward(g)
    assert_equal(x.grad().shape(), x.shape())
    close(x.grad(), (b @ w.detach().transpose()).values())
    close(w.grad(), (a.transpose() @ b).values())
    close(skip.grad(), g.values())
    for p in layer.parameters():
        p.zero_grad()
    var empty = F32.full([2, 0, 7], 1, device)
    layer(empty).backward(F32.full([2, 0, 5], 1, device))
    for p in layer.parameters():
        assert_equal(p.grad().values(), List[Float32](length=p.numel(), fill=0))

    # Each vector in a batch multiplies its own matrix. Exercise scalar tails.
    for k in [1, 3, 5, 65, 255, 1024]:
        var q = rng.uniform([3, 1, k], -0.5, 0.5, device)
        var w = rng.uniform([3, 17, k], -0.5, 0.5, device)
        var scores = q.matmul(w, transpose_b=True)
        close(scores, (q * w).sum(-1).values())
        var one = q.select(0, 0).select(0, 0).matmul(w.select(0, 0), transpose_b=True)
        assert_equal(one.shape(), [17])
        close(one, scores.select(0, 0).values())

    var u = rng.uniform([5], -1, 1, device)
    var dot = u @ u
    assert_equal(dot.shape(), List[Int]())
    close(dot, u.square().sum().values())
    dot.backward()
    close(u.grad(), (u * 2).values())
    var matrices = rng.uniform([2, 1, 3, 1, 4, 5], -1, 1, device)
    var expected = (matrices * u).sum(-1)
    var right = matrices @ u
    var left = u.matmul(matrices, transpose_b=True)
    for z in [right^, left^]:
        assert_equal(z.shape(), expected.shape())
        close(z, expected.values())
    with assert_raises():
        _ = matrices @ F32.full([4, 2, 5, 6], 1, device)
    with assert_raises():
        _ = u.matmul(u, transpose_a=True)
    with assert_raises():
        _ = u @ dot

    var a0 = F32.full([2, 0, 3, 0], 1, device, requires_grad=True)
    var b0 = F32.full([1, 0, 5], 1, device, requires_grad=True)
    var z0 = a0 @ b0
    assert_equal(z0.shape(), [2, 0, 3, 5])
    z0.backward(F32.full(z0.shape(), 1, device))
    assert_equal(a0.grad().shape(), a0.shape())
    assert_equal(b0.grad().shape(), b0.shape())
    # Preserve the row count even when the shared projection has no
    # features from which to infer it.
    var lhs = F32.full([2, 3, 0], 1, device, requires_grad=True)
    var rhs = F32.full([0, 5], 1, device, requires_grad=True)
    var projected = lhs @ rhs
    assert_equal(projected.shape(), [2, 3, 5])
    projected.sum().backward()
    assert_equal(lhs.grad().shape(), lhs.shape())
    assert_equal(rhs.grad().shape(), rhs.shape())


def accumulate[compute: DType](device: Device) raises:
    # A matrix can be the left operand, right operand and residual.
    # Save the old gradients to detect an accidental in-place epilogue.
    var x = F32([Float32(i % 7 - 3) / 8 for i in range(64)], [4, 4, 4], device, requires_grad=True)
    var g = F32([Float32(i % 11 - 5) / 4 for i in range(64)], x.shape(), device)
    var prior = F32.full(x.shape(), 0.125, device)
    x.backward(prior)
    var y = x.matmul[compute](x, transpose_a=True, transpose_b=True, bias=x.copy())
    var left = x.detach().matmul(g, transpose_a=True, transpose_b=True)
    var right = g.matmul(x.detach(), transpose_a=True, transpose_b=True)
    var update = left + right + g
    for step in range(2):
        var old = x.grad()
        var before = old.values()
        y.backward(g)
        assert_equal(old.values(), before)
        assert_equal(x.grad().values(), (prior + update * Float64(step + 1)).values())
    # Three projections share an intermediate, as in Q, K and V.
    x.zero_grad()
    var h = x * 2
    var w = F32([Float32(i - 6) / 8 for i in range(16)], [4, 4], device, requires_grad=True)
    var a = h.matmul[compute](w)
    var b = h.matmul[compute](w, transpose_b=True)
    var c = h.matmul[compute](w)
    (a + b + c).backward(g)
    var dw = h.detach().reshape([16, 4]).transpose() @ g.reshape([16, 4])
    assert_equal(w.grad().values(), (dw * 2 + dw.transpose()).values())
    assert_equal(x.grad().values(), ((g @ w.detach().transpose() * 2 + g @ w.detach()) * 2).values())


def check(device: Device) raises:
    inference(device)
    projection(device)
    accumulate[.float32](device)
    accumulate[.bfloat16](device)
    maximum(device)
    pointwise(device)
    pointwise_conv(device)
    pooling(device)
    check_dropout(device)
    expert_routes(device)
    activations(device)
    channel_sums(device)
    normalization(device)
    attention(device, causal=False)
    attention(device, causal=True)
    losses(device)
    print("nn PASS", device.name())


def main() raises:
    check(Device())
    comptime if gpu_target_available():
        check(Device.gpu())
