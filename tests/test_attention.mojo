"""Check online attention against the original dense equation, including VJPs."""

from std.math import sqrt
from max.gpu.host.info import default_accelerator
from micromojo import gpu_target_available
from std.testing import assert_equal, assert_raises, assert_true
from micromojo import Device, RNG, Tensor
from micromojo.nn import KVCache, log_softmax, scaled_dot_product_attention

comptime F = Tensor[.float32]


def close(a: F, b: F) raises:
    assert_equal(a.shape(), b.shape())
    var x = a.values()
    var y = b.values()
    for i in range(len(x)):
        if not (abs(x[i] - y[i]) <= 2e-5 + 2e-4 * abs(y[i])):
            raise Error(String(t"element {i}: {x[i]} vs {y[i]}"))


def single_key(device: Device) raises:
    # One key means unit probability even when the score is in the millions.
    # Its softmax derivative is zero. Any score drift shows up directly in dV.
    for width in [7, 32, 64, 96, 128]:
        var rng = RNG(3167)
        var shape: List[Int] = [32, 1, width]
        var q = rng.uniform(shape.copy(), -3000, 3000, device)
        var k = rng.uniform(shape.copy(), -3000, 3000, device)
        var v = rng.uniform(shape.copy(), -1, 1, device)
        var seed = rng.uniform(shape.copy(), -1, 1, device, requires_grad=False)
        var y = scaled_dot_product_attention(q, k, v)
        close(y, v)
        y.backward(seed)
        var zero = F.full(shape^, 0, device)
        close(q.grad(), zero)
        close(k.grad(), zero)
        close(v.grad(), seed)


def equal_keys(device: Device) raises:
    # Equal, very large scores and uneven tiles across both axes. With a
    # constant value, all probability gradients cancel before multiplying K.
    var rng = RNG(360)
    for width in [32, 64]:
        var q = rng.uniform([4, 277, 4 * width], -3000, 3000, device)
        var k = rng.uniform([4, 1, width], -3000, 3000, device, requires_grad=False).expand([4, 135, width])
        var v = F.full(k.shape(), 1, device, requires_grad=True)
        var y = scaled_dot_product_attention(q, k, v, heads=4)
        close(y, F.full(q.shape(), 1, device))
        y.sum().backward()
        close(q.grad(), F.full(q.shape(), 0, device))
        close(v.grad(), F.full(v.shape(), 4 * 277 / 135.0, device))


def panel_peaks(device: Device) raises:
    # Neighboring queries put all their mass on opposite ends. The last
    # 16 keys must replace the running maximum for only half the rows.
    var q = F([Float32(1 if i // 64 % 2 else -1) for i in range(128 * 64)], [1, 128, 64], device, requires_grad=True)
    var sign = [Float32(1 if i < 16 * 64 else (-1 if i >= 1024 * 64 else 0)) for i in range(1040 * 64)]
    var k = F([x * 128 for x in sign], [1, 1040, 64], device, requires_grad=True)
    var v = F(sign.copy(), k.shape(), device, requires_grad=True)
    var y = scaled_dot_product_attention(q, k, v)
    close(y, q)
    y.sum().backward()
    close(q.grad(), F.full(q.shape(), 0, device))
    close(k.grad(), F.full(k.shape(), 0, device))
    close(v.grad(), F([abs(x) * 4 for x in sign], k.shape(), device))


def future_peaks(device: Device) raises:
    # Every excluded future logit exceeds the allowed maximum by at
    # least 800. Including it in the online maximum would lose all mass.
    var shape: List[Int] = [5, 257, 64]
    var q = F.full(shape.copy(), 1, device, requires_grad=True)
    var positions = [Float32(i // 64 % 257) for i in range(q.numel())]
    var k = F([i * 100 for i in positions], shape.copy(), device, requires_grad=True)
    var v = F([i / 256 for i in positions], shape.copy(), device, requires_grad=True)
    var y = scaled_dot_product_attention(q, k, v, causal=True, window=64)
    close(y, v)
    y.sum().backward()
    close(q.grad(), F.full(shape.copy(), 0, device))
    close(k.grad(), F.full(shape.copy(), 0, device))
    close(v.grad(), F.full(shape.copy(), 1, device))


def compare(
    device: Device, t: Int, s: Int, d: Int, causal: Bool, window: Int = 0,
    only: Int = -1, heads: Int = 1, kv: Int = 1, group: Int = 1,
) raises:
    var rng = RNG(27)
    var q = rng.uniform([2, t, heads * d], -2, 2, device, requires_grad=only in (-1, 0))
    var k = rng.uniform([2, s, kv * d], -2, 2, device, requires_grad=only in (-1, 1))
    var v = rng.uniform([2, s, kv * d], -1, 1, device, requires_grad=only in (-1, 2))
    var g = rng.uniform(q.shape(), -1, 1, device, requires_grad=False)
    var actual = scaled_dot_product_attention(q, k, v, causal=causal, window=window, heads=heads, causal_block_size=group)
    var registers = False
    comptime if gpu_target_available():
        registers = (device.is_gpu and default_accelerator()._is_sm_120x() and heads == kv and not causal
                     and t == s and ((t == 4 and d in (32, 64)) or (t == 8 and d == 32)))
    assert_equal(len(actual.node[].parents), 3 if registers else 4)
    if not registers:
        assert_equal(actual.node[].parents[3][].shape, [2 * t * heads, 3])
    var output = scaled_dot_product_attention(
        q.detach(), k.detach(), v.detach(), causal=causal, window=window, heads=heads, causal_block_size=group,
    )
    assert_equal(len(output.node[].parents), 0)
    close(actual, output)
    # Dense oracle materializes each head independently and explicitly
    # repeats the shared keys and values before the two matrix products.
    def split(x: F, count: Int) raises {imm} -> F:
        var n = x.shape()[1]
        var y = x.reshape([2, n, count, 1, d]).expand([2, n, count, heads // count, d])
        return y.reshape([2, n, heads, d]).permute([0, 2, 1, 3]).reshape([-1, n, d])

    var scores = split(q, heads).matmul(split(k, kv), transpose_b=True) / sqrt(Float64(d))
    if causal:
        var mask = List[Float32]()
        for i in range(t):
            for j in range(s):
                var distance = s - t + i - j
                var keep = j // group <= (s - t + i) // group and (window == 0 or distance < window)
                mask.append(Float32(0) if keep else Float32(-1e9))
        scores = scores + F(mask, [1, t, s], device)
    var context = log_softmax(scores).exp() @ split(v, kv)
    var expected = context.reshape([2, heads, t, d]).permute([0, 2, 1, 3]).reshape(q.shape())
    close(actual, expected)
    expected.backward(g)
    var inputs = [q.copy(), k.copy(), v.copy()]
    var gradients = [x.grad() if x.requires_grad() else x.copy() for x in inputs]
    for x in inputs:
        x.zero_grad()
    for step in range(1, 3):
        actual.backward(g)
        for i in range(3):
            if inputs[i].requires_grad():
                close(inputs[i].grad() / Float64(step), gradients[i])
            else:
                with assert_raises():
                    _ = inputs[i].grad()


def prefix(d: Device, width: Int, t: Int, s: Int) raises:
    """Keep distinct batch strides, including partial, grouped and tiled attention."""
    var rng = RNG(455)
    var k = rng.uniform([2, s, 2 * width], -1, 1, d)
    var v = rng.uniform(k.shape(), -1, 1, d)
    var q = rng.uniform([2, t, 4 * width], -1, 1, d)
    var cache = KVCache(2, s + 3, 2 * width, d)
    with assert_raises():
        cache.append(k, v)
    with assert_raises():
        _ = cache.attend(q.detach(), heads=4)
    assert_true(d.grad_enabled())
    with d.no_grad():
        assert_true(not k.device().grad_enabled())
        cache.append(k.narrow(1, 0, t), v.narrow(1, 0, t))
        assert_equal(len(cache), t)
        # Matching self-attention lengths still need the capacity stride.
        var plain = q.narrow(2, 0, 2 * width)
        close(cache.attend(plain, heads=2), scaled_dot_product_attention(
            plain, k.narrow(1, 0, t), v.narrow(1, 0, t), heads=2,
        ))
        var short = cache.attend(q, heads=4, causal=True, window=3)
        close(short, scaled_dot_product_attention(
            q, k.narrow(1, 0, t), v.narrow(1, 0, t), heads=4, causal=True, window=3,
        ))
        with assert_raises():
            cache.append(k, v)
        with assert_raises():
            cache.append(k, v.select(1, 0))
        assert_equal(len(cache), t)
        cache.append(k.narrow(1, t, s - t), v.narrow(1, t, s - t))
        assert_equal(len(cache), s)
        close(cache.attend(q, heads=4), scaled_dot_product_attention(q, k, v, heads=4))
        close(cache.attend(q, heads=4, causal=True, causal_block_size=5),
              scaled_dot_product_attention(q, k, v, heads=4, causal=True, causal_block_size=5))
        with assert_raises():
            _ = cache.attend(F.full([2, s + 1, 4 * width], 0, d), heads=4, causal=True)
        cache.reset()
        # A stale prefix must have no influence after reset.
        cache.append(v.narrow(1, 0, 1), k.narrow(1, 0, 1))
        close(cache.attend(q, heads=4), scaled_dot_product_attention(
            q, v.narrow(1, 0, 1), k.narrow(1, 0, 1), heads=4,
        ))
    assert_true(d.grad_enabled())
    with assert_raises():
        _ = cache.attend(q, heads=4)


def check(device: Device) raises:
    prefix(device, 7, 5, 23)
    prefix(device, 64, 4, 9)
    prefix(device, 32, 257, 353)
    prefix(device, 64, 256, 384)
    single_key(device)
    compare(device, 1, 1, 4, False)
    compare(device, 5, 7, 9, False)
    compare(device, 17, 17, 32, True)
    compare(device, 63, 65, 33, True, 7)
    compare(device, 64, 64, 64, False)
    for t, d in [(4, 32), (4, 64), (8, 32)]:
        for only in range(-1, 3):
            compare(device, t, t, d, False, only=only, heads=5, kv=5)
        compare(device, t, t, d, True, heads=4, kv=4)
        compare(device, t, t, d, False, heads=4, kv=2)
    if device.is_gpu:
        for d in [32, 64]:
            for t, s in [(4, 16), (5, 5), (8, 8), (9, 9), (12, 16), (15, 15), (16, 16), (16, 17)]:
                compare(device, t, s, d, False, heads=192, kv=192)
    # Short full and selected-query attention with enough independent
    # heads for the tiled path, including a partial first panel.
    compare(device, 24, 32, 64, False, heads=16, kv=16)
    compare(device, 49, 147, 64, False, heads=4, kv=4)
    compare(device, 49, 147, 32, False, heads=16, kv=16)
    compare(device, 64, 192, 32, False, heads=6, kv=6)
    compare(device, 98, 98, 64, False, heads=4, kv=4)
    # On a 128-SM Ada GPU, straddle the full and selected-query
    # thresholds and use a partial tile on each side.
    for t in range(31, 33):
        compare(device, t, 65, 64, False, heads=8, kv=8)
        compare(device, t, 47, 32, False, heads=16, kv=16)
    compare(device, 98, 196, 64, False, heads=4, kv=4)
    # Straddle the 10 and 6 rows per SM cutoffs on a 108-SM A100.
    for t in range(89, 91):
        compare(device, t, 257, 32, False, heads=6, kv=6)
    for t in range(64, 66):
        compare(device, t, 194, 64, False, heads=5, kv=5)
    compare(device, 121, 363, 32, False, heads=3, kv=3)
    compare(device, 112, 1024, 32, False, heads=3, kv=3)
    compare(device, 98, 1024, 32, False, heads=4, kv=4)
    # Packed queries, shared heads and partial last tiles.
    compare(device, 576 if device.is_gpu else 1024, 1024, 64, False, heads=2)
    compare(device, 512, 576, 64, False, heads=2)
    compare(device, 144, 272, 32, False, heads=4, kv=2)
    compare(device, 176, 144, 64, False, heads=4, kv=2)
    # Multiple panels and multiple query heads add to each KV gradient.
    compare(device, 272, 528, 32, False, heads=4, kv=1)
    compare(device, 528, 272, 64, False, only=2, heads=4, kv=2)
    compare(device, 513, 512, 64, False)
    panel_peaks(device)
    if device.is_gpu:
        equal_keys(device)
        future_peaks(device)
        compare(device, 293, 419, 32, True, heads=4, kv=2, group=67)
        compare(device, 555, 643, 64, True, heads=4, kv=2)
        compare(device, 289, 713, 32, True, 32, heads=4, kv=2)
        compare(device, 293, 611, 32, True, 64, heads=4, kv=2)
        compare(device, 555, 871, 64, True, 129, heads=4, kv=2)
        compare(device, 293, 419, 32, True, heads=4, kv=2, group=9999)
        compare(device, 293, 199, 32, False, heads=4, kv=2)
        compare(device, 535, 271, 32, False, heads=4, kv=2)
        compare(device, 555, 257, 64, False, heads=4, kv=2)
        # Short full tiles and the independent-row fallback on
        # either side of the occupancy threshold on a 132-SM GPU.
        compare(device, 128, 128, 64, False, heads=4, kv=4)
        compare(device, 228, 295, 64, False, heads=2, kv=2)
        compare(device, 233, 295, 64, False, heads=2, kv=2)
        compare(device, 146, 263, 32, False, heads=4, kv=4)
        compare(device, 151, 263, 32, False, heads=4, kv=4)
        # Partial 24- and 40-row tiles on Hopper. The key sweep counts
        # its own heads and rows, including a much shorter KV axis.
        compare(device, 273, 287, 64, False, heads=4, kv=4)
        compare(device, 567, 153, 32, False, heads=8, kv=2)
        compare(device, 577, 589, 64, False, heads=8, kv=8)
        # Two or three resident blocks per SM, with a partial last
        # key tile and a nonuniform seed through each forward schedule.
        compare(device, 703, 173, 64, False, heads=8, kv=2)
        compare(device, 961, 213, 64, False, heads=8, kv=4)
        compare(device, 1137, 303, 64, False, heads=8, kv=1)
        # On 108 SMs these partial tiles exercise the 64-, 80- and
        # 96-row forward schedules. The key sweep shares pairs of heads.
        compare(device, 353, 263, 64, False, heads=8, kv=4)
        compare(device, 405, 321, 64, False, heads=8, kv=4)
        compare(device, 553, 421, 64, False, heads=8, kv=4)
        # On 82 SMs these partial tiles cover 56 and 128 query rows,
        # then 80 rows in the key sweep with two query heads per KV.
        compare(device, 509, 239, 64, False, heads=4, kv=2)
        compare(device, 1021, 287, 64, False, heads=4, kv=2)
        compare(device, 223, 753, 64, False, heads=8, kv=4)
        # Tall backward tiles at high occupancy, including a partial
        # final tile, shared KV heads and unneeded output gradients.
        compare(device, 705, 177, 32, False, heads=8, kv=2)
        compare(device, 705, 219, 64, False, only=2, heads=8, kv=2)
        compare(device, 339, 453, 64, True, 64, heads=8, kv=4)
    compare(device, 65, 65, 64, True, 1)
    compare(device, 7, 11, 97, True, 20)
    compare(device, 3, 5, 128, True)
    compare(device, 1, 41, 64, True, 5)
    compare(device, 131, 145, 64, True, 129)
    compare(device, 69, 77, 127, False)
    compare(device, 11, 13, 9, False, heads=3, kv=3)
    compare(device, 17, 47, 32, True, heads=6, kv=2)
    compare(device, 1, 41, 64, True, 5, heads=4)
    compare(device, 65, 73, 128, True, 70, heads=4, kv=2)
    # Suffix starts mid-block, last block is partial and some KV heads are shared.
    compare(device, 15, 15, 9, True, heads=2, kv=2, group=5)
    compare(device, 63, 73, 32, True, heads=4, kv=2, group=7)
    compare(device, 1, 13, 64, True, group=17)
    compare(device, 127, 131, 64, True, group=16)
    for only in range(3):
        compare(device, 4, 17, 7, True, only=only, heads=2, group=6)
        compare(device, 5, 11, 7, True, 2, only=only, heads=4)
        compare(device, 69, 73, 128, True, only=only)
        # Complete 16-token panels with shared keys, including dV
        # without the softmax derivative and the delta-only pass for dK.
        compare(device, 128, 144, 32, False, only=only, heads=4, kv=2)
        compare(device, 160, 128, 64, False, only=only, heads=2, kv=1)
        if device.is_gpu:
            compare(device, 193, 237, 64, True, only=only, heads=4, kv=2, group=19)
            compare(device, 512, 512, 64, False, only=only)
            compare(device, 193, 157, 64, False, only=only, heads=4, kv=2)
    var q = F.full([1, 2, 4], 1024, device)
    var v = F([1, 2, 3, 4, 5, 6, 7, 8], q.shape(), device, requires_grad=True)
    var y = scaled_dot_product_attention(q, q, v, causal=True)
    close(y, F([1, 2, 3, 4, 3, 4, 5, 6], q.shape(), device))
    y.sum().backward()
    close(v.grad(), F([1.5, 1.5, 1.5, 1.5, 0.5, 0.5, 0.5, 0.5], q.shape(), device))
    with assert_raises():
        _ = scaled_dot_product_attention(q, q, q, window=1)
    with assert_raises():
        _ = scaled_dot_product_attention(q, q, q, causal=True, window=-1)
    with assert_raises():
        _ = scaled_dot_product_attention(q, q, q, causal=True, causal_block_size=0)
    with assert_raises():
        _ = scaled_dot_product_attention(q, q, q, causal_block_size=2)
    with assert_raises():
        _ = scaled_dot_product_attention(q, q, q, causal=True, window=1, causal_block_size=2)
    with assert_raises():
        _ = scaled_dot_product_attention(q, q, q, causal=True, mask=q.copy())
    with assert_raises():
        _ = scaled_dot_product_attention(q, q, v.reshape([1, 1, 8]))
    for heads in [0, -1, 3]:
        with assert_raises():
            _ = scaled_dot_product_attention(q, q, v, heads=heads)
    with assert_raises():
        _ = scaled_dot_product_attention(q, q, v, mask=q.copy(), heads=2)
    with assert_raises():
        _ = scaled_dot_product_attention(q, q.narrow(2, 0, 3), v, heads=2)
    print("attention PASS", device.name())


def main() raises:
    check(Device())
    comptime if gpu_target_available():
        check(Device.gpu())
