from micromojo import gpu_target_available
from std.testing import assert_equal, assert_raises
from micromojo import Device, Embedding, RNG, Tensor

comptime F32 = Tensor[.float32]
comptime I32 = Tensor[.int32]


def expect(x: F32, values: List[Float32]) raises:
    assert_equal(x.values(), values)


def check_top_two(device: Device) raises:
    var x = F32(
        [0, 0, 0, 0, 0, -3, -1, -2, -1, -1, 2, 2, 3, 1, 2, 1, 2, 3, 5, 4],
        [2, 2, 5], device, requires_grad=True,
    )
    var pair = x.top_two()
    ref ids = pair[0]
    ref scores = pair[1]
    assert_equal(ids.shape(), List[Int]([2, 2, 2]))
    var expected: List[Int32] = [0, 1, 1, 3, 2, 0, 3, 4]
    assert_equal(ids.values(), expected)
    expect(scores, [0, 0, -1, -1, 3, 2, 5, 4])
    (scores * F32([1, 2, 3, 4, 5, 6, 7, 8], ids.shape(), device)).sum().backward()
    expect(x.grad(), [1, 2, 0, 0, 0, 0, 3, 0, 4, 0, 6, 0, 5, 0, 0, 0, 0, 0, 7, 8])
    expect(F32([1, 2], [2], device).top_two()[1], [2, 1])
    expect(F32([], [0, 3], device).top_two()[1], [])
    with assert_raises():
        _ = F32.full([2, 1], 0, device).top_two()


def check_patches(device: Device) raises:
    # A host scatter gives an independent oracle for the device gather VJP.
    var data = [Float32(i + 1) for i in range(2 * 3 * 5 * 7)]
    var x = F32(data.copy(), [2, 3, 5, 7], device, requires_grad=True)
    var patches = x.im2col((2, 3), stride=2, padding=2, dilation=2)
    assert_equal(patches.shape(), [32, 18])
    var expected = List[Float32]()
    var seed = [Float32(i % 23 - 11) for i in range(patches.numel())]
    var dx = List[Float32](length=len(data), fill=0)
    for batch in range(2):
        for top in range(-2, 6, 2):
            for left in range(-2, 6, 2):
                for channel in range(3):
                    for y in range(top, top + 4, 2):
                        for z in range(left, left + 6, 2):
                            if 0 <= y < 5 and 0 <= z < 7:
                                var i = ((batch * 3 + channel) * 5 + y) * 7 + z
                                dx[i] += seed[len(expected)]
                                expected.append(data[i])
                            else:
                                expected.append(0)
    expect(patches, expected)
    patches.backward(F32(seed, patches.shape(), device))
    expect(x.grad(), dx)


def indexed_rows(device: Device, width: Int) raises:
    # Unaligned narrow followed by repeated, invalid and out-of-order IDs.
    var pitch = width + 3
    var data = [Float32(i) for i in range(2 * 5 * pitch)]
    var x = F32(data, [2, 5, pitch], device, requires_grad=True)
    var ids: List[Int32] = [4, -1, 0, 4, 5]
    var y = x.narrow(-1, 1, width).gather(I32(ids, [5], device), 1)
    var expected = List[Float32]()
    var grad = List[Float32](length=len(data), fill=0)
    for batch in range(2):
        for id in ids:
            for col in range(1, width + 1):
                if 0 <= id < 5:
                    var i = (batch * 5 + Int(id)) * pitch + col
                    expected.append(data[i])
                    grad[i] += data[i]
                else:
                    expected.append(0)
    expect(y, expected)
    y.backward(y.detach())
    expect(x.grad(), grad)


def check_runs(device: Device) raises:
    for width in [8, 47, 48, 4096]:
        indexed_rows(device, width)

    # The repeated suffix crosses a vector boundary every 15 elements.
    var table = F32([Float32(i) for i in range(15)], [3, 5], device, requires_grad=True)
    var b = F32.full([2, 2, 3, 5], 2, device) - table
    expect(b, [Float32(2 - i % 15) for i in range(60)])
    b.backward(b.detach())
    expect(table.grad(), [Float32(4 * (i - 2)) for i in range(15)])


def check_cat(device: Device) raises:
    # Cross multiple groups of four with empty intervals and a repeated
    # trainable tensor. A direct host copy supplies the nonuniform VJP.
    var data = [Float32(i) for i in range(3 * 2 * 4)]
    var x = F32(data, [3, 2, 4], device, requires_grad=True)
    var y = F32.full([3, 1, 4], -1, device)
    var empty = F32([], [3, 0, 4], device)
    var parts: List[F32] = [
        empty.copy(), x.copy(), y.copy(), empty.copy(), y.copy(), y.copy(), x.copy(), empty.copy(), x.copy(),
    ]
    var joined = F32.cat(parts, axis=1)
    var values = List[Float32]()
    var grad = List[Float32](length=len(data), fill=0)
    for row in range(3):
        for part in parts:
            var width = part.shape()[1] * 4
            for j in range(width):
                if width == 8:
                    grad[row * 8 + j] += Float32(len(values))
                    values.append(data[row * 8 + j])
                else:
                    values.append(-1)
    expect(joined, values)
    joined.backward(F32([Float32(i) for i in range(len(values))], joined.shape(), device))
    expect(x.grad(), grad)
    expect(F32.cat([empty.copy(), empty.copy()], 1), [])


def check(device: Device) raises:
    check_cat(device)
    check_patches(device)
    check_runs(device)
    for width in [1, 7, 8, 11, 32, 63]:
        var data = [Float32(i) for i in range(2 * 3 * 5 * width)]
        var a = F32(data, [2, 3, 5, width], device, requires_grad=True)
        var b = a.permute([0, 2, 1, -1])
        var order = [Float32(((batch * 3 + j) * 5 + i) * width + k)
                     for batch in range(2) for i in range(5) for j in range(3) for k in range(width)]
        expect(b, order)
        b.backward(b.detach())
        expect(a.grad(), data)
        expect(F32.cat(a.split(2, 2), 2), data)
        expect(F32.full([], 7, device).expand([2, width]), List[Float32](length=2 * width, fill=7))
        with assert_raises():
            _ = a.permute([0, 2, 1, -3])
        with assert_raises():
            _ = a.permute([0, 1])
        with assert_raises():
            _ = a.expand([1, 3, 5, width])
    check_top_two(device)
    var x = F32([Float32(i) for i in range(12)], [2, 3, 2], device, requires_grad=True)
    var y = x.select(-2, 1)
    assert_equal(y.shape(), List[Int]([2, 2]))
    expect(y, [2, 3, 8, 9])
    (y * F32([1, 2, 3, 4], [2, 2], device)).sum().backward()
    expect(x.grad(), [0, 0, 1, 2, 0, 0, 0, 0, 3, 4, 0, 0])
    with assert_raises():
        _ = x.narrow(1, 2, 2)
    with assert_raises():
        _ = x.select(-4, 0)

    x.zero_grad()
    var parts = x.split(2, 1)
    var joined = F32.cat([parts[1].copy(), parts[0].copy(), parts[1].copy()], -2)
    expect(joined, [4, 5, 0, 1, 2, 3, 4, 5, 10, 11, 6, 7, 8, 9, 10, 11])
    (joined * F32([Float32(i) for i in range(16)], joined.shape(), device)).sum().backward()
    expect(x.grad(), [2, 3, 4, 5, 6, 8, 10, 11, 12, 13, 22, 24])
    expect(F32.stack([y.copy(), y.copy()], -1), [2, 2, 3, 3, 8, 8, 9, 9])
    with assert_raises():
        _ = F32.cat(parts, 0)

    var ids = I32([2, 0, 2, 1], [2, 2], device, requires_grad=True)
    var gathered = x.gather(ids, -2)
    assert_equal(gathered.shape(), List[Int]([2, 2, 2, 2]))
    expect(gathered, [4, 5, 0, 1, 4, 5, 2, 3, 10, 11, 6, 7, 10, 11, 8, 9])
    var seed = F32([Float32(i) for i in range(16)], gathered.shape(), device, requires_grad=True)
    var scattered = seed.scatter_add(ids, 3, -2)
    expect(scattered, [2, 3, 6, 7, 4, 6, 10, 11, 14, 15, 20, 22])
    x.zero_grad()
    (gathered * seed.detach()).sum().backward()
    expect(x.grad(), scattered.values())
    (scattered * x.detach()).sum().backward()
    expect(seed.grad(), gathered.values())

    assert_equal((gathered * seed).sum().item(), (x * scattered).sum().item())
    with assert_raises():
        _ = seed.scatter_add(ids.reshape([4]), 3, 1)
    with assert_raises():
        _ = x.gather(ids, 3)
    with assert_raises():
        _ = F32.stack([x.copy(), y.copy()])

    with assert_raises():
        _ = x.gather(I32.full([1, 1, 1, 1, 1], 0, device))
    with assert_raises():
        _ = seed.scatter_add(ids, Int.max, 1)

    var rng = RNG(42)
    var embedding = Embedding(3, 2, device, rng)
    var table = embedding.parameters()[0].copy()
    table.assign(F32([1, 2, 3, 4, 5, 6], [3, 2], device))
    var dense = (ids.one_hot(3).reshape([-1, 3]) @ table).reshape([2, 2, 2])
    var lookup = embedding(ids)
    assert_equal(lookup.shape(), dense.shape())
    var weights = F32([1, 3, 2, 7, 4, 9, 6, 8], lookup.shape(), device)
    expect(lookup, dense.values())
    (dense * weights).sum().backward()
    var reference = table.grad()
    table.zero_grad()
    (lookup * weights).sum().backward()
    expect(table.grad(), reference.values())
    with assert_raises():
        _ = ids.grad()

    # Backward retains temporary IDs and adds to the existing table gradient.
    table.gather(I32([1, 1], [2], device)).sum().backward()
    expect(table.grad(), [2, 7, 8, 10, 5, 12])

    var bad = I32([-1, 1, 3, 2147483647], [4], device)
    expect(table.gather(bad), [0, 0, 3, 4, 0, 0, 0, 0])
    expect(weights.reshape([4, 2]).scatter_add(bad, 3), [0, 0, 2, 7, 0, 0])
    var empty = I32([], [0], device)
    expect(table.gather(empty).scatter_add(empty, 3), [0, 0, 0, 0, 0, 0])
    expect(embedding(I32([2], [], device)), [5, 6])

    # Many concurrent updates to one destination, with temporary IDs.
    var ones = F32.full([131072], 1, device)
    expect(ones.scatter_add(I32.full([131072], 1, device), 2), [0, 131072])
    print("movement PASS", device.name())


def main() raises:
    check(Device())
    comptime if gpu_target_available():
        var gpu = Device.gpu()
        check(gpu)
        with assert_raises():
            _ = F32.full([3], 1, gpu).gather(I32([0], [1], Device()))
