from micromojo import gpu_target_available
from std.testing import assert_equal

from micromojo import Device, Tensor
from yolov8 import Box, pool, suppress, upsample


def check(device: Device) raises:
    var x = Tensor[.float32]([-4, -3, -2, -1], [1, 1, 1, 4], device)
    var up = upsample(x)
    assert_equal(up.shape(), List[Int]([1, 1, 2, 8]))
    var row: List[Float32] = [-4, -4, -3, -3, -2, -2, -1, -1]
    assert_equal(up.values(), row + row.copy())
    # Zero padding would incorrectly win every window.
    var pooled: List[Float32] = [-2, -1, -1, -1]
    assert_equal(pool(x).values(), pooled)

    # A overlaps B, B overlaps C, A misses C. The triangular mask drops
    # both B and C, but keeps a different class at A's position.
    var a = Box(0, 0, 10, 10, 0.9, 1)
    var b = Box(3, 0, 13, 10, 0.8, 1)
    var c = Box(6, 0, 16, 10, 0.7, 1)
    var other = Box(0, 0, 10, 10, 0.6, 2)
    var kept = suppress([c^, other^, b^, a^])
    assert_equal(len(kept), 2)
    assert_equal(kept[0].score, Float32(0.9))
    assert_equal(kept[1].label, 2)
    assert_equal(len(suppress([])), 0)
    print("YOLOv8 pooling, upsampling and suppression passed", device.name())


def main() raises:
    check(Device())
    comptime if gpu_target_available():
        check(Device.gpu())
