"""Round-trip a scheduled MNIST update through a real file."""

from std.os import remove, rmdir
from micromojo import gpu_target_available
from std.tempfile import mkdtemp
from std.testing import assert_equal, assert_raises
from micromojo import Device, Tensor
from mnist_resume import LinearTraining


def advance(mut run: LinearTraining, device: Device) raises -> Float32:
    var images = run.rng.uniform([4, 1, 28, 28], 0, 1, device, requires_grad=False)
    var labels = Tensor[.int32]([1, 3, 5, 7], [4], device)
    return run.update(images, labels).item()


def compare(a: LinearTraining, b: LinearTraining) raises:
    assert_equal(a.step, b.step)
    assert_equal(a.rng.state, b.rng.state)
    assert_equal(a.opt.b1_t, b.opt.b1_t)
    assert_equal(a.opt.b2_t, b.opt.b2_t)
    assert_equal(a.opt.lr, b.opt.lr)
    assert_equal(a.opt.b1, b.opt.b1)
    var left = a._buffers()
    var right = b._buffers()
    for i in range(len(left)):
        assert_equal(left[i].values(), right[i].values())


def check(device: Device, path: String) raises:
    var run = LinearTraining(device, 11, 42)
    for _ in range(4):
        _ = advance(run, device)
    run.save(path)
    var resumed = LinearTraining(device, 11, 99)
    var initial = LinearTraining(device, 11, 99)
    var data: String
    with open(path, "r") as f:
        data = f.read()
    for bad in [data.replace("float32", "float16"), data.replace("784]", "783]"), data + "x"]:
        with open(path, "w") as f:
            f.write(bad)
        with assert_raises():
            resumed.load(path)
        compare(resumed, initial)
    run.save(path)
    resumed.load(path)
    compare(run, resumed)
    assert_equal(advance(run, device), advance(resumed, device))
    compare(run, resumed)
    initial.save(path)
    resumed.load(path)
    compare(resumed, initial)
    print("PASS", device.name(), "AdamW and OneCycle resume at update", run.step)


def main() raises:
    var directory = mkdtemp(prefix="micromojo-")
    var path = directory + "/linear"
    try:
        check(Device(), path)
        comptime if gpu_target_available():
            check(Device.gpu(), path)
    finally:
        remove(path)
        rmdir(directory)
