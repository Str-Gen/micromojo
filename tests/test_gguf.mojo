from std.sys import argv
from std.testing import assert_equal, assert_raises

from mojograd import (
    GGUFArchive,
    GPU,
    SafeWriter,
    TypedTensor,
)


def check_archive(directory: String, device: Optional[GPU]) raises:
    var archive = GGUFArchive(directory + "/weights-00001-of-00002.gguf")
    var writer = SafeWriter()
    assert_equal(archive.scalar("general.name").text(), "Tiny archive ☃")
    assert_equal(archive.scalar("split.count").integer(), 2)
    assert_equal(archive.scalar("signed").integer(), -123)
    assert_equal(archive.scalar("wide").unsigned(), UInt64.MAX)
    assert_equal(archive.scalar("double").number(), -0.125)
    assert_equal(archive.scalar("flag").boolean(), True)
    assert_equal(archive.array_element_type("empty"), 5)
    assert_equal(len(archive.array("empty")), 0)
    var descriptions = archive.array("strings")
    assert_equal(descriptions[0].text(), "")
    assert_equal(descriptions[1].text(), "é😃")
    assert_equal(archive.array("integers")[1].integer(), -20)
    with assert_raises():
        _ = archive.array("flag")
    with assert_raises():
        _ = archive.scalar("strings")
    with assert_raises():
        _ = archive.load[.float16]("native-0")
    with assert_raises():
        _ = archive.load[.float32]("missing")
    comptime kinds = (
        (0, DType.float32),
        (1, DType.float16),
        (24, DType.int8),
        (25, DType.int16),
        (26, DType.int32),
        (27, DType.int64),
        (28, DType.float64),
        (30, DType.bfloat16),
        (2, DType.float32),
        (3, DType.float32),
        (6, DType.float32),
        (7, DType.float32),
        (8, DType.float32),
        (12, DType.float32),
        (13, DType.float32),
        (14, DType.float32),
        (23, DType.float32),
        (41, DType.float16),
    )
    comptime for i in range(len(kinds)):
        comptime pair = kinds[i]
        var name = ("native-" if i < 8 else "quant-") + String(pair[0])
        assert_equal(archive.ggml_type(name), pair[0])
        var tensor = archive.load[pair[1]](name, device=device)
        assert_equal(tensor.is_gpu(), Bool(device))
        writer.add(name, tensor)
    assert_equal(len(archive.names()), len(kinds))
    var first = archive.load[.float32]("native-0", device=device)
    first.set_element(0, 123)
    var reread = archive.load[.float32]("native-0", device=device)
    assert_equal(reread.values()[0], Float32(0))
    writer.save(directory + "/weights-result.safetensors")

    for name in [
        "bad-magic",
        "bad-version",
        "short-header",
        "bad-count",
        "bad-align",
        "invalid-utf8",
        "overlap",
        "out-of-file",
        "bad-block",
        "duplicate-key",
        "duplicate-tensor",
        "missing-00001-of-00002",
        "wrong-00002-of-00002",
    ]:
        with assert_raises():
            _ = GGUFArchive(directory + "/" + name + ".gguf")


def main() raises:
    var args = argv()
    var directory = String(args[1])
    var device: Optional[GPU] = None
    if args[2] == "gpu":
        device = GPU()
    check_archive(directory, device)
